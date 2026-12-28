"""Pinned Qwen2.5-14B BF16 tensor executor using Ascend packed P and paged D.

This module implements math and cache transport only. The existing DistServe
FCFS schedulers and block managers own request selection/page lifetime.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import prod
from pathlib import Path

from .artifacts import load_json
from .model_assets import CONFIG, expected_tensors


@dataclass(frozen=True)
class Packed:
    tokens: list[int]
    positions: list[int]
    slots: list[int]
    endpoints: list[int]
    lengths: list[int]
    blocks: list[list[int]]
    page_size: int = 16


def prepare(inputs, offsets, block_tables, *, prefill: bool, num_pages: int) -> Packed:
    """Validate CPU metadata before any tensor accesses the device page pool."""
    if not inputs or len(inputs) != len(offsets) or len(inputs) != len(block_tables):
        raise ValueError('invalid P/D batch layout')
    tokens, positions, slots, ends, lengths, pages = [], [], [], [], [], []
    ownership = set()
    for x, start, table in zip(inputs, offsets, block_tables):
        if (not x or type(start) is not int or start < 0 or start+len(x)>8192 or
            (start != 0 if prefill else (start == 0 or len(x) != 1))):
            raise ValueError('unexpected token positions or token counts for inference phase')
        if any(type(i) is not int or i < 0 or i >= 152064 for i in x):
            raise ValueError('token outside model vocabulary')
        need = (start+len(x)+15)//16
        if (len(table) != need or any(type(b) is not int or not 0 <= b < num_pages for b in table) or
            len(set(table)) != len(table) or ownership.intersection(table)):
            raise ValueError('page table missing pages or aliasing a different sequence')
        ownership.update(table)
        indices = range(start,start+len(x))
        positions.extend(indices)
        slots.extend(table[i//16]*16+i%16 for i in indices)
        tokens.extend(x)
        ends.append(len(tokens))
        lengths.append(start+len(x))
        pages.append(list(table))
    return Packed(tokens,positions,slots,ends,lengths,pages)


# Four-dimensional page attention on this site uses BnNBsD:
# [block count, KV heads, tokens in the block, head dimension].
KV_HEADS, PAGE_SIZE, HEAD_DIM = 8, 16, 128


def paged_shape(num_pages: int) -> tuple[int, int, int, int]:
    return num_pages, KV_HEADS, PAGE_SIZE, HEAD_DIM


def paged_rows(slots, torch, device):
    """Map logical token slots to flat (block, head, offset) storage rows.

    Compute metadata on CPU, then move just the row IDs to the target. The
    map is reused across all layers/ K and V; the page pool itself is never
    transposed or copied for attention.
    """
    slots = torch.tensor(slots, dtype=torch.int64, device='cpu')
    base = (slots // PAGE_SIZE) * (KV_HEADS * PAGE_SIZE) + slots % PAGE_SIZE
    heads = torch.arange(KV_HEADS, dtype=torch.int64, device='cpu') * PAGE_SIZE
    return (base[:, None] + heads).reshape(-1).to(device)


def write_paged(cache, rows, kv):
    cache.view(-1, HEAD_DIM).index_copy_(0, rows, kv.reshape(-1, HEAD_DIM))


def paged_sample(cache, page, offset):
    return cache[:,page,:,offset,:]


class NPUQwen:
    """One complete model and KV pool on exactly one already-assigned logical NPU."""

    def __init__(self, model_root: Path, logical_device: int, pages: int):
        import torch
        import torch_npu
        from safetensors import safe_open
        self.torch, self.ops = torch, torch_npu
        self.index = logical_device
        self.dev = torch.device(f'npu:{logical_device}')
        self.num_pages = pages
        self.state = {}
        if type(pages) is not int or pages <= 0 or pages > 8192:
            raise ValueError('page pool must be explicitly sized and bounded')
        cfg = load_json(model_root/'config.json')
        if (any(cfg.get(k)!=v for k,v in CONFIG.items()) or cfg.get('rope_scaling') or
            cfg.get('rope_theta')!=1_000_000 or cfg.get('rms_norm_eps')!=1e-6):
            raise ValueError('weights do not describe the expected dense 14B model')
        self.eps = cfg['rms_norm_eps']
        self.enter()
        expected = expected_tensors()
        index = load_json(model_root/'model.safetensors.index.json')['weight_map']
        if set(index) != set(expected) or any(Path(f).name != f for f in index.values()):
            raise ValueError('unexpected or unsafe checkpoint index')
        grouped = {}
        for k,f in index.items(): grouped.setdefault(f,[]).append(k)
        with torch.inference_mode():
            for sh,names in sorted(grouped.items()):
                with safe_open(model_root/sh, framework='pt', device='cpu') as f:
                    for k in names:
                        w = f.get_tensor(k)
                        if list(w.shape)!=expected[k] or w.dtype!=torch.bfloat16:
                            raise ValueError(f'bad weight shape/dtype: {k}')
                        self.state[k] = w.to(self.dev, non_blocking=False)
            self.key = torch.empty((48,*paged_shape(pages)),device=self.dev,dtype=torch.bfloat16)
            self.value = torch.empty_like(self.key)
            frequencies = 1.0/(cfg['rope_theta']**(torch.arange(0,128,2,dtype=torch.float32)/128))
            angles = torch.outer(torch.arange(8192,dtype=torch.float32),frequencies)
            a = torch.cat((angles,angles),dim=-1)
            self.cos = a.cos().to(dtype=torch.bfloat16,device=self.dev)
            self.sin = a.sin().to(dtype=torch.bfloat16,device=self.dev)
            self.mask = torch.ones(2048,2048,dtype=torch.bool,device=self.dev).triu_(1)
            torch.npu.synchronize(self.dev)

    def enter(self):
        self.torch.npu.set_device(self.index)

    @staticmethod
    def rope(t, c, s):
        # Qwen half-split rotary layout, shared absolute position for Q and K.
        a,b = t.chunk(2,dim=-1)
        u,w = c.chunk(2,dim=-1)
        x,y = s.chunk(2,dim=-1)
        import torch
        return torch.cat((a*u - b*x,b*w + a*y),dim=-1)

    def step(self, inputs, offsets, block_tables, *, prefill: bool, topk: int = 0, write_cache: bool = True, timing: bool = False):
        torch, ops = self.torch, self.ops
        self.enter()
        packed = prepare(inputs,offsets,block_tables,prefill=prefill,num_pages=self.num_pages)
        if prefill and (len(inputs)>4 or len(packed.tokens)>16384):
            raise ValueError('P batch exceeds C1')
        if timing and topk:
            raise ValueError('timed batch and numerical probe modes are separate')
        if not prefill and not write_cache:
            raise ValueError("D must write its current token to the cache")
        if not prefill and len(inputs)>8:
            raise ValueError('D batch exceeds C1')
        with torch.inference_mode():
            tensor = lambda x,dtype=torch.int64: torch.tensor(x,device=self.dev,dtype=dtype)
            pos=tensor(packed.positions)
            rows=paged_rows(packed.slots,torch,self.dev) if write_cache else None
            cos=self.cos[pos].unsqueeze(1)
            sin=self.sin[pos].unsqueeze(1)
            row=tensor([i-1 for i in packed.endpoints])
            if not prefill:
                width=max(map(len,packed.blocks))
                # Padding page IDs are outside actual KV length for that sequence.
                page_table=tensor([p+[p[-1]]*(width-len(p)) for p in packed.blocks],torch.int32)
            w=self.state
            linear=torch.nn.functional.linear
            token_ids=tensor(packed.tokens)
            if timing:
                begin=torch.npu.Event(enable_timing=True)
                end=torch.npu.Event(enable_timing=True)
                begin.record()
            x=torch.nn.functional.embedding(token_ids,w['model.embed_tokens.weight'])
            for l in range(48):
                prefix=f'model.layers.{l}.'
                def ww(k): return w[prefix+k]
                def att(name,x,heads):
                    return linear(x,ww(f'self_attn.{name}_proj.weight'),ww(f'self_attn.{name}_proj.bias')).view(-1,heads,128)
                norm=ops.npu_rms_norm(x,ww('input_layernorm.weight'),epsilon=self.eps)[0]
                q=self.rope(att('q',norm,40),cos,sin).contiguous()
                k=self.rope(att('k',norm,8),cos,sin).contiguous()
                v=att('v',norm,8).contiguous()
                # Same paged storage is written by both stages, including the
                # first generated token once it becomes D's input.
                if write_cache:
                    write_paged(self.key[l],rows,k)
                    write_paged(self.value[l],rows,v)
                if prefill:
                    h=ops.npu_fusion_attention(q,k,v,40,'TND',atten_mask=self.mask,scale=128**-0.5,
                                              keep_prob=1.,pre_tockens=2147483647,next_tockens=0,sparse_mode=3,
                                              actual_seq_qlen=packed.endpoints,actual_seq_kvlen=packed.endpoints)[0]
                else:
                    h=ops.npu_fused_infer_attention_score(q.reshape(len(inputs),1,5120),self.key[l],self.value[l],
                              num_heads=40,num_key_value_heads=8,input_layout='BSH',scale=128**-0.5,
                              actual_seq_lengths=[1]*len(inputs),actual_seq_lengths_kv=packed.lengths,
                              block_table=page_table,block_size=16)[0]
                x=x+linear(h.reshape(-1,5120),ww('self_attn.o_proj.weight'))
                norm=ops.npu_rms_norm(x,ww('post_attention_layernorm.weight'),epsilon=self.eps)[0]
                gate=torch.nn.functional.silu(linear(norm,ww('mlp.gate_proj.weight')))
                x=x+linear(gate*linear(norm,ww('mlp.up_proj.weight')),ww('mlp.down_proj.weight'))
            last=ops.npu_rms_norm(x.index_select(0,row),w['model.norm.weight'],epsilon=self.eps)[0]
            logits=linear(last,w['lm_head.weight'])
            result_ids=logits.argmax(-1)
            if timing:
                end.record()
            ids=result_ids.cpu().tolist()
            ranked=None
            if topk:
                values, indices=logits.float().topk(topk,dim=-1)
                ranked=[dict(ids=i, scores=v) for i,v in zip(indices.cpu().tolist(),values.cpu().tolist())]
            torch.npu.synchronize(self.dev)
            if timing:
                return ids, dict(npu_stream_ms=begin.elapsed_time(end))
            return (ids,ranked) if topk else ids

    def kv_sample(self, pages, length):
        """Sample all layers/heads at both ends of the real written range in one copy."""
        if not 0 < length <= len(pages)*16 or len(pages) != (length+15)//16:
            raise ValueError('KV sample needs exactly the written pages')
        self.enter()
        torch=self.torch
        with torch.inference_mode():
            return torch.stack([paged_sample(t,p,i) for t in (self.key,self.value)
                                for p,i in ((pages[0],0),(pages[-1],(length-1)%16))]).cpu()

    def device_memory(self):
        self.enter()
        npu=self.torch.npu
        npu.synchronize(self.dev)
        free,total=npu.mem_get_info(self.dev)
        return dict(free_bytes=free,total_bytes=total,allocated_bytes=npu.memory_allocated(self.dev),
                    peak_allocated_bytes=npu.max_memory_allocated(self.dev),
                    reserved_bytes=npu.memory_reserved(self.dev),
                    peak_reserved_bytes=npu.max_memory_reserved(self.dev))

    def export_pages(self, pages):
        torch=self.torch
        self.enter()
        if not pages or len(set(pages))!=len(pages) or any(not 0<=idx<self.num_pages for idx in pages):
            raise ValueError('invalid source pages')
        with torch.inference_mode():
            ix=torch.tensor(pages,device=self.dev,dtype=torch.int64)
            k=self.key.index_select(1,ix).contiguous()
            v=self.value.index_select(1,ix).contiguous()
            torch.npu.synchronize(self.dev)
            return k,v

    def import_pages(self, pages, payload):
        torch=self.torch
        self.enter()
        if not pages or len(set(pages))!=len(pages) or any(not 0<=idx<self.num_pages for idx in pages):
            raise ValueError('invalid target pages')
        if len(payload)!=2 or any(tuple(t.shape)!=(48,*paged_shape(len(pages))) or t.dtype!=torch.bfloat16
                                  or t.device.type!='npu' for t in payload):
            raise ValueError('unexpected KV transfer payload')
        with torch.inference_mode():
            ix=torch.tensor(pages,device=self.dev,dtype=torch.int64)
            # Explicitly device-to-device at the framework boundary. The
            # driver transport and performance still require site validation.
            k,v=(t.to(self.dev,non_blocking=False) for t in payload)
            self.key.index_copy_(1,ix,k)
            self.value.index_copy_(1,ix,v)
            torch.npu.synchronize(self.dev)
        return 2*prod(k.shape)*k.element_size()
