"""Bounded one-NPU operator check inside a NeuBox allocation, no model loaded."""
from __future__ import annotations

import argparse
import getpass
import json
import math
import os
import subprocess
import sys
from pathlib import Path


def cli(*args):
    return json.loads(subprocess.run(['/usr/local/bin/neubox', '--json', *args], text=True, encoding='utf-8',
                                     stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     timeout=20, check=True).stdout)


def bind(run_id, count):
    rows = cli('tasks', '--all', '-u', getpass.getuser(), '--command', run_id)['queue']
    own = [r for r in rows if r.get('status') == 'running' and r.get('user_id') == getpass.getuser()
           and r.get('kind') == 'task' and run_id in r.get('command_argv', [])]
    if len(own) != 1 or own[0].get('device_num') != count or len(own[0].get('devices', [])) != count:
        raise RuntimeError('cannot prove exactly the requested own NeuBox devices')
    expected = set(own[0]['devices'])
    inventory = cli('devices')['devices']
    ids = sorted(int(r['npu_id']) for r in inventory if r['device'] in expected and
                 r.get('mapping_certain') is True and not r.get('identity_ambiguous'))
    if len(set(ids)) != count:
        raise RuntimeError('NeuBox allocation does not have a unique physical NPU mapping')
    for k in ('ASCEND_RT_VISIBLE_DEVICES', 'ASCEND_VISIBLE_DEVICES'):
        if os.environ.get(k):
            previous = os.environ[k].split(',')
            if set(previous) != {str(i) for i in ids}:
                raise RuntimeError(f'{k} disagrees with the assigned NPU set')
    os.environ['ASCEND_RT_VISIBLE_DEVICES'] = ','.join(map(str,ids))
    return own[0]['task_id'], ids


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_id')
    p.add_argument('out', type=Path)
    a = p.parse_args()
    if a.out.exists():
        raise RuntimeError('probe output exists')
    a.out.mkdir()
    task, assigned = bind(a.run_id, 1)
    import torch
    import torch_npu
    torch.set_num_threads(2)
    if torch.npu.device_count() != 1:
        raise RuntimeError('toolkit did not expose exactly the configured NPU device')
    torch.npu.set_device(0)
    dev = torch.device('npu:0')
    rows = []

    def record(check, **fields):
        data = dict(check=check, worker_task_id=task, assigned_npu_ids=assigned, **fields)
        with (a.out/'checks.jsonl').open('a', encoding='utf-8') as f:
            print(json.dumps(data), file=f, flush=True)
            os.fsync(f.fileno())
        print(json.dumps(data), flush=True)
        rows.append(data)

    def error(obs, expected):
        return float((obs.cpu().float()-expected.float()).abs().max())

    def reference(q,k,v,is_causal=False):
        q = q.transpose(0,1).unsqueeze(0).float()
        k = k.transpose(0,1).unsqueeze(0).repeat_interleave(5,dim=1).float()
        v = v.transpose(0,1).unsqueeze(0).repeat_interleave(5,dim=1).float()
        return torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=is_causal).squeeze(0).transpose(0,1)

    g = torch.Generator().manual_seed(20261228)
    dtype = torch.bfloat16
    scale = 128**-0.5
    def rand(*shape): return torch.randn(shape,generator=g).to(dtype)*0.25
    torch.npu.synchronize()
    record('device', status='PASS', name=torch.npu.get_device_name(0), dtype=str(dtype))
    q,k,v = rand(33,40,128),rand(33,8,128),rand(33,8,128)
    ends = [17,33]
    mask = torch.ones((2048,2048),dtype=torch.bool,device=dev).triu_(1)
    with torch.inference_mode():
        got = torch_npu.npu_fusion_attention(q.to(dev),k.to(dev),v.to(dev),40,'TND',atten_mask=mask,
                                                scale=scale, keep_prob=1., pre_tockens=2147483647,
                                                next_tockens=0, actual_seq_qlen=ends, actual_seq_kvlen=ends,
                                                sparse_mode=3)[0]
        ref = torch.cat([reference(q[i:j], k[i:j], v[i:j], True) for i,j in ((0,17),(17,33))])
        e=error(got,ref)
        if not math.isfinite(e) or e>0.003: raise RuntimeError(f'packed attention max absolute error {e}')
        record('packed_p_attention', status='PASS', max_abs=e, members=[17,16])

        # Non-contiguous block IDs and mixed 16/17 lengths. Direct tensor
        # writes avoid assuming ScatterPaKvCache layout support in the probe.
        kc = torch.zeros((5,16,8,128),device=dev,dtype=dtype)
        vc = torch.zeros_like(kc)
        kc[3].copy_(k[:16]); kc[1,0].copy_(k[16]); kc[4].copy_(k[17:])
        vc[3].copy_(v[:16]); vc[1,0].copy_(v[16]); vc[4].copy_(v[17:])
        table=torch.tensor([[3,1],[4,0]],dtype=torch.int32,device=dev)
        dq=rand(2,40,128)
        got=torch_npu.npu_fused_infer_attention_score(dq.reshape(2,1,-1).to(dev),kc,vc,
              num_heads=40,num_key_value_heads=8,input_layout='BSH',scale=scale,
              actual_seq_lengths=[1,1],actual_seq_lengths_kv=[17,16],block_table=table,block_size=16)[0]
        ref=torch.cat([reference(dq[i:i+1],k[s:t],v[s:t]) for i,(s,t) in enumerate(((0,17),(17,33)))])
        e=error(got.reshape(2,40,128),ref)
        if not math.isfinite(e) or e>0.003: raise RuntimeError(f'paged attention max absolute error {e}')
        record('paged_d_attention',status='PASS',max_abs=e, cache_layout=[5,16,8,128], kv_lengths=[17,16])
    (a.out/'PASS').write_text(task+'\n',encoding='ascii')


if __name__=='__main__':
    main()
