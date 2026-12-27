"""Audit frozen local Qwen2.5-14B weights without loading tensors or running model code."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from .artifacts import load_json
from .dataset import ValidationError, sha256_file, unique_fields

CONFIG = dict(model_type='qwen2', hidden_size=5120, intermediate_size=13824, num_hidden_layers=48,
              num_attention_heads=40, num_key_value_heads=8, hidden_act='silu', use_sliding_window=False,
              tie_word_embeddings=False, vocab_size=152064, torch_dtype='bfloat16')


def expected_tensors():
    shapes = {'model.embed_tokens.weight': [152064,5120], 'model.norm.weight': [5120],
              'lm_head.weight': [152064,5120]}
    for i in range(48):
        l = f'model.layers.{i}.'
        shapes[l+'input_layernorm.weight'] = shapes[l+'post_attention_layernorm.weight'] = [5120]
        for projection, width in (('q',5120),('k',1024),('v',1024)):
            shapes[l+f'self_attn.{projection}_proj.weight'] = [width,5120]
            shapes[l+f'self_attn.{projection}_proj.bias'] = [width]
        shapes[l+'self_attn.o_proj.weight'] = [5120,5120]
        shapes[l+'mlp.gate_proj.weight'] = shapes[l+'mlp.up_proj.weight'] = [13824,5120]
        shapes[l+'mlp.down_proj.weight'] = [5120,13824]
    return shapes


def audit(root: Path, hash_weights: bool):
    cfg = load_json(root/'config.json')
    if any(cfg.get(k) != v or type(cfg.get(k)) is not type(v) for k,v in CONFIG.items()):
        raise ValidationError('model config is not the expected dense Qwen2.5-14B BF16 architecture')
    if (cfg.get('rope_theta') != 1_000_000 or cfg.get('rms_norm_eps') != 1e-6 or cfg.get('rope_scaling') or
        cfg.get('max_position_embeddings', 0) < 8192):
        raise ValidationError('unexpected position or normalization semantics')
    index = load_json(root/'model.safetensors.index.json')
    expected = expected_tensors()
    shards = [f'model-{i:05}-of-00008.safetensors' for i in range(1,9)]
    weight_map = index.get('weight_map')
    if not isinstance(weight_map, dict) or set(weight_map) != set(expected) or set(weight_map.values()) != set(shards):
        raise ValidationError('index tensor names or shard set differ from expected')
    assets = {}
    payload_bytes = 0
    for shard in shards:
        path = root/shard
        total = path.stat().st_size
        with path.open('rb') as f:
            header_len = int.from_bytes(f.read(8), 'little')
            if not 2 <= header_len <= min(16<<20, total-8):
                raise ValidationError('invalid safetensors header size')
            raw = f.read(header_len)
        header = json.loads(raw, object_pairs_hook=unique_fields)
        header.pop('__metadata__', None)
        if set(header) != {k for k,v in weight_map.items() if v==shard}:
            raise ValidationError('safetensors shard header disagrees with index')
        spans = []
        for name, record in header.items():
            if (record.get('dtype') != 'BF16' or record.get('shape') != expected[name]):
                raise ValidationError(f'wrong tensor shape/dtype: {name}')
            a,b = record['data_offsets']
            if type(a) is not int or type(b) is not int or a < 0 or b-a != 2*math.prod(expected[name]):
                raise ValidationError(f'invalid tensor extent: {name}')
            spans.append((a,b))
        offset = 0
        for a,b in sorted(spans):
            if offset != a:
                raise ValidationError('gap or overlap in tensor payload')
            offset = b
        if offset != total-8-header_len:
            raise ValidationError('unexpected shard length (truncated or extra payload)')
        payload_bytes += offset
        assets[shard] = dict(bytes=total, header_sha256=hashlib.sha256(raw).hexdigest(),
                             sha256=sha256_file(path) if hash_weights else None)
    if index.get('metadata', {}).get('total_size') != payload_bytes:
        raise ValidationError('index total size does not match tensor payload bytes')
    for n in ('config.json','generation_config.json','model.safetensors.index.json','tokenizer.json',
              'tokenizer_config.json','merges.txt','vocab.json'):
        assets[n] = dict(bytes=(root/n).stat().st_size, sha256=sha256_file(root/n))
    fingerprint = hashlib.sha256(json.dumps(assets, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return dict(status='LOCAL_WEIGHTS_HASHED' if hash_weights else 'LOCAL_LAYOUT_CHECKED',
                tensors=len(expected), payload_bytes=payload_bytes, head_dim=128, layers=48,
                kv_bytes_per_token=2*48*8*128*2, fingerprint=fingerprint, assets=assets)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--hash-weights', action='store_true')
    a = p.parse_args()
    print(json.dumps(audit(a.root, a.hash_weights), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
