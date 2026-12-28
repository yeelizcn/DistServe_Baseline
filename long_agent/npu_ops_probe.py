"""Bounded one-NPU operator check inside a NeuBox allocation, no model loaded."""
from __future__ import annotations

import argparse
import getpass
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path


def cli(*args):
    return json.loads(subprocess.run(['/usr/local/bin/neubox', '--json', *args], text=True, encoding='utf-8',
                                     stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     timeout=20, check=True).stdout)


_SAFE_RUN_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,120}')
_VISIBILITY_KEYS = ('ASCEND_RT_VISIBLE_DEVICES', 'ASCEND_VISIBLE_DEVICES')


def _mapped_ids(assigned, inventory):
    rows = {}
    for row in inventory:
        device = row.get('device')
        if device not in assigned:
            continue
        raw_id = row.get('npu_id')
        if (device in rows or row.get('mapping_certain') is not True or row.get('identity_ambiguous') or
                not (type(raw_id) is int and raw_id >= 0 or
                     isinstance(raw_id, str) and re.fullmatch(r'[0-9]+', raw_id))):
            raise RuntimeError('NeuBox allocation does not have a unique physical NPU mapping')
        rows[device] = int(raw_id)
    if rows.keys() != assigned or len(set(rows.values())) != len(assigned):
        raise RuntimeError('NeuBox allocation does not have a unique physical NPU mapping')
    return sorted(rows.values())


def bind(run_id, count, *, allocation_run_id=None):
    """Return Worker task ID and this process's ordered physical NPU subset.

    A standalone phase needs its own exact-size task. A bundled phase uses
    the unique running argv task for the parent ID, never the child ID, and
    must bind in a fresh process before Torch/TorchNPU can cache visibility.
    """
    bundled = allocation_run_id is not None
    lookup_id = allocation_run_id if bundled else run_id
    for value in (run_id, lookup_id):
        if not isinstance(value, str) or not _SAFE_RUN_ID.fullmatch(value):
            raise ValueError('invalid run ID for NeuBox allocation binding')
    if type(count) is not int or count < 0 or (bundled and count not in (1, 2, 8)):
        raise ValueError('invalid requested NPU count')
    if bundled and ('torch' in sys.modules or 'torch_npu' in sys.modules):
        raise RuntimeError('bundled NPU allocation must be bound before importing Torch or TorchNPU')

    owner = getpass.getuser()
    rows = cli('tasks', '--all', '-u', owner, '--command', re.escape(lookup_id))['queue']
    own = []
    for row in rows:
        argv = row.get('command_argv')
        if (row.get('status') == 'running' and row.get('user_id') == owner and row.get('kind') == 'task' and
                (not bundled or row.get('mode') == 'argv') and isinstance(argv, list) and
                all(isinstance(arg, str) for arg in argv) and lookup_id in argv):
            own.append(row)
    if len(own) != 1:
        raise RuntimeError('cannot prove a unique running own NeuBox argv task')

    allocation = own[0]
    task_id, devices = allocation.get('task_id'), allocation.get('devices')
    required = 8 if bundled else count
    if (not isinstance(task_id, str) or not task_id or type(allocation.get('device_num')) is not int or
            allocation['device_num'] != required or not isinstance(devices, list) or len(devices) != required or
            any(not isinstance(device, str) or not device for device in devices) or len(set(devices)) != required):
        raise RuntimeError('cannot prove exactly the requested own NeuBox devices')
    parent = _mapped_ids(set(devices), cli('devices')['devices'])
    ids = parent[:count]
    selected = {str(i) for i in ids}
    allowed = (selected, {str(i) for i in parent}) if bundled else (selected,)
    for key in _VISIBILITY_KEYS:
        value = os.environ.get(key)
        if value is None or (not bundled and not value):
            continue
        previous = value.split(',')
        if set(previous) not in allowed or (bundled and len(previous) != len(set(previous))):
            raise RuntimeError(f'{key} disagrees with the assigned NPU set')

    visible = ','.join(map(str, ids))
    # Validate both inherited masks before changing either one. Only narrow
    # within the proven eight-device parent; never widen an existing mask.
    if bundled and 'ASCEND_VISIBLE_DEVICES' in os.environ:
        os.environ['ASCEND_VISIBLE_DEVICES'] = visible
    os.environ['ASCEND_RT_VISIBLE_DEVICES'] = visible
    return task_id, ids


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_id')
    p.add_argument('out', type=Path)
    p.add_argument('--allocation-run-id', help='running eight-card parent Worker run ID')
    a = p.parse_args()
    if a.out.exists():
        raise RuntimeError('probe output exists')
    a.out.mkdir()
    task, assigned = bind(a.run_id, 1, allocation_run_id=a.allocation_run_id)
    import torch
    import torch_npu
    from .npu_qwen import paged_rows, paged_shape, write_paged
    torch.set_num_threads(2)
    if torch.npu.device_count() != 1:
        raise RuntimeError('toolkit did not expose exactly the configured NPU device')
    torch.npu.set_device(0)
    dev = torch.device('npu:0')

    def record(check, **fields):
        data = dict(check=check, worker_task_id=task, assigned_npu_ids=assigned, **fields)
        with (a.out/'checks.jsonl').open('a', encoding='utf-8') as f:
            print(json.dumps(data), file=f, flush=True)
            os.fsync(f.fileno())
        print(json.dumps(data), flush=True)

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

        # Non-contiguous block IDs and mixed 16/17 lengths. Use exactly the
        # same BnNBsD layout and row writer as the production P→D executor.
        kc = torch.zeros(paged_shape(5),device=dev,dtype=dtype)
        vc = torch.zeros(paged_shape(5),device=dev,dtype=dtype)
        slots = [*range(3*16,4*16),16,*range(4*16,5*16)]
        kv_row_indices = paged_rows(slots,torch,dev)
        write_paged(kc,kv_row_indices,k.to(dev))
        write_paged(vc,kv_row_indices,v.to(dev))
        table=torch.tensor([[3,1],[4,0]],dtype=torch.int32,device=dev)
        dq=rand(2,40,128)
        got=torch_npu.npu_fused_infer_attention_score(dq.reshape(2,1,-1).to(dev),kc,vc,
              num_heads=40,num_key_value_heads=8,input_layout='BSH',scale=scale,
              actual_seq_lengths=[1,1],actual_seq_lengths_kv=[17,16],block_table=table,block_size=16)[0]
        ref=torch.cat([reference(dq[i:i+1],k[s:t],v[s:t]) for i,(s,t) in enumerate(((0,17),(17,33)))])
        e=error(got.reshape(2,40,128),ref)
        if not math.isfinite(e) or e>0.003: raise RuntimeError(f'paged attention max absolute error {e}')
        record('paged_d_attention',status='PASS',max_abs=e, cache_layout=list(kc.shape), cache_format='BnNBsD', kv_lengths=[17,16])
    with (a.out/'PASS').open('x',encoding='ascii') as done:
        done.write(task+'\n')
        done.flush()
        os.fsync(done.fileno())


if __name__=='__main__':
    main()
