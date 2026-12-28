"""Check raw A4/G1 numerics evidence; does not authenticate Worker or release."""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

from .dataset import ValidationError, sha256_file
from .npu_g1 import CASES

HEX256 = re.compile(r'[a-f0-9]{64}\Z')


def require(value, why):
    if not value:
        raise ValidationError(why)


def rows(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def verify_kernels(root, task_id, devices):
    path = root / 'checks.jsonl'
    data = rows(path)
    expected = ['device','packed_p_attention','paged_d_attention']
    require([r['check'] for r in data] == expected, 'missing, duplicate or unexpected kernel checks')
    require(len(devices) == 1 and all(r['worker_task_id'] == task_id and r['assigned_npu_ids'] == devices and
                                      r['status'] == 'PASS' for r in data), 'wrong kernel attempt/device or failed check')
    require(data[0]['dtype'] == 'torch.bfloat16' and '910' in data[0]['name'], 'kernel probe dtype/device mismatch')
    require(data[1]['members'] == [17,16] and data[2]['kv_lengths'] == [17,16] and
            data[2]['cache_layout'] == [5,8,16,128] and data[2].get('cache_format') == 'BnNBsD',
            'wrong test lengths or layout')
    errors = {r['check']: r['max_abs'] for r in data[1:]}
    require(all(type(x) in (int,float) and math.isfinite(x) and 0 <= x <= 0.003 for x in errors.values()),
            'invalid or out-of-tolerance attention error')
    require((root / 'PASS').read_text(encoding='ascii').strip() == task_id, 'kernel probe marker/task mismatch')
    return dict(rows_sha256=sha256_file(path), errors=errors)


def _check_rank(record, selected):
    ids, scores = record['ids'], record['scores']
    return (len(ids) == len(scores) == 3 and len(set(ids)) == 3 and selected in ids and
            all(type(i) is int and 0 <= i < 152064 for i in ids) and
            all(type(s) in (float,int) and math.isfinite(s) for s in scores) and
            sorted(scores,reverse=True) == scores and scores[ids.index(selected)] == scores[0])


def verify_g1(root, task_id, devices, run_id):
    path = root / 'g1-correctness.jsonl'
    data = rows(path)
    expected_tokens = {(length, step) for length,budget in CASES for step in range(budget)}
    expected_kv = {length for length,budget in CASES if budget > 1}
    budgets = dict(CASES)
    require(len(devices) == len(set(devices)) == 2 and len(data) == 5+len(expected_tokens)+len(expected_kv),
            'wrong number of G1 records or distinct allocations')
    require([r['check'] for r in data[:4]] == ['allocation','model_loaded','model_loaded','before_inference'] and
            [r['status'] for r in data[:4]] == ['STARTED','PASS','PASS','STARTED'] and
            data[1]['device'] == 0 and data[2]['device'] == 1 and data[1]['layers'] == data[2]['layers'] == 48 and
            data[-1]['check'] == 'all' and data[-1]['status'] == 'PASS' and
            all(data[i]['cases'] == [list(c) for c in CASES] for i in (3,-1)), 'G1 prologue/epilogue mismatch')
    ts = -1
    got_tokens, got_kv = set(), set()
    for i,r in enumerate(data):
        require(r['task_id'] == task_id and r['run_id'] == run_id and r['physical_ids'] == devices and
                type(r['elapsed_ns']) is int and r['elapsed_ns'] > ts, 'wrong G1 attempt, allocation or invalid timeline')
        ts = r['elapsed_ns']
        if i < 4 or i == len(data)-1:
            continue
        require(r['status'] == 'PASS', 'G1 includes a failed record')
        length = r['case']
        if r['check'] == 'actual_kv_sample':
            pages = (length+15)//16
            src, dst = r['src_pages'], r['dst_pages']
            require(length in expected_kv-got_kv and budgets[length] == r['max_out'] and
                    len(src) == len(dst) == len(set(src)) == len(set(dst)) == pages and
                    all(type(v) is int and 0 <= v < 1024 for v in src+dst) and src != dst and
                    r['bytes'] == pages*3145728 and r['sampled_positions'] == [0,length-1] and
                    r['dtype'] == 'torch.bfloat16' and r['shape'] == [4,48,8,128] and HEX256.fullmatch(r['sample_sha256']),
                    'wrong KV migration extent, placement or sample proof')
            got_kv.add(length)
        elif r['check'] == 'no_cache_greedy_step':
            seq = r['step']
            require((length,seq) in expected_tokens-got_tokens and r['total_input'] == length+seq and
                    r['ref_id'] == r['split_id'] and _check_rank(r['ref'],r['ref_id']) and
                    _check_rank(r['split'],r['split_id']), 'wrong/missing greedy output or score evidence')
            got_tokens.add((length,seq))
        else:
            raise ValidationError('unexpected numerical evidence record')
    require(got_tokens == expected_tokens and got_kv == expected_kv, 'incomplete G1 coverage')
    return dict(rows_sha256=sha256_file(path), compared_steps=len(got_tokens), migrated_cases=len(got_kv))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=['kernels','g1'])
    p.add_argument('output', type=Path)
    p.add_argument('--task-id', required=True)
    p.add_argument('--physical-ids', required=True, nargs='+', type=int)
    p.add_argument('--run-id')
    a = p.parse_args()
    if a.phase == 'kernels':
        data = verify_kernels(a.output, a.task_id, sorted(a.physical_ids))
    else:
        require(a.run_id, 'G1 run ID required')
        data = verify_g1(a.output, a.task_id, sorted(a.physical_ids), a.run_id)
    print(json.dumps(dict(status='NUMERICS_RECOMPUTED_NOT_WORKER_VALIDATED', task_id=a.task_id, **data),
                     sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
