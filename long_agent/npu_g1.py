"""Compare real split Qwen 14B against full no-cache recomputation on 910B."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from .npu_ops_probe import bind
from .npu_qwen import NPUQwen

CASES = ((15, 1), (16, 2), (17, 5), (127, 16), (8190, 2))


def rank_valid(rank):
    return (len(rank['ids']) == 3 == len(rank['scores']) and
            len(set(rank['ids'])) == 3 and rank['scores'] == sorted(rank['scores'], reverse=True))


def run(model_root, out, run_id, *, allocation_run_id=None):
    out.mkdir(exist_ok=False)
    task, physical = bind(run_id, 2, allocation_run_id=allocation_run_id)
    import torch
    import torch_npu  # registers logical NPU devices after allocation validation
    if torch.npu.device_count() != 2:
        raise RuntimeError('two assigned cards are not visible as distinct logical devices')
    journal = out / 'g1-correctness.jsonl'
    begin = time.perf_counter_ns()

    def record(check, **data):
        line = json.dumps(dict(**data, check=check, run_id=run_id, task_id=task,
                               physical_ids=physical, elapsed_ns=time.perf_counter_ns()-begin),
                          sort_keys=True, allow_nan=False)
        with journal.open('a', encoding='utf-8') as f:
            f.write(line+'\n')
            f.flush()
            os.fsync(f.fileno())
        print(line, flush=True)

    record('allocation', status='STARTED')
    # Reserve equal pool sizes. D uses deliberately different, reverse physical pages.
    p = NPUQwen(model_root, 0, 1024)
    record('model_loaded', status='PASS', device=0, layers=p.key.shape[0], **p.device_memory())
    d = NPUQwen(model_root, 1, 1024)
    record('model_loaded', status='PASS', device=1, layers=d.key.shape[0], **d.device_memory())
    record('before_inference', status='STARTED', cases=CASES)
    prompt = lambda length, seed: [1+((i*1619+seed*769)%149000) for i in range(length)]
    for group in (CASES[:3], CASES[3:]):
        lens = [i for i, _ in group]
        inputs = [prompt(length, i+1) for i, length in enumerate(lens)]
        table, next_page = {}, 0
        for i, (length, _) in enumerate(group):
            occupied = (length+15)//16
            table[i] = list(range(next_page, next_page+occupied))
            next_page += occupied
        split, ranked = p.step(inputs, [0]*len(group), list(table.values()), prefill=True, topk=3)
        split_results = {i: [v] for i, v in enumerate(split)}
        split_logits = {i: [v] for i, v in enumerate(ranked)}
        next_dest = d.num_pages-1
        d_table = {}
        for i, src in table.items():
            length, budget = group[i]
            if budget == 1:
                continue
            dst = list(range(next_dest, next_dest-len(src), -1))
            next_dest -= len(src)
            d_table[i] = dst
            page = p.export_pages(src)
            amount = d.import_pages(dst, page)
            del page
            u, v = p.kv_sample(src, length), d.kv_sample(dst, length)
            if not torch.isfinite(u.float()).all() or not torch.equal(u, v):
                record('actual_kv_sample', case=length, max_out=budget, status='FAIL',
                       src_pages=src, dst_pages=dst, bytes=amount)
                raise RuntimeError('migrated page content mismatch or nonfinite values')
            raw = u.contiguous().view(torch.uint8).numpy()
            record('actual_kv_sample', case=length, max_out=budget, status='PASS',
                   src_pages=src, dst_pages=dst, bytes=amount, dtype=str(u.dtype), shape=list(u.shape),
                   sampled_positions=[0, length-1], sample_sha256=hashlib.sha256(raw).hexdigest())
        for j in range(1, max(b for _, b in group)):
            active = [i for i in d_table if group[i][1] > j]
            pos = [lens[i]+j-1 for i in active]
            for i, start in zip(active, pos):
                if len(d_table[i])*16 <= start:
                    d_table[i].append(next_dest)
                    next_dest -= 1
            more, top = d.step([[split_results[i][-1]] for i in active], pos,
                               [d_table[i] for i in active], prefill=False, topk=3)
            for i, one, ranks in zip(active, more, top):
                split_results[i].append(one)
                split_logits[i].append(ranks)
        for i, tokens in enumerate(inputs):
            target = split_results[i]
            observed = []
            for step in range(group[i][1]):
                x = tokens+observed
                needed = (len(x)+15)//16
                # Recompute from position zero through this step, without writing or reading KV.
                ref, ref_logits = p.step([x], [0], [list(range(needed))], prefill=True, topk=3, write_cache=False)
                ranks = split_logits[i][step]
                matched = ref[0] == target[step] and rank_valid(ranks) and rank_valid(ref_logits[0])
                record('no_cache_greedy_step', case=lens[i], step=step,
                       status='PASS' if matched else 'FAIL', ref_id=ref[0], split_id=target[step],
                       ref=ref_logits[0], split=ranks, total_input=len(x))
                if not matched:
                    raise RuntimeError('split and full recompute greedy token differ or ranks are invalid')
                observed.append(ref[0])
    record('all', status='PASS', cases=CASES, p_memory=p.device_memory(), d_memory=d.device_memory())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_id')
    p.add_argument('model_root', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--allocation-run-id', help='running eight-card parent Worker run ID')
    a = p.parse_args()
    run(a.model_root, a.output, a.run_id, allocation_run_id=a.allocation_run_id)


if __name__ == '__main__':
    main()
