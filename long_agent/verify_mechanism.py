"""Cross-check physical P/D mechanism trace against the frozen input and raw token stream."""
from __future__ import annotations

import math
from array import array
from collections import Counter
from dataclasses import dataclass, field

from .artifacts import rows_json
from .dataset import ValidationError

PAGE_BYTES = 2*48*16*8*128*2


def check(test, why):
    if not test:
        raise ValidationError(f'mechanism: {why}')


@dataclass
class Call:
    budget: int
    n_in: int
    route: int = -1
    submitted: int = -1
    arrivals: array = field(default_factory=lambda: array('Q'))
    tokens: array = field(default_factory=lambda: array('I'))
    produced: int = 0
    p: int = -1
    p_end: int = -1
    migration_end: int = -1


def verify_mechanism(root, data, run):
    phase = run['phase']
    g2 = phase in {'G2-sample','G2-32'}
    phys = run.get('device_map')
    check(isinstance(phys,list) and len(phys) == len(set(phys)) == 8 and all(type(i) is int for i in phys),
          'ordered eight-device allocation missing')
    calls = {c.request_id:Call(c.budget,len(c.token_ids)) for turns in data.sessions.values() for c in turns}
    eid = {}
    # Replay metric verifier has already checked inputs, order, association and exact event coverage.
    for e in rows_json(root/'events.jsonl'):
        if e['event'] == 'submit':
            c = calls[e['request_id']]
            c.route, c.submitted = e['d_replica'], e['t_ns']
            eid[e['engine_request_id']] = c
        elif e['event'] == 'token':
            c = calls[e['request_id']]
            token_id = e.get('token_id')
            check(type(token_id) is int and 0 <= token_id < 152064, 'verified actual output token is missing')
            c.tokens.append(token_id)
            c.arrivals.append(e['t_ns'])
    check(len(eid) == len(calls), 'did not cover every replay call')
    counts = [0]*8
    last_end = [-1]*8
    last_d = [set() for _ in range(4)]
    d_batched = [dict() for _ in range(4)]
    d_refill = None
    batches = Counter()
    forwards = set()
    num_moves = move_bytes = 0
    for e in rows_json(root/'mechanism.jsonl'):
        start, end = e.get('t_begin_ns'), e.get('t_done_ns')
        check(type(start) is int and type(end) is int and run['T0_ns'] <= start < end <= run['end_ns'],
              'forward/transfer interval outside measured run')
        if e.get('event') == 'migration':
            c = eid.get(e.get('engine_request_id'))
            check(c is not None and c.budget > 1 and c.produced == 1 and
                  c.p == e.get('from_p') and c.p_end <= start and c.route == e.get('to_d') and
                  c.migration_end == -1, 'duplicate, mistimed or misrouted P→D transfer')
            src, dst = e['src_pages'], e['dst_pages']
            n = (c.n_in+15)//16
            check(len(src) == len(dst) == len(set(src)) == len(set(dst)) == n and
                  all(type(v) is int and 0 <= v < 1536 for v in src) and
                  all(type(v) is int and 0 <= v < 4096 for v in dst) and e['bytes'] == n*PAGE_BYTES,
                  'migration page ownership or byte count mismatch')
            c.migration_end = end
            num_moves += 1
            move_bytes += e['bytes']
            continue
        check(e.get('event') == 'forward', 'unknown mechanism event')
        device, replica, stage, f = e['logical_device'],e['replica'],e['stage'],e['forward_id']
        check(type(replica) is int and 0 <= replica < 4 and stage in {'P','D'} and
              type(device) is int and device == replica+(0 if stage == 'P' else 4) and
              type(f) is int and f > 0 and f not in forwards and last_end[device] <= start,
              'logical assignment, forward identity, or per-device order mismatch')
        forwards.add(f)
        last_end[device] = end
        counts[device] += 1
        ids, in_lengths, pos, out = (e[k] for k in ('engine_request_ids','input_lengths','positions','output_token_ids'))
        width = len(ids)
        check(0 < width <= (4 if stage == 'P' else 8) and width == len(set(ids)) == len(in_lengths) == len(pos) == len(out) and
              all(type(i) is int for i in ids+in_lengths+pos+out), 'invalid batch size or row shape')
        if g2:
            duration = e.get('npu_stream_ms')
            check(type(duration) in (int,float) and math.isfinite(duration) and duration > 0,
                  'G2 lacks NPU stream elapsed timing')
        if stage == 'P':
            check(sum(in_lengths) <= 16384, 'P input token batch budget exceeded')
            batches[width] += 1
        for i, n_in, position, token in zip(ids,in_lengths,pos,out):
            c = eid.get(i)
            check(c is not None and c.submitted <= start and c.produced < c.budget and
                  c.tokens[c.produced] == token and end <= c.arrivals[c.produced],
                  'orphan forward entry, token mismatch, or output-before-compute time')
            if stage == 'P':
                check(c.p == -1 and c.produced == 0 and position == 0 and n_in == c.n_in,
                      'P did not recompute the full prompt exactly once')
                c.p, c.p_end = replica, end
            else:
                check(c.route == replica and 0 <= c.migration_end <= start and c.p >= 0 and
                      n_in == 1 and position == c.n_in+c.produced-1,
                      'D did not follow migration, one-token step or exact positions')
            c.produced += 1
        if stage == 'D' and g2:
            curr = set(ids)
            prev = last_d[replica]
            stayed = curr & prev
            finished = {i for i in prev-curr if eid[i].produced == eid[i].budget}
            entered = curr-prev
            # A previously observed drop can be followed by admission on a later
            # step, provided that the same unfinished long session never left the D batch.
            prior = d_batched[replica]
            d_batched[replica] = {i:prior.get(i) or sorted(finished) for i in stayed if i in prior or finished}
            if d_refill is None and entered and d_batched[replica]:
                stay = min(d_batched[replica])
                d_refill = dict(replica=replica, persisting=stay, finished=d_batched[replica][stay],
                                admitted=sorted(entered), forward_id=f)
            last_d[replica] = curr
    check(all(c.produced == c.budget and (c.migration_end >= 0) == (c.budget > 1) for c in eid.values()),
          'incomplete forward/transfer coverage or illegal one-token transfer')
    check(len(forwards) == sum(counts) and (not forwards or min(forwards) == 1 and max(forwards) == len(forwards)),
          'incomplete forward ID sequence')
    proof = run['mechanism']
    work = sorted(i for i,n in zip(phys,counts) if n)
    check(proof['trace'] == 'mechanism.jsonl' and proof['actual_forward_calls'] == {str(i):n for i,n in zip(phys,counts)} and
          proof['work_devices'] == work and proof['p_to_d_transfers'] == num_moves and proof['p_to_d_bytes'] == move_bytes,
          'reported device work or transfer totals differ from raw trace')
    if phase != 'G2-sample':
        check(len(work) == 8, 'not all eight assigned cards processed real batches')
    if phase == 'G2-32':
        check(batches[1] and sum(batches[b] for b in (2,3,4)) and d_refill is not None,
              'missing P single/mixed-width or D continuous replacement witness')
    return dict(work_devices=work,prefill_batches_by_size=dict(batches),decode_refill_witness=d_refill,
                transfers=num_moves,transfer_bytes=move_bytes)
