"""Independently recompute latency and throughput from the raw replay event stream."""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from .dataset import Dataset, ValidationError


@dataclass
class State:
    ready: int | None = None
    submit: int | None = None
    first: int | None = None
    second: int | None = None
    last: int | None = None
    done: int | None = None
    engine_id: int | None = None
    n: int = 0


def stats(items: list[float | None]) -> dict:
    values = sorted(v for v in items if v is not None)
    n = len(values)
    return dict(valid=n, null=len(items)-n, mean=math.fsum(values)/n if n else None,
                **{f'p{p}': values[(p*n + 99)//100-1] if n else None for p in (50, 95, 99)})


def classify(rows: list[dict]) -> dict:
    return {kind: dict(calls=len(group), **{field: stats([r[field] for r in group])
                                          for field in ('TTFT_ms', 'TTST_ms', 'TPOT_ms_per_token')})
            for kind, group in (('all', rows), ('prefill', [r for r in rows if r['kind'] == 'prefill']),
                                ('reprefill', [r for r in rows if r['kind'] == 'reprefill']))}


def recompute(data: Dataset, events: Iterable[dict], run_id: str, *, d_replicas: int = 4,
              active_sessions: int = 8) -> dict:
    if type(d_replicas) is not int or d_replicas < 1 or type(active_sessions) is not int or active_sessions < 1:
        raise ValidationError('invalid verification capacities')
    ordered = data.ordered_sessions()
    routes = {sid: i % d_replicas for i, sid in enumerate(ordered)}
    calls = {c.request_id: c for sid in ordered for c in data.sessions[sid]}
    states = {rid: State() for rid in calls}
    next_session: list[list[str]] = [[sid for sid in ordered if routes[sid] == d] for d in range(d_replicas)]
    admitted = [0] * d_replicas
    active: list[set[str]] = [set() for _ in range(d_replicas)]
    id_map: set[int] = set()
    t0 = None
    for e in events:
        if not isinstance(e, dict):
            raise ValidationError('event not an object')
        op, ts, rid = e.get('event'), e.get('t_ns'), e.get('request_id')
        if e.get('run_id') != run_id or type(ts) is not int or ts < 0:
            raise ValidationError('invalid run ID or event timestamp')
        if op == 't0':
            if t0 is not None or 'request_id' in e:
                raise ValidationError('duplicate or malformed barrier')
            t0 = ts
            continue
        if t0 is None or ts < t0 or not isinstance(rid, str) or rid not in states:
            raise ValidationError('event prior to barrier or unknown request')
        s, c = states[rid], calls[rid]
        d = routes[c.session_id]
        if op == 'ready':
            pred = states[c.previous_request_id].done if c.previous_request_id is not None else t0
            if s.ready is not None or pred is None or ts != pred or e.get('d_replica') != d:
                raise ValidationError('duplicate, out-of-order, misrouted or incorrect ready event')
            s.ready = ts
        elif op == 'submit':
            engine_id = e.get('engine_request_id')
            if (s.submit is not None or s.ready is None or ts < s.ready or e.get('d_replica') != d or
                type(engine_id) is not int or engine_id < 0 or engine_id in id_map):
                raise ValidationError('duplicate, unordered, misrouted or invalid submission')
            if not c.turn_index:
                index = admitted[d]
                if len(active[d]) >= active_sessions or index >= len(next_session[d]) or next_session[d][index] != c.session_id:
                    raise ValidationError('session admission order or capacity violated')
                admitted[d] += 1
                active[d].add(c.session_id)
            elif c.session_id not in active[d]:
                raise ValidationError('submission without active session')
            id_map.add(engine_id)
            s.submit, s.engine_id = ts, engine_id
        elif op == 'token':
            seq = e.get('seq')
            bound = s.submit if s.last is None else s.last
            if (s.done is not None or bound is None or ts < bound or type(seq) is not int or
                seq != s.n+1 or seq > c.budget or e.get('stage') != ('P' if seq == 1 else 'D')):
                raise ValidationError('token out of order or budget, duplicate, or wrong stage')
            s.n, s.last = seq, ts
            if seq == 1:
                s.first = ts
            elif seq == 2:
                s.second = ts
        elif op == 'done':
            if (s.done is not None or s.last is None or ts < s.last or s.n != c.budget or
                type(e.get('n_out')) is not int or e['n_out'] != s.n or type(e.get('H_used')) is not int or
                e['H_used'] != 0 or type(e.get('recompute_tokens')) is not int or
                e['recompute_tokens'] != len(c.token_ids)):
                raise ValidationError('done event incomplete, duplicated, or inconsistent with planned compute')
            s.done = ts
            if c.turn_index == len(data.sessions[c.session_id])-1:
                active[d].remove(c.session_id)
        else:
            raise ValidationError('unknown event type')
    if t0 is None or not states or any(s.done is None for s in states.values()):
        raise ValidationError('incomplete run')
    end = max(s.done for s in states.values())
    if end <= t0:
        raise ValidationError('nonpositive JCT')

    rows = []
    for rid, c in calls.items():
        s = states[rid]
        rows.append(dict(c.metadata(), run_id=run_id, engine_request_id=s.engine_id,
                         d_replica=routes[c.session_id], t_ready_ns=s.ready, t_submit_ns=s.submit,
                         t1_ns=s.first, t2_ns=s.second, t_last_ns=s.last, t_done_ns=s.done,
                         n_out=s.n, H_used=0, recompute_tokens=len(c.token_ids),
                         TTFT_ms=(s.first-s.ready)/1e6, driver_queue_ms=(s.submit-s.ready)/1e6,
                         service_ttft_ms=(s.first-s.submit)/1e6,
                         TTST_ms=(s.second-s.ready)/1e6 if s.n > 1 else None,
                         TPOT_ms_per_token=(s.last-s.first)/(s.n-1)/1e6 if s.n > 1 else None,
                         null_reason=None if s.n > 1 else 'single_output_token', status='success'))
    session_rows: dict[str, list[dict]] = defaultdict(list)
    task_rows: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        session_rows[row['session_id']].append(row)
        task_rows[row['instance_id']].append(row)

    def aggregate(group: list[dict]) -> dict:
        first = min(r['t_ready_ns'] for r in group)
        last = max(r['t_done_ns'] for r in group)
        return dict(t_first_ready_ns=first, t_last_done_ns=last, duration_s=(last-first)/1e9,
                    calls=len(group), sessions=len({r['session_id'] for r in group}),
                    output_tokens=sum(r['n_out'] for r in group), status='success')

    jct_s = (end-t0)/1e9
    count_output = sum(r['n_out'] for r in rows)
    return dict(calls=rows, sessions=[dict(session_id=sid, instance_id=g[0]['instance_id'], **aggregate(g))
                                      for sid, g in session_rows.items()],
                tasks=[dict(instance_id=iid, metrics=classify(g), **aggregate(g)) for iid, g in task_rows.items()],
                summary=dict(run_id=run_id, T0_ns=t0, end_ns=end, JCT_s=jct_s, output_tokens=count_output,
                             output_tokens_per_s=count_output/jct_s, calls_per_s=len(rows)/jct_s,
                             sessions_per_s=len(session_rows)/jct_s, by_kind=classify(rows)))
