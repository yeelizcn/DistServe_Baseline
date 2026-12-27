"""Local fixtures only; no accelerator, NeuBox, or measured performance results."""
import asyncio
import itertools
import json
import unittest

from long_agent.dataset import ValidationError, validate_rows
from long_agent.metrics import recompute
from long_agent.replay import End, Token, replay


def row(sid='a', turn=0, budget=4):
    x = list(range(50, 66)) + [77 + turn]
    return dict(request_id=f'{sid}-{turn}', instance_id='task-'+sid, session_id=sid,
                traj_id='trajectory-'+sid, source_revision='abc123', shard='ticks-0', row=1,
                turn_index=turn, previous_request_id=f'{sid}-{turn-1}' if turn else None,
                token_ids=x, reference_output_ids=[99]*budget,
                history_tokens=16 if turn else 0, new_tokens=1 if turn else len(x),
                kind='reprefill' if turn else 'prefill', max_output_tokens=budget,
                mode='offline_reference_replay')


def dataset(*rows):
    return validate_rows(json.dumps(r).encode('utf-8') + b'\n' for r in rows)


def fixed_events(budget=4):
    values = [('t0', 0, {}), ('ready', 0, dict(d_replica=0)),
              ('submit', 10, dict(d_replica=0, engine_request_id=0))]
    for i, ms in enumerate([100, 130, 160, 190][:budget], 1):
        values.append(('token', ms, dict(seq=i, stage='P' if i == 1 else 'D')))
    values.append(('done', 200, dict(n_out=budget, H_used=0, recompute_tokens=17)))
    return [dict(event=e, t_ns=ms*1_000_000, run_id='test', **k,
                 **({'request_id': 'a-0'} if e != 't0' else {})) for e, ms, k in values]


class Inputs(unittest.TestCase):
    def test_align_only_common_prefix(self):
        d = dataset(row(turn=1), row())
        self.assertEqual(d.counts(), (1, 1, 2, 1))
        records = list(d.normalized())
        self.assertEqual(records[1]['H_ref'], 16)
        self.assertEqual(records[1]['reference_new_tokens'], 1)
        self.assertNotEqual(records[0]['input_sha256'], records[1]['input_sha256'])
        self.assertTrue(d.sessions['a'][0].token_ids.readonly)

    def test_corrupt_rows_rejected(self):
        for changed in (dict(history_tokens=0), dict(history_tokens=1), dict(previous_request_id='other'),
                        dict(turn_index=2), dict(instance_id='other'), dict(kind='prefill'),
                        dict(max_output_tokens=3), dict(max_output_tokens=0), dict(token_ids=[True]),
                        dict(token_ids=[0]*8192, new_tokens=8192), dict(reference_output_ids=[-1]*4)):
            with self.subTest(changed=list(changed)):
                with self.assertRaises(ValidationError):
                    dataset(row(), dict(row(turn=1), **changed))
        with self.assertRaises(ValidationError):
            dataset(row(), row())


class Timing(unittest.TestCase):
    def test_required_formula_fixture(self):
        r = recompute(dataset(row()), fixed_events(), 'test')['calls'][0]
        self.assertEqual((r['TTFT_ms'], r['TTST_ms'], r['TPOT_ms_per_token']), (100, 130, 30))
        self.assertEqual((r['driver_queue_ms'], r['service_ttft_ms']), (10, 90))

    def test_single_output(self):
        data = dataset(row(budget=1))
        result = recompute(data, fixed_events(1), 'test')
        r = result['calls'][0]
        self.assertEqual((r['TTFT_ms'], r['TTST_ms'], r['TPOT_ms_per_token']), (100, None, None))
        self.assertEqual(r['null_reason'], 'single_output_token')
        self.assertEqual(result['summary']['JCT_s'], .2)
        self.assertEqual(result['summary']['output_tokens_per_s'], 5)

    def test_bad_event_streams_fail_closed(self):
        good = fixed_events()
        copies = [good[:-1], good[:4]+good[5:], good[:4]+[good[3]]+good[4:], good+[good[-1]],
                  good[:2]+[good[1]]+good[2:], good+[dict(good[1], request_id='unknown')],
                  good[:4]+[dict(good[4], t_ns=99_000_000)]+good[5:],
                  good[:3]+[dict(good[3], stage='D')]+good[4:],
                  good[:-1]+[dict(good[-1], recompute_tokens=16)]]
        for i, stream in enumerate(copies):
            with self.subTest(case=i), self.assertRaises(ValidationError):
                recompute(dataset(row()), stream, 'test')
        flat_clock = [dict(e, t_ns=0) for e in good]
        with self.assertRaisesRegex(ValidationError, 'nonpositive JCT'):
            recompute(dataset(row()), flat_clock, 'test')
        data = dataset(row(), row(turn=1))
        premature = dict(good[1], request_id='a-1', t_ns=200_000_000)
        with self.assertRaisesRegex(ValidationError, 'ready event'):
            recompute(data, good[:-1]+[premature, good[-1]], 'test')


class FakeBackend:
    def __init__(self, wrong=None):
        self.calls, self.wrong = [], wrong

    async def stream(self, req):
        self.calls.append(req)
        for seq in range(1, req.max_output_tokens + 1):
            await asyncio.sleep(0)
            yield Token(req.request_id, seq, 50, 'P' if seq == 1 else 'D')
        if self.wrong != 'missing_end':
            yield End(req.request_id, req.max_output_tokens, 0, len(req.input_ids))
        if self.wrong == 'extra':
            yield Token(req.request_id, req.max_output_tokens + 1, 50, 'D')


class Release(unittest.IsolatedAsyncioTestCase):
    async def test_overlapping_sessions_and_next_turn(self):
        data = dataset(row(), row(turn=1, budget=1), row('b'))
        raw, backend = [], FakeBackend()
        clock = itertools.count(start=0, step=1_000_000).__next__
        await replay(data, backend, raw.append, run_id='test', d_replicas=1, active_sessions=2, clock=clock)
        result = recompute(data, raw, 'test', d_replicas=1, active_sessions=2)
        a0, a1, b0 = [next(r for r in result['calls'] if r['request_id'] == rid) for rid in ('a-0', 'a-1', 'b-0')]
        self.assertEqual(a0['t_done_ns'], a1['t_ready_ns'])
        self.assertLess(b0['t_submit_ns'], a0['t_done_ns'])
        self.assertLess(a0['t_submit_ns'], b0['t_done_ns'])
        self.assertEqual(a0['t_ready_ns'], b0['t_ready_ns'])
        self.assertEqual(result['summary']['output_tokens'], 9)
        self.assertEqual(result['summary']['JCT_s'], max(r['t_done_ns'] for r in result['calls'])/1e9)
        self.assertTrue(all(not hasattr(c, 'reference_output_ids') for c in backend.calls))

    async def test_limits_and_refill(self):
        data = dataset(row(), row('b'))
        raw = []
        clock = itertools.count(start=0, step=1_000_000).__next__
        await replay(data, FakeBackend(), raw.append, run_id='test', d_replicas=1, active_sessions=1, clock=clock)
        recompute(data, raw, 'test', d_replicas=1, active_sessions=1)
        submits = [e['request_id'] for e in raw if e['event'] == 'submit']
        self.assertEqual(submits, [f'{sid}-0' for sid in data.ordered_sessions()])
        self.assertEqual([e['t_ns'] for e in raw if e['event'] == 'ready'], [raw[0]['t_ns']]*2)
        self.assertGreaterEqual([e['t_ns'] for e in raw if e['event'] == 'submit'][1],
                                next(e['t_ns'] for e in raw if e['event'] == 'done'))

    async def test_missing_end_or_extra_token_is_not_success(self):
        for wrong in ('missing_end', 'extra'):
            raw = []
            with self.subTest(wrong=wrong), self.assertRaises(ValidationError):
                await replay(dataset(row()), FakeBackend(wrong), raw.append, run_id='test')
            self.assertFalse(any(e['event'] == 'done' for e in raw))
