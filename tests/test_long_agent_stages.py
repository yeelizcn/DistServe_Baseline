"""Exercise the actual CPU scheduler and P/D `_step` boundaries with fake worker futures."""
import asyncio
import importlib
import logging
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def stub(name, **values):
    mod = types.ModuleType(name)
    mod.__dict__.update(values)
    return mod


class StageBoundaries(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        config = stub('distserve.config', **{k: type(k, (), {}) for k in ('ModelConfig','ParallelConfig','CacheConfig', 'DisaggParallelConfig', 'ContextStageSchedConfig','DecodingStageSchedConfig')})
        mocks = [stub('distserve', __path__=[str(ROOT / 'distserve')]), config, stub('torch'), stub('ray'),
                 stub('ray.util'), stub('ray.util.scheduling_strategies', PlacementGroupSchedulingStrategy=object),
                 stub('ray.util.placement_group', PlacementGroup=object),
                 stub('distserve.logger', init_logger=logging.getLogger),
                 stub('distserve.utils', Counter=object, cudaMemoryIpcHandle=object, Stage=types.SimpleNamespace(CONTEXT='P', DECODING='D')),
                 stub('distserve.tokenizer', get_tokenizer=None), stub('distserve.worker', ParaWorker=object)]
        mock = patch.dict(sys.modules, {m.__name__: m for m in mocks})
        mock.start()
        self.addCleanup(mock.stop)
        self.stages = importlib.import_module('distserve.single_stage_engine')
        self.stages.SLEEP_WHEN_CONTEXT_NO_REQUEST = self.stages.SLEEP_WHEN_DECODING_NO_REQUEST = 0
        self.requests = importlib.import_module('distserve.request')
        self.blocks = importlib.import_module('distserve.block_manager')
        self.p_sched = importlib.import_module('distserve.context_stage_scheduler')
        self.d_sched = importlib.import_module('distserve.decoding_stage_scheduler')
        self.par = types.SimpleNamespace(pipeline_parallel_size=1, tensor_parallel_size=1)
        self.cache = types.SimpleNamespace(block_size=16, max_num_blocks_per_req=512)
        self.worker_calls, self.outputs, self.move_calls = [], [], []
        self.bridge = asyncio.Queue()
        self.delayed_move = asyncio.Event()
        self.delayed_source_pages = None

    def setup_stage(self, stage, max_gpu=16, p_batch=2, p_tokens=40, d_batch=2):
        base = self.stages.ContextStageLLMEngine if stage == 'P' else self.stages.DecodingStageLLMEngine
        e = object.__new__(base)
        e.parallel_config = self.par
        e.cache_config = self.cache
        e.batches_in_pipeline, e.batches_ret_futures = [], []
        e.bridge_queue = self.bridge
        e.engine_on_new_lifetime_event_callback = lambda *a: None
        e.engine_on_new_step_output_callback = lambda _, val: self.outputs.append(val) if not val.request.cancelled else None

        def remote(op, *args):
            async def call():
                if op == 'step':
                    ids, tokens, offsets, blocks = args
                    self.worker_calls.append((stage, tuple(ids), tuple(map(len, tokens)), tuple(offsets)))
                    return [101] * len(ids)
                if op == 'migrate_blocks':
                    from_p, _, to_d = args
                    self.move_calls.append((tuple(from_p), tuple(to_d)))
                    if list(from_p) == self.delayed_source_pages:
                        await self.delayed_move.wait()
                return None
            return [asyncio.create_task(call())]
        e._remote_call_all_workers_async = remote
        e.block_manager = self.blocks.BlockManager(stage, max_gpu, 0, None, self.par, self.cache, remote)
        if stage == 'P':
            config = types.SimpleNamespace(policy='fcfs', max_batch_size=p_batch, max_tokens_per_batch=p_tokens)
            e.scheduler = self.p_sched.ContextStageFCFSScheduler(config, self.par, e.block_manager)
        else:
            config = types.SimpleNamespace(policy='fcfs', max_batch_size=d_batch, max_tokens_per_batch=d_batch,
                                           continuous_long_agent=True)
            e.scheduler = self.d_sched.DecodingStageFCFSScheduler(config, self.par, e.block_manager, e._migrate_blocks)
        return e

    def request(self, rid, length, n):
        sampling = self.requests.SamplingParams(max_tokens=n, temperature=0, ignore_eos=True)
        return self.requests.Request(0, rid, '', [42]*length, sampling, token_ids_only=True)

    async def test_native_engine_token_only_stream_and_cancel(self):
        from long_agent.native import DistServeStreams
        from long_agent.replay import End, Submission, Token
        module = importlib.import_module('distserve.engine')
        e = object.__new__(module.LLMEngine)
        e.engine_initialized = True
        e.decoding_sched_config = types.SimpleNamespace(continuous_long_agent=True)
        e.request_outputs, e.request_lifetime_events = {}, {}
        e.request_counter = iter(range(100))
        e.tokenizer = None  # a call to tokenizer.encode/decode would fail this fixture
        captured = []
        def add_request(req):
            captured.append(req)
            req.add_generated_token('', 71)
            e._on_new_step_output_callback(req.request_id, self.stages.StepOutput(req, '', 71, 'P'))
        e.context_engine = types.SimpleNamespace(add_request=add_request)
        from array import array
        backend = DistServeStreams([e], self.requests.SamplingParams)
        ids = memoryview(array('I', [51, 52])).toreadonly()
        req = Submission('fixture-rid', 10, 'session', 0, ids, 1)
        self.assertEqual([event async for event in backend.stream(req)],
                         [Token('fixture-rid', 1, 71, 'P'), End('fixture-rid',1,0,2)])
        self.assertEqual(captured[0].prompt_token_ids, [51,52])
        self.assertFalse(captured[0].cancelled)
        stream = backend.stream(Submission('cancel-rid', 11, 'session', 0, ids, 2))
        self.assertEqual((await anext(stream)).seq, 1)
        await stream.aclose()
        self.assertTrue(captured[1].cancelled)
        self.assertEqual((e.request_outputs,e.request_lifetime_events), ({},{}))

    async def test_cpu_fixture_of_ascend_scheduler_runtime(self):
        import tempfile
        from long_agent.dataset import validate_rows
        from long_agent.metrics import recompute
        from long_agent.npu_runtime import Runtime
        from long_agent.replay import replay
        import itertools,json
        from test_long_agent import row
        class FakeNPU:
            def __init__(self, root, idx, pages): self.idx=idx
            def step(self, inputs, offsets, pages, *, prefill):
                return [50]*len(inputs)
            def device_memory(self): return dict(fixture=True, logical_device=self.idx)
            def export_pages(self,pages): return list(pages)
            def import_pages(self,pages,payload):
                if len(pages)!=len(payload): raise RuntimeError('bad fixture migration')
                return 196608*16*len(pages)
        data=validate_rows((json.dumps(raw)+'\n').encode() for raw in [row('a',0),row('a',1,1),row('b',0)])
        with tempfile.TemporaryDirectory() as t, patch('long_agent.npu_runtime.NPUQwen',FakeNPU):
            rt=Runtime(list(range(8)),Path(t),Path(t),prefill_pages=8,decode_pages=12)
            try:
                await rt.start()
                self.assertTrue(await rt.reset_and_assert_empty())
                events=[]
                await asyncio.wait_for(replay(data,rt.backend,events.append,run_id='fixture',
                                    clock=itertools.count(start=0,step=1_000_000).__next__),5)
                result=recompute(data,events,'fixture')
                self.assertEqual(result['summary']['output_tokens'],9)
                self.assertTrue(await rt.assert_drained())
                proof=await rt.evidence()
                self.assertEqual(proof['p_to_d_transfers'],2)
                self.assertEqual(set(proof['device_memory']),set(range(8)))
            finally:
                await rt.close()

    async def test_context_dynamic_actual_call_boundary(self):
        p = self.setup_stage('P', p_batch=4, p_tokens=16384, max_gpu=1080)
        await p._step()
        self.assertEqual(self.worker_calls, [])
        for i, length in enumerate((8179, 8000, 500)):
            p.add_request(self.request(i, length, 1))
        removed = self.request(3, 100, 1)
        p.add_request(removed)
        removed.cancelled = True
        with self.assertRaisesRegex(ValueError, 'fit even alone'):
            p.add_request(self.request(4, 16385, 1))
        await p._step()
        await p._step()
        self.assertEqual(self.worker_calls, [('P', (0, 1), (8179, 8000), (0, 0)), ('P', (2,), (500,), (0,))])
        self.assertEqual([(o.request_id,o.producer_stage,o.token_seq) for o in self.outputs],
                         [(0,'P',1),(1,'P',1),(2,'P',1)])
        self.assertTrue(self.bridge.empty())  # budget=1 omits D migration
        self.assertEqual(p.block_manager.block_table, {})

    async def test_native_migration_fence_and_continuous_D(self):
        p, d = self.setup_stage('P'), self.setup_stage('D')
        d.clear_migrated_blocks_callback = d.scheduler.discard_source = p.clear_migrated_blocks_callback
        long, short, later = [self.request(i, 16, n) for i, n in [(0, 7), (1, 2), (2, 3)]]
        p.add_request(long)
        p.add_request(short)
        await p._step()
        for _ in range(2):
            await d.scheduler.add_request(self.bridge.get_nowait())
        await d.scheduler.post_process()
        await asyncio.gather(*(task for _, task in d.scheduler.pending_transfers.values()))
        await d.scheduler.post_process()
        await d._step()  # long and short, whose second token is final
        self.assertNotIn(1, d.block_manager.block_table)
        p.add_request(later)
        await p._step()
        migration = self.bridge.get_nowait()
        self.delayed_source_pages = list(migration.block_indexes)
        await d.scheduler.add_request(migration)
        await d.scheduler.post_process()
        await asyncio.sleep(0)
        await d._step()  # pending migration does not stall or join the active sequence
        self.assertIn(2, p.block_manager.block_table)
        self.delayed_move.set()
        await asyncio.gather(*(task for _, task in d.scheduler.pending_transfers.values()))
        await d.scheduler.post_process()
        await d._step()  # join while same long remains
        while d.scheduler.reservations:
            await d._step()
        d_calls = [ids for stage, ids, _, _ in self.worker_calls if stage == 'D']
        self.assertEqual(d_calls[:3], [(0,1), (0,), (0,2)])
        for i,n in [(0,7),(1,2),(2,3)]:
            out = [(v.producer_stage,v.token_seq) for v in self.outputs if v.request_id==i]
            self.assertEqual(out, [('P', 1)] + [('D', j) for j in range(2, n+1)])
        self.assertEqual(p.block_manager.block_table, {})
        self.assertEqual(d.block_manager.block_table, {})
        self.assertEqual(len(self.move_calls), 3)

    async def test_cancel_while_waiting_for_migration(self):
        p, d = self.setup_stage('P'), self.setup_stage('D')
        d.clear_migrated_blocks_callback = d.scheduler.discard_source = p.clear_migrated_blocks_callback
        r = self.request(3, 16, 3)
        p.add_request(r)
        await p._step()
        migration = self.bridge.get_nowait()
        self.delayed_source_pages = list(migration.block_indexes)
        await d.scheduler.add_request(migration)
        await d.scheduler.post_process()
        await asyncio.sleep(0)
        r.cancelled = True
        self.assertIn(3, p.block_manager.block_table)
        self.delayed_move.set()
        for _ in range(3):
            await asyncio.sleep(0)
            await d.scheduler.post_process()
        await d._step()
        self.assertEqual([c[0] for c in self.worker_calls], ['P'])
        self.assertEqual(d.scheduler.reservations, {})
        self.assertEqual(p.block_manager.block_table, {})
        self.assertEqual(d.block_manager.block_table, {})
