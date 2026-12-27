"""Eight-card Ascend runtime retaining DistServe FCFS, block tables and P→D lifecycle.

Requires a real authenticated NeuBox allocation. The device kernels, transfer
and numerical equivalence must pass A4/A5 before any primary run is valid.
"""
from __future__ import annotations

import asyncio
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from .artifacts import load_json
from .dataset import ValidationError,sha256_file
from .npu_ops_probe import bind
from .npu_qwen import NPUQwen
from .replay import End,Token


@dataclass
class Active:
    call: object
    req: object
    messages: asyncio.Queue


class Worker:
    def __init__(self,index):
        self.index=index
        self.thread=ThreadPoolExecutor(max_workers=1, thread_name_prefix=f'ascend-{index}')
        self.model=None

    async def invoke(self,fun,*args):
        return await asyncio.get_running_loop().run_in_executor(self.thread,fun,*args)

    async def load(self,root,pages):
        self.model=await self.invoke(NPUQwen,root,self.index,pages)

    async def step(self,x,offsets,pages,p,timing):
        if timing:
            return await self.invoke(lambda:self.model.step(x,offsets,pages,prefill=p,timing=True))
        return await self.invoke(lambda:self.model.step(x,offsets,pages,prefill=p)), {}

    async def close(self):
        await asyncio.to_thread(self.thread.shutdown,wait=True,cancel_futures=True)


class Runtime:
    def __init__(self,device_map,model_root,output, *, prefill_pages=1536,decode_pages=4096,trace_device_time=False):
        # Backend-specific selection must occur before importing DistServe's
        # otherwise CUDA-bound package initializer.
        from distserve.block_manager import BlockManager
        from distserve.context_stage_scheduler import ContextStageFCFSScheduler
        from distserve.decoding_stage_scheduler import DecodingStageFCFSScheduler
        from distserve.request import Request,BatchedRequests,MigratingRequest,SamplingParams
        from distserve.utils import Stage
        self.Request,self.MigratingRequest,self.SamplingParams=Request,MigratingRequest,SamplingParams
        self.device_map=tuple(device_map)
        self.model_root,self.output=model_root,output
        self.backend=self
        self.ready=[]
        self.active={}
        self.workers=[Worker(i) for i in range(len(device_map))]
        self.p=[]
        self.d=[]
        self.loops=[]
        self.error=asyncio.get_running_loop().create_future()  # stores exception as an ordinary result
        self.work_counts={i:0 for i in self.device_map}
        self.transfers=0
        self.transfer_bytes=0
        self.step_id=0
        self.trace=None
        self.trace_device_time=trace_device_time
        self.closed=False
        par=SimpleNamespace(pipeline_parallel_size=1,tensor_parallel_size=1)
        cache=SimpleNamespace(block_size=16,max_num_blocks_per_req=512)
        for i,w in enumerate(self.workers):
            prefill=i<4
            bm=BlockManager(Stage.CONTEXT if prefill else Stage.DECODING,
                            prefill_pages if prefill else decode_pages,0,None,par,cache,self.clear_native)
            cfg=SimpleNamespace(policy='fcfs',max_batch_size=4 if prefill else 8,
                                max_tokens_per_batch=16384 if prefill else 8,continuous_long_agent=not prefill)
            if prefill:
                sch=ContextStageFCFSScheduler(cfg,par,bm)
                sch.waiting_queue=self.ready  # all P replicas share the same ready FCFS queue
                self.p.append((w,bm,sch))
            else:
                async def migrate(m, d_index=i-4):
                    await self.migrate(m,d_index)
                sch=DecodingStageFCFSScheduler(cfg,par,bm,migrate)
                sch.discard_source=self.clear_source
                self.d.append((w,bm,sch))

    def clear_native(self,op,*args):
        # NPUQwen keeps no per-request state apart from the pages managed by BM.
        if not op.startswith('clear_request_resource'):
            raise RuntimeError('long-agent runtime has no swap or background CUDA RPC')
        return []

    async def start(self):
        if len(self.device_map)!=8 or len(set(self.device_map))!=8:
            raise ValidationError('invalid 4P+4D allocation')
        # Multiple load streams overlap I/O; explicitly capped to avoid all
        # workers decoding the same set of large shards simultaneously.
        semaphore=asyncio.Semaphore(2)
        async def load(w,bm):
            async with semaphore:
                await w.load(self.model_root,bm.max_num_gpu_blocks)
        loaders=[asyncio.create_task(load(w,bm)) for w,bm,_ in self.p+self.d]
        try:
            await asyncio.gather(*loaders)
        finally:
            for t in loaders:
                if not t.done(): t.cancel()
            await asyncio.gather(*loaders,return_exceptions=True)
        for i in range(4):
            self.loops.extend([asyncio.create_task(self.loop(i,True)),asyncio.create_task(self.loop(i,False))])
        for task in self.loops:
            task.add_done_callback(self.monitor)

    def monitor(self,task):
        if not task.cancelled():
            error=task.exception() or RuntimeError('worker loop exited unexpectedly')
            if not self.error.done(): self.error.set_result(error)

    def record(self,data):
        if self.trace is not None:
            self.trace.emit(data)

    def clear_source(self,m):
        _,bm,sch=self.p[m.source_replica]
        bm.free_blocks(m.req.request_id)
        sch.on_request_migrated(m)

    async def migrate(self,m,d):
        rid=m.req.request_id
        source,src_bm,_=self.p[m.source_replica]
        dest,dst_bm,_=self.d[d]
        if tuple(src_bm.get_block_table(rid)) != tuple(m.block_indexes):
            raise RuntimeError('P partition changed before migration')
        # Allocate using prompt-only occupancy on D; the first generated token
        # has not yet been used as input and may need its own page on step 1.
        generated,generated_ids=m.req.generated_tokens,m.req.generated_token_ids
        m.req.generated_tokens=[]
        m.req.generated_token_ids=[]
        try: dst_bm.allocate_blocks(m.req)
        finally: m.req.generated_tokens,m.req.generated_token_ids=generated,generated_ids
        dest_pages=list(dst_bm.get_block_table(rid))
        if len(dest_pages)!=len(m.block_indexes):
            raise RuntimeError('P/D page counts differ at transfer boundary')
        start=time.perf_counter_ns()
        payload=await source.invoke(source.model.export_pages,list(m.block_indexes))
        amount=await dest.invoke(dest.model.import_pages,dest_pages,payload)
        self.clear_source(m)
        self.transfers+=1
        self.transfer_bytes+=amount
        self.record(dict(event='migration',engine_request_id=rid,from_p=m.source_replica,to_d=d,
                         src_pages=m.block_indexes,dst_pages=dest_pages,bytes=amount,
                         t_begin_ns=start,t_done_ns=time.perf_counter_ns()))

    def finish(self,req,queue):
        if not req.cancelled:
            queue.put_nowait(End(self.active[req.request_id].call.request_id,req.get_output_len(),0,req.get_input_len()))

    async def loop(self,replica,p):
        w,bm,sch=(self.p if p else self.d)[replica]
        while not self.closed and not self.error.done():
            if not p:
                await sch.post_process()
            batch=sch.get_next_batch_and_pop() if p else sch.get_next_batch()
            if not len(batch):
                await asyncio.sleep(.001)
                continue
            bm.allocate_blocks_batched(batch)
            ids=batch.get_request_ids()
            tokens=batch.get_input_tokens_batched()
            offsets=batch.get_first_token_indexes()
            tables=bm.get_partial_block_table(ids)
            start=time.perf_counter_ns()
            self.step_id+=1
            ident=self.step_id
            batch.start_one_iteration(time.monotonic())
            output,timing=await w.step(tokens,offsets,tables,p,self.trace_device_time and self.trace is not None)
            batch.finish_one_iteration(['']*len(output),output,time.monotonic())
            self.work_counts[self.device_map[w.index]]+=1
            self.record(dict(event='forward',forward_id=ident,stage='P' if p else 'D',replica=replica,
                             logical_device=w.index,engine_request_ids=ids,input_lengths=list(map(len,tokens)),
                             positions=offsets,output_token_ids=output,t_begin_ns=start,t_done_ns=time.perf_counter_ns(),
                             **timing))
            if p:
                sch.on_finish_requests(batch)
            for req,token in zip(batch.requests,output):
                slot=self.active.get(req.request_id)
                if not req.cancelled:
                    if slot is None:
                        raise RuntimeError('active request lost its stream')
                    slot.messages.put_nowait(Token(slot.call.request_id,req.get_output_len(),token,'P' if p else 'D'))
                if p and not req.is_finished:
                    transfer=self.MigratingRequest(req,list(bm.get_block_table(req.request_id)),sch.parallel_config)
                    transfer.source_replica=replica
                    await self.d[slot.call.d_replica][2].add_request(transfer)
            fins=[r for r in batch.requests if r.is_finished] if p else sch.pop_finished_requests()
            for req in fins:
                bm.free_blocks(req.request_id)
                slot=self.active.get(req.request_id)
                if slot is not None:
                    self.finish(req,slot.messages)

    async def stream(self,call):
        rid=call.engine_request_id
        if rid in self.active or self.error.done() or not 0<=call.d_replica<4:
            raise ValidationError('invalid request identity, route, or runtime state')
        # All P use the same configuration; check unschedulable input before
        # the shared ready queue is mutated. D owns history only per request.
        params=self.SamplingParams(max_tokens=call.max_output_tokens,temperature=0,ignore_eos=True)
        req=self.Request(time.monotonic(),rid,'',list(call.input_ids),params,token_ids_only=True)
        slot=Active(call,req,asyncio.Queue())
        self.active[rid]=slot
        done=False
        receiver=None
        try:
            self.p[0][2].add_request(req)
            while True:
                receiver=asyncio.create_task(slot.messages.get())
                ready,_=await asyncio.wait([receiver,self.error],return_when=asyncio.FIRST_COMPLETED)
                if self.error in ready:
                    raise self.error.result()
                e=receiver.result()
                receiver=None
                yield e
                if isinstance(e,End):
                    done=True
                    return
        finally:
            if receiver is not None and not receiver.done():
                receiver.cancel()
                await asyncio.gather(receiver,return_exceptions=True)
            if not done:
                req.cancelled=True
            self.active.pop(rid,None)

    def _clean(self):
        return not (self.ready or self.active or self.error.done() or
                    any(bm.block_table for _,bm,_ in self.p+self.d) or
                    any(s.unaccepted_queue or s.num_on_fly_request_block for _,_,s in self.p) or
                    any(s.unaccepted_queue or s.waiting_queue or s.pending_transfers or s.reservations or
                        s.get_processing_num_requests() for _,_,s in self.d))

    async def reset_and_assert_empty(self):
        from .artifacts import EventWriter
        if not self._clean(): return False
        self.work_counts={device:0 for device in self.device_map}
        self.transfers=self.transfer_bytes=self.step_id=0
        self.trace=EventWriter(self.output/'mechanism.jsonl')
        return True

    async def assert_drained(self): return self._clean()

    async def evidence(self):
        memory = await asyncio.gather(*(w.invoke(w.model.device_memory) for w in self.workers))
        return dict(device_memory={i: m for i, m in zip(self.device_map, memory)},
                    work_devices=[i for i,v in self.work_counts.items() if v],
                    actual_forward_calls=self.work_counts,p_to_d_transfers=self.transfers,
                    p_to_d_bytes=self.transfer_bytes, trace='mechanism.jsonl',
                    timebase='host monotonic dispatch/return; optional NPU stream duration is per-device')

    async def close(self):
        self.closed=True
        for t in self.loops: t.cancel()
        await asyncio.gather(*self.loops,return_exceptions=True)
        await asyncio.gather(*(s.close_transfers() for _,_,s in self.d),return_exceptions=True)
        try:
            await asyncio.gather(*(w.close() for w in self.workers))
        finally:
            if self.trace is not None: await asyncio.to_thread(self.trace.close)


@asynccontextmanager
async def factory(config,output):
    if config.get('backend_kind')!='ascend' or config.get('test_only') is not False:
        raise ValidationError('Ascend runtime is not a test fixture or legacy path')
    model=Path(config['model_root'])
    manifest=Path(config['weight_audit'])
    if sha256_file(manifest)!=config.get('weight_audit_sha256'):
        raise ValidationError('weight audit file drift')
    audit=load_json(manifest)
    if audit.get('status')!='LOCAL_WEIGHTS_HASHED' or audit.get('fingerprint')!=config.get('model_sha256'):
        raise ValidationError('expected audited BF16 model fingerprint')
    for name,record in audit['assets'].items():
        # Full shard digests are computed before submitting. Do not re-read
        # all 29.5 GB inside a card allocation merely to warm up storage.
        if (model/name).stat().st_size!=record['bytes'] or (not name.endswith('.safetensors') and
              sha256_file(model/name)!=record['sha256']):
            raise ValidationError('runtime model path differs from the audited manifest')
    task,physical=bind(config['_runtime_run_id'],8,allocation_run_id=config.get('allocation_run_id'))
    os.environ['DISTSERVE_LOAD_BACKEND']='ascend-long-agent'
    import torch
    import torch_npu
    if torch.npu.device_count()!=8:
        raise ValidationError('TorchNPU did not honor the NeuBox eight-device mapping')
    runtime=Runtime(physical,model,output,trace_device_time=config['_runtime_phase'] in {'G2-sample','G2-32'})
    runtime.task_id=task
    try:
        await runtime.start()
        yield runtime
    finally:
        await runtime.close()
