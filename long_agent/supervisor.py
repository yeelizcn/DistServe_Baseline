"""Task-local foreground runner for one explicitly authorized DistServe replay."""
from __future__ import annotations

import argparse
import asyncio
import importlib
import os
import re
import signal
import time
from contextlib import suppress
from pathlib import Path

from .artifacts import EventWriter, atomic_json, frozen_files, load_json, raw_digest, summarize, write_tables
from .dataset import PROTOCOL, Dataset, ValidationError, load_dataset, sha256_file
from .replay import replay

REQUIRED = {'events.jsonl', 'run.json', 'summary.json', 'calls.csv', 'sessions.csv', 'tasks.csv',
            'validation.json', 'preflight.json', 'exit.json'}
SAFE_ID = re.compile(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,120}\Z')


def check_input(cfg, phase, run_id):
    if not SAFE_ID.fullmatch(run_id) or phase not in {'G2-sample', 'G2-32', 'G3', 'G4', 'CPU_TEST'}:
        raise ValidationError('unsupported phase or invalid attempt ID')
    if cfg.get('protocol_id') != PROTOCOL or cfg.get('system') != 'DistServe':
        raise ValidationError('unexpected protocol or system')
    if cfg.get('seed') != 20261228:
        raise ValidationError('seed must be explicit and frozen')
    if cfg.get('test_only') is not (phase == 'CPU_TEST'):
        raise ValidationError('CPU test mode and target mode cannot be mixed')
    if phase != 'CPU_TEST':
        if cfg.get('config_id') != 'C1' or cfg.get('backend_kind') != 'ascend':
            raise ValidationError('only C1 on Ascend is in scope')
        if cfg.get('run_authorized') is not True:
            raise ValidationError('site runtime authorization has not been registered')
        if phase == 'G4':
            gate_hash = cfg.get('unattended_gate_sha256')
            gate = Path(cfg['unattended_gate'])
            frozen = cfg.get('frozen_fingerprint')
            if not gate_hash or not frozen or sha256_file(gate) != gate_hash:
                raise ValidationError('G4 blocked: missing or mismatched unattended gate proof')
            proof = load_json(gate)
            if proof.get('status') != 'PASS' or proof.get('frozen_fingerprint') != frozen:
                raise ValidationError('G4 blocked: unattended gate did not pass for this configuration')
    timeout = cfg.get('deadline_s')
    if type(timeout) is not int or timeout <= 0:
        raise ValidationError('explicit positive task deadline required')


def test_or_real_factory(cfg):
    module, sep, name = cfg['factory'].partition(':')
    if not sep or not module or not name.isidentifier():
        raise ValidationError('expected a frozen factory module:identifier')
    factory = getattr(importlib.import_module(module), name)
    if cfg['test_only'] and cfg.get('backend_kind') != 'cpu_fixture':
        raise ValidationError('CPU test requires an explicitly marked fixture')
    return factory


def subset(data: Dataset, n: int) -> Dataset:
    return Dataset({sid: data.sessions[sid] for sid in data.ordered_sessions()[:n]}, data.source_sha256)


async def body(cfg, phase, run_id, output, cfg_sha):
    dataset_root = Path(cfg['dataset_root'])
    base = load_dataset(dataset_root, sample=phase in {'G2-sample', 'CPU_TEST'})
    data = subset(base, 32 if phase == 'G2-32' else 64) if phase in {'G2-32', 'G3'} else base
    replica_count, session_limit = 4, 8
    common = dict(protocol_id=PROTOCOL, system='DistServe', run_id=run_id, phase=phase,
                  config_id=cfg['config_id'], seed=cfg['seed'], test_only=cfg['test_only'],
                  data_sha256=data.source_sha256, requests_sha256=raw_digest(data), config_sha256=cfg_sha,
                  code_sha256=cfg.get('code_sha256'), model_sha256=cfg.get('model_sha256'),
                  d_replicas=replica_count, active_sessions_per_d=session_limit)
    counts = dict(done=0, tokens=0)
    stage = 'starting'
    last_event_mono_ns = None
    loop = asyncio.get_running_loop()
    stop_outer = asyncio.current_task()

    def heartbeat():
        atomic_json(output / 'heartbeat.json', dict(run_id=run_id, stage=stage, monotonic_ns=time.monotonic_ns(),
                                                    last_business_progress_ns=last_event_mono_ns, **counts))

    async def pulse():
        while True:
            await asyncio.to_thread(heartbeat)
            await asyncio.sleep(30)

    for s in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(s, stop_outer.cancel)
        except (NotImplementedError, ValueError):
            pass
    output.mkdir(parents=True, exist_ok=False)  # one writer per attempt, never clobber evidence
    atomic_json(output / 'preflight.json', dict(**common, status='STARTED', counts=data.counts()))
    heartbeat_task = asyncio.create_task(pulse())
    status = 'INVALID'
    try:
        start = time.monotonic_ns()
        async with test_or_real_factory(cfg)(dict(cfg, _runtime_run_id=run_id, _runtime_phase=phase), output) as runtime:
            stage = 'verifying-runtime'
            devices = tuple(runtime.device_map)
            if not cfg['test_only'] and (len(devices) != 8 or len(set(devices)) != 8 or None in devices):
                raise ValidationError('runtime must demonstrate eight distinct allocated devices')
            if phase == 'G4':
                warmup = subset(base, 32)
                stage = 'warmup'
                await replay(warmup, runtime.backend, lambda e: None, run_id=f'{run_id}-warmup')
            empty = await runtime.reset_and_assert_empty()
            if empty is not True:
                raise ValidationError('runtime did not prove empty business KV and queues')
            setup_time_s = (time.monotonic_ns() - start)/1e9
            stage = 'measuring'
            sink = EventWriter(output / 'events.jsonl')

            def emit(e):
                nonlocal last_event_mono_ns
                if heartbeat_task.done():
                    heartbeat_task.result()  # surface background writer errors
                sink.emit(e)
                if e['event'] in {'token', 'done'}:
                    key = 'tokens' if e['event'] == 'token' else 'done'
                    counts[key] += 1
                    last_event_mono_ns = time.monotonic_ns()

            try:
                await replay(data, runtime.backend, emit, run_id=run_id, d_replicas=replica_count,
                             active_sessions=session_limit)
            finally:
                stage = 'draining'
                await asyncio.to_thread(sink.close)
            proof = await runtime.evidence()
            if not cfg['test_only'] and (proof.get('work_devices') is None or set(proof['work_devices']) != set(devices)) and phase != 'G2-sample':
                raise ValidationError('actual work could not be proven on all assigned cards')
            if await runtime.assert_drained() is not True:
                raise ValidationError('runtime still owns pages or has in-flight requests')
        stage = 'verifying'
        result = await asyncio.to_thread(summarize, data, output / 'events.jsonl', run_id,
                                         replicas=replica_count, limit=session_limit)
        checked = result['summary']
        await asyncio.to_thread(write_tables, output, result)
        atomic_json(output / 'run.json', dict(**common, **{k: checked[k] for k in ('T0_ns', 'end_ns', 'JCT_s')},
                                             setup_and_warmup_s=setup_time_s, device_map=devices,
                                             worker_task_id=getattr(runtime, 'task_id', os.environ.get('NEUBOX_TASK_ID')), mechanism=proof))
        atomic_json(output / 'validation.json', dict(run_id=run_id, status='LOCAL_PASS', test_only=cfg['test_only']))
        if heartbeat_task.done():
            heartbeat_task.result()
        status = 'COMPLETE'
    finally:
        heartbeat_task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await heartbeat_task
        atomic_json(output / 'exit.json', dict(run_id=run_id, status=status, returncode=0 if status == 'COMPLETE' else 1))
    names = REQUIRED | (set() if cfg['test_only'] else {'mechanism.jsonl'})
    frozen_files(output, sorted(names))


async def with_deadline(cfg, phase, run_id, output, cfg_sha):
    await asyncio.wait_for(body(cfg, phase, run_id, output, cfg_sha), timeout=cfg['deadline_s'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase')
    p.add_argument('run_id')
    p.add_argument('config', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    cfg = load_json(a.config)
    check_input(cfg, a.phase, a.run_id)
    asyncio.run(with_deadline(cfg, a.phase, a.run_id, a.output, sha256_file(a.config)))


if __name__ == '__main__':
    main()
