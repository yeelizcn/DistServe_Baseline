"""Task-external recheck for one completed Batch A bundle and its subruns."""
from __future__ import annotations

import signal
from pathlib import Path

from .artifacts import load_json
from .bundle import PHASES, read_unattended_precheck, require, require_unattended, validate
from .dataset import sha256_file
from .verify_numerics import verify_g1, verify_kernels
from .verify_run import verify_run


def verify_bundle(root, config_path, worker, inventory, *, expected_run_id):
    """Caller independently requires confirmed Worker resource release first."""
    cfg = load_json(config_path)
    validate(cfg,expected_run_id)
    verdict = load_json(root/'bundle-result.json')
    allocation = load_json(root/'allocation.json')
    task = verdict.get('worker_task_id')
    result = worker.get('result') or {}
    require(task == worker.get('task_id') and task == allocation.get('worker_task_id') and
            worker.get('status') == 'completed' and result.get('returncode') == 0 and
            result.get('timed_out') is False and not result.get('error') and
            expected_run_id in (worker.get('command_argv') or ()) and
            verdict.get('run_id') == allocation.get('run_id') == expected_run_id and
            verdict.get('bundle_config_sha256') == sha256_file(config_path) and
            verdict.get('frozen_fingerprint') == cfg['frozen_fingerprint'], 'bundle Worker or config identity mismatch')
    devices = set(worker.get('devices',[]))
    matched = [r['npu_id'] for r in inventory['devices'] if r['device'] in devices and
               r.get('mapping_certain') is True and not r.get('identity_ambiguous')]
    physical = sorted(matched)
    require(len(devices) == len(physical) == len(set(physical)) == 8 and
            physical == verdict.get('physical_ids') == allocation.get('physical_ids'), 'bundle physical device mismatch')
    formal = cfg['mode'] == 'integrated'
    require(verdict.get('status') == ('BUNDLE_COMPLETED_PENDING_WORKER_RELEASE' if formal else 'PREREQUISITES_ONLY') and
            verdict.get('formal_runs') == (3 if formal else 0), 'bundle did not complete its intended scope')
    if formal:
        read_unattended_precheck(cfg)
        gate = root/'unattended'/'gate.json'
        gate_hash = sha256_file(gate)
        require_unattended(dict(cfg,unattended_gate=str(gate),unattended_gate_sha256=gate_hash))
    summary = {}
    for phase in (*PHASES, *(('R1','R2','R3') if formal else ())):
        dir = root/phase
        sub = dir/'output'
        intent, ex, record = (load_json(dir/name) for name in ('intent.json','exit.json','verification.json'))
        rid = f'{expected_run_id}-{phase}'
        require(intent.get('run_id') == record.get('run_id') == rid and
                record.get('status') == 'IN_ALLOCATION_PASS', 'incomplete or stale subphase evidence')
        if phase == 'G2-abort':
            proof = record.get('summary',{})
            require(ex.get('kind') == 'controlled_abort' and ex.get('returncode') == -int(signal.SIGKILL) and
                    proof.get('state') == 'ABORT_CONFIRMED' and proof.get('child_cleaned') is True and
                    proof.get('npu_contexts_cleaned') is True and
                    sha256_file(dir/'abort-intent.json') == proof.get('witness_sha256'), 'missing controlled cleanup proof')
            continue
        require(ex.get('returncode') == 0,'unexpected subphase process exit')
        if phase == 'kernels':
            verify_kernels(sub,task,physical[:1])
        elif phase == 'G1':
            verify_g1(sub,task,physical[:2],rid)
        else:
            run = load_json(sub/'run.json')
            actual = load_json(dir/'config.json')
            if phase.startswith('R'):
                require(actual.get('unattended_gate_sha256') == gate_hash, 'different formal subrun U gate')
            require(run.get('worker_task_id') == task and run.get('device_map') == physical and
                    run.get('phase') == ('G4' if phase.startswith('R') else phase) and
                    run.get('model_sha256') == cfg['model_sha256'] and run.get('code_sha256') == cfg['code_sha256'] and
                    all(actual.get(k) == v for k,v in cfg.items()), 'invalid subphase allocation or frozen primary fields')
            summary[phase] = verify_run(sub,Path(cfg['dataset_root']),expected_run_id=rid,
                                        expected_config_sha256=sha256_file(dir/'config.json'))
    return summary
