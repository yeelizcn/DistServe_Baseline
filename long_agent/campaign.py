"""Restart-safe single-batch controller. All side effects require an explicit permit."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import os
import re
import subprocess
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from .artifacts import atomic_json, json_line, load_json
from .dataset import sha256_file

LOGICAL = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,64}\Z')
BLOCKERS = {'INVALID', 'UNKNOWN', 'CANCELLED', 'BLOCKED', 'CLEANUP_UNCONFIRMED'}


@contextmanager
def exclusive(path: Path):
    """Kernel lock vanishes on process restart; never steal a live lock."""
    with path.open('a+b') as f:
        if os.name == 'nt':
            import msvcrt
            f.seek(0, os.SEEK_END)
            if not f.tell():
                f.write(b'0')
                f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == 'nt':
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def validate(config):
    if config.get('batch') != 'A' or config.get('system') != 'DistServe':
        raise ValueError('this controller is Batch A only')
    if not isinstance(config.get('campaign_id'), str) or not LOGICAL.fullmatch(config['campaign_id']):
        raise ValueError('invalid campaign ID')
    steps, seen = config['steps'], set()
    if not steps:
        raise ValueError('no steps')
    if config.get('allocation_mode') == 'single-eight-card-bundle':
        npu = [s for s in steps if s.get('devices')]
        if (len(npu) != 1 or npu[0].get('phase') != 'bundle-A' or npu[0].get('devices') != 8 or
            type(npu[0].get('cpu_cores')) is not int or npu[0]['cpu_cores'] <= 0 or
            type(npu[0].get('mem_gib')) is not int or npu[0]['mem_gib'] <= 0):
            raise ValueError('exactly one eight-card bundle with explicit host caps required')
    elif any(s.get('phase') == 'bundle-A' for s in steps):
        raise ValueError('bundle-A requires the single allocation mode')
    for step in steps:
        name = step['logical_id']
        if not LOGICAL.fullmatch(name) or name in seen or not set(step['needs']) <= seen:
            raise ValueError('duplicate logical ID or invalid dependency ordering')
        if type(step['devices']) is not int or step['devices'] not in (0, 8):
            raise ValueError('expected a zero-card or eight-card step')
        if step.get('phase') in {'G1', 'G2-sample', 'G2-32', 'G3', 'G4'} and step['devices'] != 8:
            raise ValueError('target phases require the eight-card allocation')
        if type(step['timeout_s']) is not int or step['timeout_s'] <= 0:
            raise ValueError('task timeout is missing or invalid')
        if not step.get('argv') or not all(isinstance(x, str) and '\x00' not in x for x in step['argv']):
            raise ValueError('invalid task argv')
        if not Path(step['cwd']).is_absolute() or not Path(step['output_root']).is_absolute():
            raise ValueError('task directories must be absolute on this host')
        if not any('{run_id}' in x for x in step['argv']):
            raise ValueError('the command must include the unique attempt ID')
        seen.add(name)


class Ledger:
    def __init__(self, root, config):
        self.root, self.config = root, config
        self.path = root / 'state.json'
        h = hashlib.sha256(json_line(config)).hexdigest()
        self.state = load_json(self.path) if self.path.exists() else dict(config_sha256=h, jobs={})
        if self.state['config_sha256'] != h:
            raise ValueError('campaign changed in an existing ledger; use an explicitly new campaign')

    def record(self, key, **fields):
        jobs = self.state['jobs']
        job = {**jobs.get(key, {}), **fields}
        jobs[key] = job
        self.state['seq'] = self.state.get('seq', 0) + 1
        atomic_json(self.path, self.state)
        with (self.root / 'journal.jsonl').open('ab') as f:
            f.write(json_line(dict(seq=self.state['seq'], epoch_s=time.time(), logical_id=key, **job)))
            f.flush()
            os.fsync(f.fileno())
        return job


def check_live_permit(config, *, clock=time.time):
    permit_file = config.get('permit_file')
    expected = config.get('permit_sha256')
    if not permit_file or not expected or sha256_file(Path(permit_file)) != expected:
        raise ValueError('mutable actions denied: no matching explicit operator permit')
    permit = load_json(Path(permit_file))
    if (permit.get('campaign_id') != config['campaign_id'] or permit.get('allow_submit') is not True
        or type(permit.get('stop_at_epoch_s')) is not int or clock() >= permit['stop_at_epoch_s']
        or type(permit.get('max_npu_card_seconds')) is not int or permit['max_npu_card_seconds'] <= 0
        or type(permit.get('queue_observation_s')) is not int or permit['queue_observation_s'] <= 0
        or type(permit.get('max_attempts')) is not int or not 1 <= permit['max_attempts'] <= 3):
        raise ValueError('authorization is expired, incomplete, or for a different campaign')
    required = sum(s['devices']*s['timeout_s'] for s in config['steps'])*permit['max_attempts']
    if required > permit['max_npu_card_seconds']:
        raise ValueError('requested work exceeds conservative card-time budget')
    return permit


def intent_for(config, step):
    now = time.time_ns()
    rid = f"{step['logical_id']}-{now}-{uuid.uuid4().hex[:8]}"
    return dict(campaign_id=config['campaign_id'], logical_id=step['logical_id'], run_id=rid,
                epoch_s=now / 1e9, workdir=step['cwd'], devices=step['devices'], timeout_s=step['timeout_s'],
                output_path=str(Path(step['output_root']) / rid),
                **{k: step[k] for k in ('cpu_cores','mem_gib') if k in step},
                argv=['/usr/bin/env', '--chdir='+step['cwd'], '--',
                      *[a.replace('{run_id}', rid).replace('{output}', str(Path(step['output_root']) / rid)) for a in step['argv']]])


def check_g4(config, step):
    if step.get('phase') != 'G4':
        return
    frozen, gate_file = config.get('frozen_fingerprint'), config.get('unattended_gate')
    if not frozen or not gate_file:
        raise ValueError('missing unattended gate proof')
    gate_file = Path(gate_file)
    if sha256_file(gate_file) != config.get('unattended_gate_sha256'):
        raise ValueError('unattended gate checksum mismatch')
    gate = load_json(gate_file)
    if gate.get('status') != 'PASS' or gate.get('frozen_fingerprint') != frozen:
        raise ValueError('unattended gate not passed for the frozen configuration')


def check_bundle_ready(step):
    if step.get('phase') != 'bundle-A':
        return
    from .bundle import read_unattended_precheck, validate as validate_bundle
    path = Path(step['task_config'])
    if not path.is_absolute() or sha256_file(path) != step['task_config_sha256']:
        raise ValueError('bundle task config checksum mismatch')
    cfg = load_json(path)
    validate_bundle(cfg,'bundle-preflight')
    if step['timeout_s'] > cfg['max_worker_timeout_s']:
        raise ValueError('bundle timeout request exceeds its frozen cap')
    if cfg['mode'] == 'integrated':
        read_unattended_precheck(cfg)


def tick(config, ledger, adapter, permit):
    """One bounded pass: reconcile, observe, then submit eligible work.

    Adapter.lookup confirms exact owner+command+attempt identity. Zero or
    multiple matches never license resubmission. Adapter.observe reports
    scheduler terminal status, return code, and separately release proof.
    Adapter.verify independently re-computes valid output before indexing.
    """
    for step in config['steps']:
        key = step['logical_id']
        jobs = ledger.state['jobs']
        old = jobs.get(key, {})
        state = old.get('state', 'PLANNED')
        if state in BLOCKERS - {'UNKNOWN', 'CLEANUP_UNCONFIRMED'} or state == 'VALID':
            continue
        if state in {'SUBMITTING', 'UNKNOWN'} and not old.get('task_id'):
            folder = ledger.root / old['run_id']
            intent = load_json(folder / 'intent.json')
            saved = folder / 'submit.json'
            try:
                matches = [load_json(saved)['task_id']] if saved.exists() else adapter.lookup(intent)
            except (OSError, ValueError, subprocess.SubprocessError):
                matches = []
            if len(matches) != 1 or not matches[0]:
                if state != 'UNKNOWN':
                    ledger.record(key, state='UNKNOWN')
                continue
            old = ledger.record(key, state='QUEUED', task_id=matches[0])
        if old.get('task_id'):
            try:
                observed = adapter.observe(old['task_id'])
            except (OSError, ValueError, subprocess.SubprocessError):
                # Connection loss is not proof of task failure or resource release.
                continue
            status = observed.get('state')
            if status in {'QUEUED', 'RUNNING'}:
                if status != old['state']:
                    ledger.record(key, state=status)
                continue
            if status not in {'COMPLETED', 'FAILED', 'CANCELLED'}:
                if old['state'] != 'UNKNOWN':
                    ledger.record(key, state='UNKNOWN')
                continue
            folder = ledger.root / old['run_id']
            atomic_json(folder / 'result.json', observed)
            if observed.get('resources_released') is not True:
                if old['state'] != 'CLEANUP_UNCONFIRMED':
                    ledger.record(key, state='CLEANUP_UNCONFIRMED')
                continue
            if status == 'CANCELLED':
                ledger.record(key, state='CANCELLED')
            elif (status == 'COMPLETED' and type(observed.get('returncode')) is int and observed['returncode'] == 0
                  and observed.get('timed_out') is False and not observed.get('error')):
                try:
                    verdict = adapter.verify(step, old)
                except (OSError, ValueError, subprocess.SubprocessError):
                    verdict = False
                if verdict is True:
                    atomic_json(folder / 'VALID.json', dict(run_id=old['run_id'], task_id=old['task_id']))
                ledger.record(key, state='VALID' if verdict is True else 'INVALID')
            elif (observed.get('retry_class') in {'verified_transient'} and
                  old['attempt'] < permit['max_attempts'] and old.get('reason') != observed.get('fingerprint')):
                ledger.record(key, state='RETRY_WAIT', task_id=None, retry_at=time.time()+120*old['attempt'],
                              reason=observed.get('fingerprint'))
            else:
                ledger.record(key, state='INVALID')
            continue
        if state == 'UNKNOWN' or state == 'SUBMITTING':
            continue
        if state == 'RETRY_WAIT' and time.time() < old['retry_at']:
            continue
        if not all(jobs.get(dep, {}).get('state') == 'VALID' for dep in step['needs']):
            continue
        if time.time()+step['timeout_s'] >= permit['stop_at_epoch_s']:
            ledger.record(key, state='BLOCKED', reason='campaign cutoff')
            continue
        try:
            check_g4(config, step)
            check_bundle_ready(step)
        except (ValueError, OSError, KeyError, TypeError):
            ledger.record(key, state='BLOCKED', reason='missing matched unattended evidence or invalid bundle preflight')
            continue
        intent = intent_for(config, step)
        folder = ledger.root / intent['run_id']
        folder.mkdir(exist_ok=False)
        atomic_json(folder / 'intent.json', intent)
        ledger.record(key, state='SUBMITTING', run_id=intent['run_id'], task_id=None,
                      attempt=old.get('attempt', 0)+1, submitted_at=time.time(), output_path=intent['output_path'])
        try:
            receipt = adapter.submit(intent)
            task = receipt.get('task_id')
        except (OSError, ValueError, subprocess.SubprocessError):
            continue
        if not isinstance(task, str) or not task:
            continue
        atomic_json(folder / 'submit.json', receipt)
        ledger.record(key, state='QUEUED', task_id=task)
    return ledger.state


def summarize(config, ledger):
    rows = {s['logical_id']: ledger.state['jobs'].get(s['logical_id'], {}).get('state', 'PLANNED') for s in config['steps']}
    values = set(rows.values())
    if values == {'VALID'}:
        status = 'COMPLETE'
    elif values & {'QUEUED', 'RUNNING', 'RETRY_WAIT', 'SUBMITTING', 'CLEANUP_UNCONFIRMED'}:
        # Worker terminal can precede sandbox or reservation teardown. Keep
        # reconciling the same accepted ID, without releasing dependencies.
        status = 'ACTIVE'
    elif values & BLOCKERS:
        status = 'PARTIAL' if 'VALID' in values else 'BLOCKED'
    else:
        status = 'NOT_STARTED'
    return dict(status=status, steps=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['plan', 'run', 'resume', 'status', 'verify'])
    p.add_argument('config', type=Path)
    a = p.parse_args()
    config = load_json(a.config)
    validate(config)
    root = Path(config['ledger_root'])
    if a.action == 'plan':
        print(json_line(config['steps']).decode(), end='')
        return
    if a.action == 'status':
        print(json_line(summarize(config, Ledger(root, config))).decode(), end='')
        return
    module, sep, name = config.get('site_adapter', '').partition(':')
    if not sep:
        raise ValueError('site adapter not configured/verified')
    if a.action == 'verify':
        adapter = getattr(importlib.import_module(module), name)(config)
        old = Ledger(root, config).state['jobs']
        for step in config['steps']:
            key = step['logical_id']
            if old.get(key, {}).get('state') == 'VALID' and adapter.verify(step, old[key]) is not True:
                raise ValueError(f'previously valid step no longer verifies: {key}')
        return
    if any(s['devices'] for s in config['steps']) and config.get('allocation_mode') != 'single-eight-card-bundle':
        raise ValueError('user authorization requires a single eight-card bundle, not independent NPU submissions')
    check_live_permit(config)
    root.mkdir(parents=True, exist_ok=True)
    with exclusive(root / 'controller.lock'):
        adapter = getattr(importlib.import_module(module), name)(config)
        ledger = Ledger(root, config)
        while True:
            permit = check_live_permit(config)
            tick(config, ledger, adapter, permit)
            status = summarize(config, ledger)
            atomic_json(root / 'summary.json', status)
            if status['status'] != 'ACTIVE':
                break
            oldest = [j['submitted_at'] for j in ledger.state['jobs'].values() if j['state'] == 'QUEUED']
            if oldest and time.time()-min(oldest) > permit['queue_observation_s']:
                atomic_json(root / 'summary.json', dict(status='BLOCKED_PENDING_OBSERVATION', steps=status['steps']))
                break  # explicit monitoring stop, never cancel without an independent site recovery permit
            time.sleep(30)


if __name__ == '__main__':
    main()
