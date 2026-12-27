"""Batch A only: bounded site trial of controller receipts, not a G4 gate.

On the site, run ``python -m long_agent.u_site PERMIT SHA256`` noninteractively
in a detached session; run the identical command again to check replay. Optional
``--admit-only`` exits after the first tick so the next invocation can exercise a
real process restart. Resume promptly: admitted workers have a finite wait.

The operator-created JSON permit must set purpose="distserve-a-zero-card-receipts",
allow_submit=true, max_npu_cards=0, max_tasks=3, site_cli_contract_verified=true,
stop_at_epoch_s (integer, at most 15 minutes out), worker_owner, absolute
neubox_executable and worker_python, and absolute trial_root. Use a new, private,
canonical A-u-site-<tag> directory under an existing private shared host parent;
never use a production ledger, and never change root or permit to resume.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

from .artifacts import atomic_json, load_json, unique_fields
from .campaign import Ledger, exclusive, summarize, tick, validate
from .dataset import sha256_file
from .neubox import NeuBox

PURPOSE = 'distserve-a-zero-card-receipts'
COHORTS = ('trial-a1', 'trial-a2')
DEPENDENT = 'trial-a-after'
TASKS = (*COHORTS, DEPENDENT)
TIMEOUT = 90
WAIT = 60
POLL = 2
TID = re.compile(r'[a-f0-9]{12}\Z')

# Fixed stdlib-only workload; cannot run a payload supplied by the permit.
# The Worker timeout also bounds the read of fd 0 if the site violates EOF.
WORKER = '''import json, os, sys, time
from pathlib import Path
campaign, logical, run_id, output, wait = sys.argv[1:]
out = Path(output)
if any(os.isatty(fd) for fd in (0, 1, 2)) or os.read(0, 1) != b"":
    raise SystemExit("expected no TTY and EOF on stdin")
if int(wait):
    deadline = time.monotonic() + int(wait)
    gate = out.parent / "admitted.json"
    while not gate.is_file():
        if time.monotonic() >= deadline:
            raise SystemExit("admission barrier timed out")
        time.sleep(0.25)
    admit = json.loads(gate.read_text(encoding="utf-8"))
    if admit["campaign_id"] != campaign or admit["jobs"][logical]["run_id"] != run_id:
        raise SystemExit("admission barrier identity mismatch")
out.mkdir(mode=0o700)
with (out / "receipt.json").open("x", encoding="utf-8") as f:
    json.dump(dict(campaign_id=campaign, logical_id=logical, run_id=run_id,
                   stdin_eof=True, no_tty=True, admission_barrier=bool(int(wait))), f)
    f.flush()
    os.fsync(f.fileno())
'''


def _read_permit(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('explicit trial permit SHA-256 mismatch')
    p = json.loads(raw, object_pairs_hook=unique_fields)
    cutoff = p.get('stop_at_epoch_s')
    if (p.get('purpose') != PURPOSE or p.get('allow_submit') is not True or
            p.get('site_cli_contract_verified') is not True or
            type(p.get('max_npu_cards')) is not int or p['max_npu_cards'] != 0 or
            type(p.get('max_tasks')) is not int or p['max_tasks'] != len(TASKS) or
            type(cutoff) is not int or not time.time() < cutoff <= time.time() + 900 or
            not isinstance(p.get('worker_owner'), str) or
            not re.fullmatch(r'[A-Za-z0-9_.-]{1,64}', p['worker_owner'])):
        raise ValueError('need a current explicit zero-card trial permit for at most three jobs')
    return p


def _config(p, digest):
    root = Path(p['trial_root'])
    if (not root.is_absolute() or root != root.resolve() or
            not re.fullmatch(r'A-u-site-[A-Za-z0-9][A-Za-z0-9-]{0,35}', root.name) or
            not root.parent.is_dir()):
        raise ValueError('use a dedicated canonical A-u-site-<tag> directory')
    for key in ('worker_python', 'neubox_executable'):
        path = Path(p[key])
        if not path.is_absolute() or not path.is_file() or '{' in str(path):
            raise ValueError(f'{key} must be an existing absolute executable path')
    if '{' in str(root):
        raise ValueError('trial root may not contain template syntax')
    steps = [dict(logical_id=k, needs=[] if k in COHORTS else list(COHORTS), phase='u-site-receipt',
                  devices=0, cpu_cores=1, mem_gib=1, timeout_s=TIMEOUT, cwd=str(root),
                  output_root=str(root / 'outputs'),
                  argv=[p['worker_python'], '-I', '-S', '-c', WORKER, root.name, k,
                        '{run_id}', '{output}', str(WAIT if k in COHORTS else 0)]) for k in TASKS]
    cfg = dict(batch='A', system='DistServe', campaign_id=root.name, permit_sha256=digest,
               ledger_root=str(root), steps=steps, site_cli_contract_verified=True,
               neubox_executable=p['neubox_executable'], worker_owner=p['worker_owner'])
    validate(cfg)
    return cfg


class ReceiptSite(NeuBox):
    """Only the dedicated trial uses this verifier and the lost-receipt injection."""
    def __init__(self, config, permit_file, cutoff):
        super().__init__(config)
        self.root = Path(config['ledger_root'])
        self.permit_file = permit_file
        self.cutoff = cutoff

    def command(self, *args):
        if time.time() >= self.cutoff:
            raise ValueError('trial observation cutoff')
        return super().command(*args)

    def _matches_intent(self, step, intent):
        run_id = intent['run_id']
        if not re.fullmatch(re.escape(step['logical_id']) + r'-[0-9]+-[a-f0-9]{8}', run_id):
            return False
        output = str(self.root / 'outputs' / run_id)
        argv = ['/usr/bin/env', '--chdir=' + str(self.root), '--', *[
            a.replace('{run_id}', run_id).replace('{output}', output) for a in step['argv']]]
        return (intent['argv'] == argv and intent['output_path'] == output and
                intent['workdir'] == str(self.root) and intent['campaign_id'] == self.config['campaign_id'] and
                intent['logical_id'] == step['logical_id'] and intent['devices'] == step['devices'] == 0 and
                intent['timeout_s'] == TIMEOUT and intent['cpu_cores'] == intent['mem_gib'] == 1)

    def submit(self, intent):
        _read_permit(self.permit_file, self.config['permit_sha256'])
        step = next((s for s in self.config['steps'] if s['logical_id'] == intent['logical_id']), None)
        if step is None or not self._matches_intent(step, intent) or time.time() + TIMEOUT >= self.cutoff:
            raise ValueError('outside the bounded zero-card trial')
        receipt = super().submit(intent)
        task = receipt['task_id']
        if not isinstance(task, str) or not TID.fullmatch(task):
            raise ValueError('unexpected Worker ID format')
        if intent['logical_id'] == COHORTS[0]:
            # Audit only. Never feed this ID to Ledger or the lookup path.
            folder = self.root / intent['run_id']
            atomic_json(folder / 'lost_receipt_audit.json', receipt)
            raise OSError('injected local loss after Worker accepted')
        return receipt

    def lookup(self, intent):
        matches = super().lookup(intent)  # Worker owner, argv, target and creation window
        folder = self.root / intent['run_id']
        if any(not TID.fullmatch(m) for m in matches):
            raise ValueError('unexpected Worker ID in exact lookup')
        atomic_json(folder / 'lookup.json', dict(source='Worker exact argv lookup', task_ids=matches))
        if len(matches) == 1 and not (folder / 'submit.json').exists():
            atomic_json(folder / 'submit.json', dict(task_id=matches[0], source='Worker exact argv lookup'))
        return matches

    def proof(self, step, job):
        if step.get('phase') != 'u-site-receipt' or step['logical_id'] not in TASKS or step['devices'] != 0:
            return False  # never overrides or delegates to production verification
        folder = self.root / job['run_id']
        intent = load_json(folder / 'intent.json')
        out = self.root / 'outputs' / job['run_id']
        receipt = out / 'receipt.json'
        if (out.resolve() != out or receipt.resolve() != receipt or str(out) != job['output_path'] or
                intent['run_id'] != job['run_id'] or not self._matches_intent(step, intent)):
            return False
        logical = step['logical_id']
        expected = dict(campaign_id=self.config['campaign_id'], logical_id=logical, run_id=job['run_id'],
                        stdin_eof=True, no_tty=True, admission_barrier=logical in COHORTS)
        actual = load_json(receipt)
        if (actual != expected or any(type(actual[k]) is not bool
                                     for k in ('stdin_eof', 'no_tty', 'admission_barrier'))):
            return False
        task = job['task_id']
        if super().lookup(intent) != [task]:
            return False
        row = self.command('result', task)
        result = row.get('result') or {}
        if (row.get('task_id') != task or row.get('user_id') != self.owner or row.get('status') != 'completed' or
                row.get('command_argv') != intent['argv'] or row.get('devices') != [] or
                type(row.get('device_num')) is not int or row['device_num'] != 0 or
                row.get('timeout_seconds') != TIMEOUT or row.get('effective_timeout_seconds') != TIMEOUT or
                type(result.get('returncode')) is not int or result['returncode'] != 0 or
                result.get('timed_out') is not False or result.get('error') or
                not all(type(row.get(k)) in (int, float) for k in ('created_at', 'started_at', 'finished_at')) or
                not row['created_at'] <= row['started_at'] <= row['finished_at']):
            return False
        release = self.release(row)
        if release['confirmed'] is not True:
            return False
        return dict(task_id=task, exact_argv=True, created_at=row['created_at'], started_at=row['started_at'],
                    finished_at=row['finished_at'], device_num=0, effective_timeout_seconds=TIMEOUT,
                    release=release, receipt_sha256=sha256_file(receipt))

    def verify(self, step, job):
        """Persist the independent proof used by tick, without storing raw logs."""
        proof = self.proof(step, job)
        if not proof:
            return False
        atomic_json(self.root / job['run_id'] / 'worker.json', proof)
        return True


def _barrier(root, cfg, ledger):
    jobs = ledger.state['jobs']
    first = {k: {f: jobs[k][f] for f in ('task_id', 'run_id')}
             for k in COHORTS if jobs.get(k, {}).get('task_id')}
    if len(first) != len(COHORTS) or len({j['task_id'] for j in first.values()}) != len(COHORTS):
        return
    path = root / 'outputs' / 'admitted.json'
    record = dict(campaign_id=cfg['campaign_id'], jobs=first)
    if not path.exists():
        atomic_json(path, record)
    elif load_json(path) != record:
        raise ValueError('admission barrier no longer matches pinned attempts')


def _snapshot(root, cfg, ledger, site):
    jobs = ledger.state['jobs']
    if len({j['task_id'] for j in jobs.values()}) != len(TASKS):
        raise ValueError('expected three distinct Worker IDs')
    if len({j['output_path'] for j in jobs.values()}) != len(TASKS):
        raise ValueError('expected three distinct receipts')
    proofs = {}
    for step in cfg['steps']:
        k = step['logical_id']
        job = jobs[k]
        folder = root / job['run_id']
        proof = site.proof(step, job)
        if not proof or proof != load_json(folder / 'worker.json'):
            raise ValueError(f'Worker or receipt failed replay verification: {k}')
        proofs[k] = proof
    first_proofs = [proofs[k] for k in COHORTS]
    first_pass = load_json(root / 'first-pass.json')
    journal = [json.loads(line) for line in (root / 'journal.jsonl').read_text(encoding='utf-8').splitlines()]
    started = [r['logical_id'] for r in journal if r['state'] == 'SUBMITTING']
    parent_valid = [r['seq'] for r in journal if r['logical_id'] in COHORTS and r['state'] == 'VALID']
    child_start = [r['seq'] for r in journal if r['logical_id'] == DEPENDENT and r['state'] == 'SUBMITTING']
    first = jobs[COHORTS[0]]
    folder = root / first['run_id']
    recovered = load_json(folder / 'submit.json')
    return dict(state_sha256=sha256_file(root / 'state.json'), journal_sha256=sha256_file(root / 'journal.jsonl'),
                jobs=jobs, worker=proofs, checks=dict(
                    both_admitted_before_terminal_observation=(first_pass == {COHORTS[0]: 'SUBMITTING',
                                                                              COHORTS[1]: 'QUEUED'} and
                        max(r['created_at'] for r in first_proofs) < min(r['finished_at'] for r in first_proofs)),
                    dependent_after_both_verified=(len(parent_valid) == 2 and len(child_start) == 1 and
                        max(parent_valid) < child_start[0] and
                        max(r['finished_at'] for r in first_proofs) <= proofs[DEPENDENT]['created_at']),
                    lost_receipt_rediscovered=(recovered == dict(task_id=first['task_id'],
                        source='Worker exact argv lookup') and
                        load_json(folder / 'lost_receipt_audit.json')['task_id'] == first['task_id']),
                    exactly_one_attempt_per_job=(started == list(TASKS) and
                        all(j['attempt'] == 1 for j in jobs.values()))))


def _check_lock(path):
    try:
        with exclusive(path):
            pass
    except BlockingIOError:
        return
    except OSError as exc:
        if os.name == 'nt' and exc.errno == 13:  # msvcrt lock already held
            return
        raise
    raise ValueError('second writer was not excluded by the active lock')


def run_trial(permit_file, digest, *, admit_only=False):
    permit = _read_permit(permit_file, digest)
    cfg = _config(permit, digest)
    root = Path(cfg['ledger_root'])
    try:
        root.mkdir(mode=0o700)
        fresh = True
    except FileExistsError:
        fresh = False
    lock, pin = root / 'controller.lock', root / 'trial-pin.json'
    if (not fresh and not (pin.is_file() and lock.is_file())) or lock.resolve() != lock or pin.resolve() != pin:
        raise ValueError('refusing a pre-existing unpinned or redirected trial directory')
    cutoff = permit['stop_at_epoch_s']
    with exclusive(lock):
        _check_lock(lock)
        info = lock.stat()
        identity = dict(config=cfg, lock_dev=info.st_dev, lock_inode=info.st_ino)
        if fresh:
            (root / 'outputs').mkdir(mode=0o700)
            atomic_json(pin, identity)
        if (load_json(pin) != identity or not (root / 'outputs').is_dir() or
                (root / 'outputs').resolve() != root / 'outputs'):
            raise ValueError('pinned trial configuration or output directory mismatch')
        site = ReceiptSite(cfg, permit_file, cutoff)
        ledger_path = root / 'state.json'
        if ledger_path.resolve() != ledger_path or (not fresh and not ledger_path.is_file()):
            raise ValueError('missing or redirected pinned ledger; refusing new submissions')
        ledger = Ledger(root, cfg)
        bounds = dict(stop_at_epoch_s=cutoff, max_attempts=1)
        report = dict(purpose=PURPOSE, g4_gate=False, active_lock_excludes_second_writer=True,
                      caps=dict(devices=0, cpu_per_job=1, gib_per_job=1, seconds_per_job=TIMEOUT,
                                max_tasks=len(TASKS), stop_at_epoch_s=cutoff),
                      injected=['controller-side receipt loss after actual submit response'],
                      site_checks=['Worker submit/lookup/terminal/release', 'worker EOF/no TTY receipt',
                                'dependency and replay via pinned campaign Ledger/tick'],
                      not_claimed=['SSH disconnect', 'reverse admission order', 'U3–U5', 'G4'])

        def publish(status, **fields):
            result = dict(report, status=status, steps=summarize(cfg, ledger)['steps'], **fields)
            atomic_json(root / 'trial.json', result)
            return result

        if fresh:
            tick(cfg, ledger, site, bounds)  # no observations: both intents are new
            atomic_json(root / 'first-pass.json', {k: j['state'] for k, j in ledger.state['jobs'].items()})
        if admit_only:
            if not fresh:
                raise ValueError('--admit-only requires a new trial; resume without it')
            return publish('ADMITTED_OR_UNCERTAIN')

        # Discard all in-memory controller state before recovery. --admit-only
        # allows the same transition across two actual controller processes.
        ledger = Ledger(root, cfg)
        while time.time() < cutoff:
            tick(cfg, ledger, site, bounds)
            states = summarize(cfg, ledger)['steps']
            if set(states.values()) == {'VALID'}:
                try:
                    snapshot = _snapshot(root, cfg, ledger, site)
                except (OSError, ValueError, subprocess.SubprocessError):
                    return publish('RECHECK_UNCONFIRMED')
                baseline = root / 'baseline.json'
                if not all(snapshot['checks'].values()):
                    return publish('CHECK_FAILED', snapshot=snapshot)
                if baseline.exists():
                    # This startup loaded the existing VALID ledger; tick
                    # skipped all jobs. Also query the Worker for exact unique
                    # matches and independently re-read immutable receipts.
                    same = load_json(baseline) == snapshot
                    return publish('REPLAY_CONFIRMED' if same else 'CHECK_FAILED',
                                   snapshot=snapshot, replay_no_new_submits=same)
                atomic_json(baseline, snapshot)
                return publish('READY_FOR_REPLAY', snapshot=snapshot, replay_no_new_submits=None)
            if time.time() < cutoff:
                _barrier(root, cfg, ledger)
            if not (set(states.values()) & {'QUEUED', 'RUNNING', 'SUBMITTING', 'UNKNOWN', 'CLEANUP_UNCONFIRMED'}):
                break
            publish('OBSERVING')
            time.sleep(max(0, min(POLL, cutoff - time.time())))
        return publish('INCOMPLETE')  # never cancel or re-submit uncertain tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('permit', type=Path)
    parser.add_argument('sha256')
    parser.add_argument('--admit-only', action='store_true')
    args = parser.parse_args()
    report = run_trial(args.permit, args.sha256, admit_only=args.admit_only)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report['status'] in {'ADMITTED_OR_UNCERTAIN', 'READY_FOR_REPLAY', 'REPLAY_CONFIRMED'} else 1


if __name__ == '__main__':
    raise SystemExit(main())
