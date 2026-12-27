"""Opt-in NeuBox CLI transport for the documented Worker v2 response shapes.

Requires live site version/behavior validation, a permitted campaign, and
pinned assets. Does not cancel tasks or consider an ambiguous submit rejected.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from .artifacts import load_json
from .dataset import sha256_file
from .verify_run import verify_run


class NeuBox:
    def __init__(self, config):
        self.config = config
        self.exe = Path(config['neubox_executable'])
        self.owner = config['worker_owner']
        if not self.exe.is_absolute() or not self.owner:
            raise ValueError('NeuBox absolute path and Worker owner required')
        if config.get('site_cli_contract_verified') is not True:
            raise ValueError('site CLI/Worker/reservation contract unverified')

    def command(self, *args):
        completed = subprocess.run([str(self.exe), '--json', *args], stdin=subprocess.DEVNULL,
                                   capture_output=True, check=True, timeout=30, encoding='utf-8')
        return json.loads(completed.stdout)

    def submit(self, intent):
        limits = []
        for key,flag in (('cpu_cores','--cpu'),('mem_gib','--mem')):
            if key in intent:
                if type(intent[key]) is not int or intent[key] <= 0:
                    raise ValueError('invalid explicit host cap')
                limits.extend([flag,str(intent[key])])
        r = self.command('submit', '--device-num', str(intent['devices']), '--timeout',
                         f"{intent['timeout_s']}s", *limits, '--workdir', intent['workdir'], '--', *intent['argv'])
        if not isinstance(r, dict) or not r.get('task_id'):
            raise ValueError('submission result has no verifiable task id')
        # Store fields needed for the recovery ledger, not raw logs/credentials.
        return {k: r[k] for k in ('task_id', 'position', 'queue_position', 'status') if k in r}

    def lookup(self, intent):
        query = self.command('tasks', '--all', '-u', self.owner, '--command', re.escape(intent['run_id']))
        if not isinstance(query, dict) or not isinstance(query.get('queue'), list):
            raise ValueError('unknown queue response shape')
        candidates = []
        for entry in query['queue']:
            if (entry.get('kind', 'task') != 'task' or entry.get('user_id') != self.owner or
                not isinstance(entry.get('task_id'), str)):
                continue
            detail = self.command('result', entry['task_id'])
            if (detail.get('task_id') == entry['task_id'] and detail.get('user_id') == self.owner and
                detail.get('mode') == 'argv' and detail.get('command_argv') == intent['argv'] and
                detail.get('target') == {'type': 'host'} and
                (detail.get('workdir') == intent['workdir'] or (detail.get('workdir') is None and
                  intent['argv'][:3] == ['/usr/bin/env', '--chdir='+intent['workdir'], '--'])) and
                type(detail.get('created_at')) in (int, float) and
                intent['epoch_s']-5 <= detail['created_at'] <= intent['epoch_s']+180):
                candidates.append(entry['task_id'])
        return list(dict.fromkeys(candidates))

    def observe(self, task):
        listing = self.command('tasks', '--task-id', task, '--health')
        candidates = listing.get('queue') if isinstance(listing, dict) else listing
        if isinstance(listing, dict) and listing.get('task_id') == task:
            candidates = [listing]
        if not isinstance(candidates, list):
            raise ValueError('unknown health response shape')
        rows = [row for row in candidates if row.get('task_id') == task]
        if len(rows) != 1:
            raise ValueError('no unique matching Worker task state')
        state = rows[0].get('status')
        if state in ('queued', 'running'):
            return dict(state=state.upper(), devices=list(rows[0].get('devices') or ()))
        if state not in ('completed', 'failed', 'cancelled'):
            return dict(state='UNKNOWN')
        detail = self.command('result', task)
        if detail.get('task_id') != task or detail.get('user_id') != self.owner or detail.get('status') != state:
            raise ValueError('terminal identity or status mismatch')
        result = detail.get('result') or {}
        error = result.get('error')
        terminal = type(detail.get('finished_at')) in (int, float)
        release = self.release(detail) if terminal else dict(confirmed=False)
        return dict(state=state.upper(), returncode=result.get('returncode'), timed_out=result.get('timed_out'),
                    error=error if isinstance(error, str) and re.fullmatch(r'[a-z0-9_;-]{1,100}', error) else
                    'worker_error' if error else None, resources_released=release['confirmed'], release_evidence=release,
                    **{k: detail[k] for k in ('created_at','started_at','finished_at','execution_started_at',
                                               'effective_timeout_seconds') if k in detail})

    def release(self, detail):
        """No pass based only on command exit; reconcile live Worker records too."""
        task, devices, count = detail['task_id'], detail.get('devices'), detail.get('device_num')
        started, finished = detail.get('started_at'), detail.get('finished_at')
        if not isinstance(devices, list) or type(count) is not int or not isinstance(finished, (float, int)):
            return dict(confirmed=False)
        if started is None and detail.get('status') == 'cancelled' and not devices:
            return dict(confirmed=True, never_allocated=True)
        if not isinstance(started, (float, int)) or len(set(devices)) != count:
            return dict(confirmed=False)
        sandboxes = self.command('list', '--sandboxes').get('sandboxes')
        if not isinstance(sandboxes, list):
            return dict(confirmed=False)
        # The running site may omit sandbox_name in result. Independently
        # reconcile own live sandbox by allocation and creation window.
        suspected = [row for row in sandboxes if row.get('owner') == self.owner and
                     ((detail.get('sandbox_name') and row.get('name') == detail['sandbox_name']) or
                      (isinstance(row.get('created_at'), (float,int)) and
                       started-5 <= row['created_at'] <= finished+5 and
                       set(row.get('devices') or ()) == set(devices)))]
        inventory_known = count == 0
        reserved = []
        snapshot_epoch_s = None
        if count:
            snapshot = self.command('devices')
            snapshot_epoch_s = snapshot.get('collected_at')
            all_cards = snapshot.get('devices')
            if (snapshot.get('available') is True and isinstance(snapshot_epoch_s, (int,float)) and
                snapshot_epoch_s >= finished and isinstance(all_cards, list)):
                cards = [r for r in all_cards if r.get('device') in devices]
                inventory_known = (len(cards) == count and {r.get('device') for r in cards} == set(devices) and
                                   all(r.get('reservations_known') is True and isinstance(r.get('reservations'), list)
                                       for r in cards))
                reserved = [r['device'] for r in cards if any(x.get('task_id') == task
                            for x in (r.get('reservations') or ()))]
        return dict(confirmed=bool(inventory_known and not reserved and not suspected),
                    reservation_inventory_known=inventory_known, reservation_snapshot_epoch_s=snapshot_epoch_s,
                    own_task_reserved_devices=reserved, matching_own_sandboxes=len(suspected), devices=devices)

    def verify(self, step, job):
        output = Path(job['output_path'])
        config = Path(step['task_config'])
        if sha256_file(config) != step['task_config_sha256']:
            return False
        inputs = load_json(config)
        if step.get('phase') == 'bundle-A':
            from .verify_bundle import verify_bundle
            detail = self.command('result', job['task_id'])
            if detail.get('user_id') != self.owner:
                return False
            verify_bundle(output, config, detail, self.command('devices'), expected_run_id=job['run_id'])
            return True
        run = load_json(output / 'run.json')
        detail = self.command('result', job['task_id'])
        if (run.get('worker_task_id') != job['task_id'] or detail.get('task_id') != job['task_id'] or
            detail.get('user_id') != self.owner or detail.get('status') != 'completed' or
            run.get('model_sha256') != inputs.get('model_sha256') or run.get('code_sha256') != inputs.get('code_sha256')):
            return False
        assigned = set(detail.get('devices') or ())
        cards = self.command('devices').get('devices')
        if not isinstance(cards, list) or len(assigned) != 8:
            return False
        match = [c for c in cards if c.get('device') in assigned and
                 c.get('mapping_certain') is True and not c.get('identity_ambiguous')]
        if len(match) != 8 or sorted(c['npu_id'] for c in match) != run.get('device_map'):
            return False
        verify_run(output, Path(inputs['dataset_root']), expected_run_id=job['run_id'],
                   expected_config_sha256=step['task_config_sha256'])
        return True
