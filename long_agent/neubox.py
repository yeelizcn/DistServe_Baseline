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
        r = self.command('submit', '--device-num', str(intent['devices']), '--timeout',
                         f"{intent['timeout_s']}s", '--workdir', intent['workdir'], '--', *intent['argv'])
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
                detail.get('target') == {'type': 'host'} and detail.get('workdir') == intent['workdir'] and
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
            return dict(state=state.upper())
        if state not in ('completed', 'failed', 'cancelled'):
            return dict(state='UNKNOWN')
        detail = self.command('result', task)
        if detail.get('task_id') != task or detail.get('user_id') != self.owner or detail.get('status') != state:
            raise ValueError('terminal identity or status mismatch')
        result = detail.get('result') or {}
        error = result.get('error')
        terminal = type(detail.get('finished_at')) in (int, float)
        sandbox_name = detail.get('sandbox_name')
        # Clean completed v2 task is terminal only after Worker cleanup. On
        # error, require an independent sandbox listing when its name is known.
        released = terminal and state == 'completed' and (not error) and result.get('returncode') == 0
        if terminal and not released:
            if state == 'cancelled' and detail.get('started_at') is None and not detail.get('devices'):
                released = True
            elif sandbox_name:
                snapshot = self.command('list', '--sandboxes')
                if isinstance(snapshot, dict) and isinstance(snapshot.get('sandboxes'), list):
                    released = all(r.get('name') != sandbox_name for r in snapshot['sandboxes'])
        return dict(state=state.upper(), returncode=result.get('returncode'), timed_out=result.get('timed_out'),
                    error=error if isinstance(error, str) and re.fullmatch(r'[a-z0-9_;-]{1,100}', error) else
                    'worker_error' if error else None, resources_released=bool(released),
                    **{k: detail[k] for k in ('created_at','started_at','finished_at','execution_started_at',
                                               'effective_timeout_seconds') if k in detail})

    def verify(self, step, job):
        output = Path(job['output_path'])
        config = Path(step['task_config'])
        if sha256_file(config) != step['task_config_sha256']:
            return False
        inputs = load_json(config)
        verify_run(output, Path(inputs['dataset_root']), expected_run_id=job['run_id'],
                   expected_config_sha256=step['task_config_sha256'])
        return True
