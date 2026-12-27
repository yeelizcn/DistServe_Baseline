"""Bounded detached monitor for an existing own task; cannot submit or cancel."""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import time
from pathlib import Path

from .artifacts import atomic_json, json_line, load_json
from .campaign import exclusive
from .neubox import NeuBox


def watch(cli, owner, cwd, attempt, stop_at):
    now = time.time()
    if not now < stop_at <= now+21600:
        raise ValueError('observation requires an explicit cap at most six hours ahead')
    receipt = load_json(attempt/'submit.json')
    intent = load_json(attempt/'intent.json')
    tid = receipt['task_id']
    rid = intent['run_id']
    if not re.fullmatch(r'[a-f0-9]{12}', tid) or not re.fullmatch(r'[A-Za-z0-9_.-]{1,121}', rid):
        raise ValueError('invalid existing task or run ID')
    adapter = NeuBox(dict(neubox_executable=str(cli), worker_owner=owner, site_cli_contract_verified=True))
    output = attempt/'observer'
    output.mkdir(exist_ok=True, mode=0o700)
    with exclusive(output/'lock'):
        detail = adapter.command('result', tid)
        if (detail.get('task_id') != tid or detail.get('user_id') != owner or
            rid not in (detail.get('command_argv') or ()) or detail.get('command_argv') != intent['command_argv'] or
            detail.get('mode') != 'argv' or detail.get('target') != {'type':'host'} or
            detail.get('device_num') != intent['device_num']):
            raise ValueError('recorded task does not match Worker ownership and identity')
        for mark in ('created_at','timeout_seconds'):
            key = 'created_epoch' if mark == 'created_at' else mark
            if abs(detail[mark]-intent[key]) > (180 if mark == 'created_at' else 0):
                raise ValueError('recorded task does not match Worker submission window or limit')
        job = dict(task_id=tid, run_id=rid, watcher_pid=os.getpid(), cwd=str(cwd),
                   stop_at_epoch_s=stop_at, stdin_is_tty=os.isatty(0))

        def emit(detail):
            row = dict(**job, observed_epoch_s=time.time(), **detail)
            with (output/'journal.jsonl').open('ab') as f:
                f.write(json_line(row))
                f.flush()
                os.fsync(f.fileno())
            atomic_json(output/'status.json', row)

        while time.time() < stop_at:
            try:
                row = adapter.observe(tid)
            except (OSError, ValueError, subprocess.SubprocessError):
                row = dict(state='QUERY_UNVERIFIED')  # no command text or external log copied
            emit(row)
            if row['state'] in {'COMPLETED','FAILED','CANCELLED'} and row['resources_released'] is True:
                return
            time.sleep(max(0,min(60,stop_at-time.time())))
        emit(dict(state='OBSERVATION_CUTOFF', previous_state=row['state'] if 'row' in locals() else None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cli', type=Path)
    parser.add_argument('owner')
    parser.add_argument('attempt', type=Path)
    parser.add_argument('stop_at_epoch_s', type=int)
    args = parser.parse_args()
    watch(args.cli, args.owner, Path.cwd(), args.attempt, args.stop_at_epoch_s)


if __name__ == '__main__':
    main()
