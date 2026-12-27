"""CPU tests: the Worker CLI boundary is mocked; no SSH or NeuBox process."""
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from long_agent.artifacts import atomic_json, load_json
from long_agent.campaign import exclusive
from long_agent.dataset import sha256_file
from long_agent.neubox import NeuBox
from long_agent.u_site import COHORTS, DEPENDENT, PURPOSE, TASKS, TIMEOUT, run_trial


class WorkerCLI:
    def __init__(self, case):
        self.case = case
        self.root = case.root
        self.rows = {}
        self.calls = []
        self.lookup_misses = 0
        self.pending_release_checks = 0
        self.bad_caps = False

    def command(self, *argv):
        self.calls.append(argv)
        case = self.case
        if argv[0] == 'submit':
            case.assertEqual(argv[:11], ('submit', '--device-num', '0', '--timeout', '90s',
                                         '--cpu', '1', '--mem', '1', '--workdir', str(self.root)))
            case.assertEqual(argv[11:15], ('--', '/usr/bin/env', '--chdir=' + str(self.root), '--'))
            command = list(argv[12:])
            logical = command[-4]
            case.assertEqual(logical, TASKS[len(self.rows)])
            if logical == DEPENDENT:
                jobs = load_json(self.root / 'state.json')['jobs']
                case.assertTrue(all(jobs[key]['state'] == 'VALID' for key in COHORTS))
            task = f'{len(self.rows) + 1:012x}'
            self.rows[task] = dict(task_id=task, user_id='mock-a-owner', kind='task', mode='argv',
                                   status='queued', target={'type': 'host'}, workdir=None,
                                   devices=[], device_num=0, timeout_seconds=TIMEOUT,
                                   effective_timeout_seconds=TIMEOUT, command_argv=command,
                                   created_at=time.time())
            return dict(task_id=task, position=len(self.rows))
        if argv[:2] == ('tasks', '--all'):
            case.assertEqual(argv[2:5], ('-u', 'mock-a-owner', '--command'))
            matching = [r for r in self.rows.values() if argv[5] == re.escape(r['command_argv'][-3])]
            if self.lookup_misses:
                self.lookup_misses -= 1
                return dict(queue=[])
            # A broad queue query may also return a task with a different
            # owner or a same-owner nonmatching command. Neither can match.
            return dict(queue=[*self.rows.values(), *(dict(r, user_id='other-owner') for r in matching)])
        if argv[:2] == ('tasks', '--task-id'):
            case.assertEqual(argv[-1], '--health')
            row = self.rows[argv[2]]
            if row['status'] == 'queued':
                row.update(status='running', started_at=time.time())
            if row['status'] == 'running' and (self.root / 'outputs' / 'admitted.json').exists():
                # Run the fixed receipt payload with a real CPU subprocess and
                # closed stdin; the surrounding Worker status is still mocked.
                proc = subprocess.run(row['command_argv'][3:], input=b'',
                                      capture_output=True, timeout=5)
                case.assertEqual(proc.returncode, 0, proc.stderr.decode(errors='replace'))
                row.update(status='completed', finished_at=time.time(),
                           result=dict(returncode=0, timed_out=False, error=None))
                if self.bad_caps:
                    row['effective_timeout_seconds'] += 1
            return dict(queue=[dict(row)])
        if argv[0] == 'result':
            return dict(self.rows[argv[1]])
        if argv == ('list', '--sandboxes'):
            if self.pending_release_checks:
                self.pending_release_checks -= 1
                return dict(sandboxes=[dict(owner='mock-a-owner', devices=[],
                                            created_at=self.rows['000000000001']['started_at'])])
            return dict(sandboxes=[])
        raise AssertionError(f'unexpected CLI call: {argv}')


class SiteTrial(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        parent = Path(work.name).resolve()
        self.root = parent / 'A-u-site-mock'
        self.permit = parent / 'permit.json'
        self.auth = dict(purpose=PURPOSE, allow_submit=True, max_npu_cards=0, max_tasks=3,
                         stop_at_epoch_s=int(time.time()) + 120, worker_owner='mock-a-owner',
                         site_cli_contract_verified=True, neubox_executable=sys.executable,
                         worker_python=sys.executable, trial_root=str(self.root))
        atomic_json(self.permit, self.auth)
        self.cli = WorkerCLI(self)
        for mock in (patch.object(NeuBox, 'command', side_effect=self.cli.command),
                     patch('long_agent.u_site.POLL', 0)):
            mock.start()
            self.addCleanup(mock.stop)

    def start(self, **kw):
        return run_trial(self.permit, sha256_file(self.permit), **kw)

    def test_restarts_recover_real_lookup_path_and_never_resubmit(self):
        first = self.start(admit_only=True)
        self.assertEqual(first['steps'], {COHORTS[0]: 'SUBMITTING', COHORTS[1]: 'QUEUED', DEPENDENT: 'PLANNED'})
        self.assertEqual([call[0] for call in self.cli.calls], ['submit', 'submit'])
        folder = self.root / load_json(self.root / 'state.json')['jobs'][COHORTS[0]]['run_id']
        self.assertFalse((folder / 'submit.json').exists())
        self.assertEqual(load_json(folder / 'lost_receipt_audit.json')['task_id'], '000000000001')
        self.cli.lookup_misses = 1
        self.cli.pending_release_checks = 1
        completed = self.start()
        self.assertEqual(completed['status'], 'READY_FOR_REPLAY')
        self.assertTrue(all(completed['snapshot']['checks'].values()))
        self.assertFalse(completed['g4_gate'])
        self.assertIn('SSH disconnect', completed['not_claimed'])
        journal = (self.root / 'journal.jsonl').read_text(encoding='utf-8')
        self.assertIn('"state":"UNKNOWN"', journal)
        self.assertIn('"state":"CLEANUP_UNCONFIRMED"', journal)
        self.assertEqual(load_json(folder / 'submit.json'), dict(task_id='000000000001', source='Worker exact argv lookup'))
        self.assertEqual(len(self.cli.rows), 3)
        before = len(self.cli.calls)
        replay = self.start()
        self.assertEqual(replay['status'], 'REPLAY_CONFIRMED')
        self.assertIs(replay['replay_no_new_submits'], True)
        self.assertEqual(replay['snapshot'], completed['snapshot'])
        self.assertGreater(len(self.cli.calls), before)
        self.assertFalse(any(c[0] == 'submit' for c in self.cli.calls[before:]))
        self.assertEqual(load_json(self.root / 'trial.json'), replay)

    def test_same_active_lock_and_replaced_lock_are_denied(self):
        self.start(admit_only=True)
        lock = self.root / 'controller.lock'
        with exclusive(lock):
            with self.assertRaises(OSError):
                self.start()
        replacement = self.root / 'replacement'
        replacement.touch()
        replacement.replace(lock)
        with self.assertRaisesRegex(ValueError, 'pinned trial'):
            self.start()
        self.assertEqual(len(self.cli.calls), 2)

    def test_missing_pinned_state_never_re_admits(self):
        self.start(admit_only=True)
        (self.root / 'state.json').rename(self.root / 'preserved-state.json')
        with self.assertRaisesRegex(ValueError, 'missing or redirected pinned ledger'):
            self.start()
        self.assertEqual([c[0] for c in self.cli.calls], ['submit', 'submit'])

    def test_bad_permit_or_existing_unpinned_root_never_touches_cli(self):
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            run_trial(self.permit, '0' * 64)
        for key, bad in [('max_npu_cards', 8), ('max_tasks', 4), ('allow_submit', False),
                         ('stop_at_epoch_s', int(time.time()) + 3600), ('stop_at_epoch_s', 0)]:
            with self.subTest(key=key, bad=bad):
                atomic_json(self.permit, {**self.auth, key: bad})
                with self.assertRaisesRegex(ValueError, 'explicit zero-card trial permit'):
                    self.start()
        atomic_json(self.permit, self.auth)
        self.root.mkdir()
        with self.assertRaisesRegex(ValueError, 'unpinned'):
            self.start()
        self.assertEqual(self.cli.calls, [])

    def test_bad_effective_timeout_blocks_dependency(self):
        self.cli.bad_caps = True
        result = self.start()
        self.assertEqual(result['status'], 'INCOMPLETE')
        self.assertEqual(result['steps'][DEPENDENT], 'PLANNED')
        self.assertEqual([result['steps'][k] for k in COHORTS], ['INVALID', 'INVALID'])
        self.assertEqual(len(self.cli.rows), 2)
        self.assertFalse((self.root / 'baseline.json').exists())

    def test_tampered_receipt_cannot_pass_replay(self):
        completed = self.start()
        self.assertEqual(completed['status'], 'READY_FOR_REPLAY')
        output = Path(completed['snapshot']['jobs'][COHORTS[1]]['output_path'])
        atomic_json(output / 'receipt.json', {'stdin_eof': True})
        self.assertEqual(self.start()['status'], 'RECHECK_UNCONFIRMED')
        self.assertEqual(len(self.cli.rows), 3)


if __name__ == '__main__':
    unittest.main()
