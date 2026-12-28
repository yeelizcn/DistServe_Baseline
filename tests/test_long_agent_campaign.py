"""Failure-injection tests of the local Batch A controller without real tasks."""
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from long_agent.artifacts import atomic_json
from long_agent.campaign import Ledger, check_live_permit, exclusive, summarize, tick, validate
from long_agent.supervisor import check_input


class FakeWorker:
    def __init__(self):
        self.jobs = {}
        self.states = {}
        self.drop = False
        self.query_error = False
        self.filtered = False
        self.valid = True
        self.recover = True

    def submit(self, intent):
        task = f'task-{len(self.jobs)+1}'
        self.jobs[task] = intent
        self.states[task] = dict(state='QUEUED')
        if self.drop:
            self.drop = False
            raise subprocess.TimeoutExpired(['fake-neubox'], 30)
        return dict(task_id=task)

    def lookup(self, intent):
        return [id for id, saved in self.jobs.items() if saved == intent] if self.recover else []

    def observe(self, task):
        if self.query_error:
            raise subprocess.TimeoutExpired(['fake-neubox'], 5)
        return dict(self.states[task])

    def verify(self, step, job):
        return self.valid

    def finish(self, task, status='COMPLETED', released=True):
        self.states[task] = dict(state=status, resources_released=released,
                                 returncode=0, timed_out=False, error=None)


class Controller(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        def task(name, needs):
            return dict(logical_id=name, needs=needs, phase='G3', devices=8, timeout_s=120,
                        cwd=str(self.root), output_root=str(self.root), argv=['bin', '{run_id}', '{output}'])
        self.cfg = dict(batch='A', system='DistServe', campaign_id='ds-test',
                        steps=[task('a', []), task('b', []), task('c', ['a','b'])])
        self.permit = dict(stop_at_epoch_s=int(time.time())+10000, max_attempts=3)
        self.adapter = FakeWorker()
        validate(self.cfg)

    def tick(self):
        journal = Ledger(self.root, self.cfg)
        tick(self.cfg, journal, self.adapter, self.permit)
        return journal.state['jobs']

    def test_lost_receipt_queries_restart_then_dependents(self):
        self.adapter.drop = True
        jobs = self.tick()
        self.assertEqual((jobs['a']['state'], jobs['b']['state']), ('SUBMITTING','QUEUED'))
        self.assertNotIn('c', jobs)
        self.adapter.recover = False
        self.assertEqual(self.tick()['a']['state'], 'UNKNOWN')
        self.adapter.recover = True
        self.adapter.query_error = True
        self.assertEqual(self.tick()['a']['task_id'], 'task-1')
        self.assertEqual(len(self.adapter.jobs), 2)
        self.adapter.query_error = False
        self.adapter.finish('task-2')
        self.assertNotIn('c', self.tick())
        self.adapter.finish('task-1')
        self.assertEqual(self.tick()['c']['task_id'], 'task-3')
        self.adapter.finish('task-3')
        self.tick()
        self.assertEqual(summarize(self.cfg, Ledger(self.root, self.cfg))['status'], 'COMPLETE')
        self.tick()
        self.assertEqual(len(self.adapter.jobs), 3)

    def test_saved_receipt_recovered_without_lookup(self):
        self.adapter.drop = True
        job = self.tick()['a']
        self.adapter.recover = False
        atomic_json(self.root / job['run_id'] / 'submit.json', dict(task_id='task-1'))
        self.assertEqual(self.tick()['a']['task_id'], 'task-1')
        self.assertEqual(len(self.adapter.jobs), 2)

    def test_cancel_release_and_validation_fail_closed(self):
        self.tick()
        self.adapter.finish('task-1', 'CANCELLED', released=False)
        self.adapter.finish('task-2')
        self.adapter.valid = False
        result = self.tick()
        self.assertEqual([result[k]['state'] for k in ('a','b')], ['CLEANUP_UNCONFIRMED','INVALID'])
        self.adapter.finish('task-1', 'CANCELLED')
        self.assertEqual(self.tick()['a']['state'], 'CANCELLED')
        self.assertEqual(len(self.adapter.jobs), 2)

    def test_terminal_failure_with_delayed_cleanup_keeps_observing_same_task(self):
        self.cfg['steps'] = self.cfg['steps'][:1]
        self.permit['max_attempts'] = 1
        old = self.tick()['a']
        self.adapter.states[old['task_id']] = dict(state='FAILED', resources_released=False,
                                                   returncode=1, timed_out=False)
        self.assertEqual(self.tick()['a']['state'], 'CLEANUP_UNCONFIRMED')
        self.assertEqual(summarize(self.cfg, Ledger(self.root,self.cfg))['status'], 'ACTIVE')
        self.adapter.states[old['task_id']]['resources_released'] = True
        new = self.tick()['a']
        self.assertEqual((new['state'],new['task_id'],new['run_id']), ('INVALID',old['task_id'],old['run_id']))
        self.assertEqual(summarize(self.cfg, Ledger(self.root,self.cfg))['status'], 'BLOCKED')
        self.assertEqual(len(self.adapter.jobs), 1)

    def test_bounded_retry_uses_new_id_only_after_proven_release(self):
        self.tick()
        failure = dict(state='FAILED', resources_released=False, retry_class='verified_transient', fingerprint='transient-x')
        self.adapter.states['task-1'] = failure
        self.assertEqual(self.tick()['a']['state'], 'CLEANUP_UNCONFIRMED')
        failure['resources_released'] = True
        old = self.tick()['a']
        self.assertEqual(old['state'], 'RETRY_WAIT')
        with patch('long_agent.campaign.time.time', return_value=time.time()+140):
            new = self.tick()['a']
        self.assertEqual(new['attempt'], 2)
        self.assertNotEqual(new['run_id'], old['run_id'])
        self.adapter.states[new['task_id']] = failure
        self.assertEqual(self.tick()['a']['state'], 'INVALID')
        self.assertEqual(len(self.adapter.jobs), 3)

    def test_lock_and_no_remote_authorization(self):
        path = self.root / 'controller.lock'
        with exclusive(path):
            with self.assertRaises(OSError):
                with exclusive(path):
                    self.fail('two controllers hold the same lock')
        with exclusive(path):
            pass
        with self.assertRaisesRegex(ValueError, 'authorization|denied'):
            check_live_permit(self.cfg)

    def test_g4_not_submitted_before_awaited_proof(self):
        self.cfg['steps'][0]['phase'] = 'G4'
        result = self.tick()
        self.assertEqual(result['a']['state'], 'BLOCKED')
        self.assertEqual(len(self.adapter.jobs),1)
        cfg = dict(protocol_id='long-agent-v1', system='DistServe', seed=20261228,
                   test_only=False, config_id='C1', backend_kind='ascend', run_authorized=False)
        with self.assertRaisesRegex(ValueError, 'authorization'):
            check_input(cfg, 'G4', 'test')
