import unittest

from long_agent.neubox import NeuBox


class MockNeuBox(NeuBox):
    def __init__(self):
        self.owner = 'a-owner'
        self.detail = dict(task_id='a-task', user_id=self.owner, status='completed',
                           started_at=100, finished_at=160, device_num=1, devices=['234:0'],
                           result=dict(returncode=0, timed_out=False, error=None))
        self.sandboxes = []
        self.card = dict(device='234:0', reservations_known=True, reservations=[])
        self.snapshot_at = 161

    def command(self, key, *args):
        return dict(tasks=dict(self.detail), result=dict(self.detail), list=dict(sandboxes=self.sandboxes),
                    devices=dict(available=True, collected_at=self.snapshot_at, devices=[self.card]))[key]


class TestSiteVerification(unittest.TestCase):
    def test_clean_exit_with_live_lease_is_not_release(self):
        cli = MockNeuBox()
        cli.card['reservations'] = [dict(task_id='a-task')]
        self.assertFalse(cli.observe('a-task')['resources_released'])
        cli.card['reservations'] = [dict(task_id='other-task')]
        self.assertTrue(cli.observe('a-task')['resources_released'])

    def test_stale_or_unknown_inventory_rejects_release(self):
        cli = MockNeuBox()
        cli.snapshot_at = 159
        self.assertFalse(cli.observe('a-task')['resources_released'])
        cli.snapshot_at = 161
        cli.card['reservations_known'] = False
        self.assertFalse(cli.observe('a-task')['resources_released'])

    def test_own_sandbox_correlates_even_if_result_did_not_name_it(self):
        cli = MockNeuBox()
        cli.sandboxes = [dict(owner='a-owner', name='leftover', created_at=101, devices=['234:0'])]
        self.assertFalse(cli.observe('a-task')['resources_released'])
        cli.sandboxes[0]['owner'] = 'someone-else'
        self.assertTrue(cli.observe('a-task')['resources_released'])

    def test_queued_is_not_release_or_failure(self):
        cli = MockNeuBox()
        cli.detail['status'] = 'queued'
        cli.detail['devices'] = []
        self.assertEqual(cli.observe('a-task'), dict(state='QUEUED', devices=[]))
