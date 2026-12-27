"""Pure CPU checks of Ascend metadata and safe deployment commands."""
import asyncio
import os
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from long_agent import npu_g1, npu_ops_probe, npu_runtime
from long_agent.npu_qwen import prepare
from long_agent.neubox import NeuBox


class AscendMetadata(unittest.TestCase):
    def test_actual_sequence_offsets_and_noncontiguous_pages(self):
        p=prepare([[42]*17,[7]*15],[0,0],[[3,1],[2]],prefill=True,num_pages=8)
        self.assertEqual(p.endpoints,[17,32])
        self.assertEqual(p.positions,list(range(17))+list(range(15)))
        self.assertEqual(p.slots,list(range(48,64))+[16]+list(range(32,47)))
        d=prepare([[10],[11]],[16,15],[[3,1],[2]],prefill=False,num_pages=8)
        self.assertEqual((d.lengths,d.slots),([17,16],[16,47]))

    def test_malformed_layout_cannot_access_unowned_pages(self):
        for inputs,offsets,pages in [([[42]*17],[0],[[3]]), ([[42],[43]],[0,0],[[3],[3]]),
                                    ([[42]],[0],[[-1]]), ([[152064]],[0],[[0]])]:
            with self.subTest(offsets=offsets,pages=pages), self.assertRaises(ValueError):
                prepare(inputs,offsets,pages,prefill=True,num_pages=8)

    def test_card_binding_requires_actual_owned_mapping(self):
        args=dict(task_id='12aa',user_id='owner',kind='task',status='running',device_num=1,
                  devices=['234:4'],command_argv=['probe','DS-fixture'])
        device=dict(device='234:4',npu_id=6,mapping_certain=True,identity_ambiguous=False)
        with patch('long_agent.npu_ops_probe.getpass.getuser',return_value='owner'), patch.dict(os.environ,{},clear=True):
            with patch('long_agent.npu_ops_probe.cli',side_effect=[{'queue':[args]},{'devices':[device]}]):
                self.assertEqual(npu_ops_probe.bind('DS-fixture',1),('12aa',[6]))
                self.assertEqual(os.environ['ASCEND_RT_VISIBLE_DEVICES'],'6')
            with patch('long_agent.npu_ops_probe.cli',side_effect=[{'queue':[dict(args,user_id='other')]}]):
                with self.assertRaises(RuntimeError): npu_ops_probe.bind('DS-fixture',1)
            with patch('long_agent.npu_ops_probe.cli',side_effect=[{'queue':[args]},{'devices':[dict(device,npu_id=5)]}]):
                with self.assertRaises(RuntimeError): npu_ops_probe.bind('DS-fixture',1)

    @staticmethod
    def parent_allocation():
        labels = [f'234:{i}' for i in range(8)]
        ids = [11, 4, 7, 2, 13, 1, 8, 6]
        devices = [dict(device=label, npu_id=npu_id, mapping_certain=True, identity_ambiguous=False)
                   for label, npu_id in zip(labels, ids)]
        task = dict(status='running', user_id='owner', kind='task', mode='argv', task_id='0123456789ab',
                    command_argv=['/usr/bin/env', '--chdir=/campaign', '--', 'bundle', 'Parent.Run-1'],
                    device_num=8, devices=labels)
        return task, devices, sorted(ids)

    def test_bundled_binding_narrows_full_parent_masks_in_child(self):
        task, devices, ids = self.parent_allocation()
        full = ','.join(map(str, reversed(ids)))
        keys = ('ASCEND_RT_VISIBLE_DEVICES', 'ASCEND_VISIBLE_DEVICES')
        for count in (1, 2, 8):
            with self.subTest(count=count), patch.dict(os.environ, dict.fromkeys(keys, full), clear=True), \
                 patch.object(npu_ops_probe.getpass, 'getuser', return_value='owner'), \
                 patch.object(npu_ops_probe, 'cli', side_effect=[{'queue': [task]}, {'devices': devices}]) as cli:
                result = npu_ops_probe.bind('Child.Phase', count, allocation_run_id='Parent.Run-1')
                self.assertEqual(result, (task['task_id'], ids[:count]))
                cli.assert_any_call('tasks', '--all', '-u', 'owner', '--command', re.escape('Parent.Run-1'))
                self.assertEqual(tuple(os.environ[k] for k in keys), (','.join(map(str, ids[:count])),)*2)

    def test_bundled_binding_accepts_exact_preselected_or_unset_mask(self):
        task, devices, ids = self.parent_allocation()
        for mask in ({}, {'ASCEND_RT_VISIBLE_DEVICES': '2,1'}, {'ASCEND_VISIBLE_DEVICES': '2,1'}):
            with self.subTest(mask=mask), patch.dict(os.environ, mask, clear=True), \
                 patch.object(npu_ops_probe.getpass, 'getuser', return_value='owner'), \
                 patch.object(npu_ops_probe, 'cli', side_effect=[{'queue': [task]}, {'devices': devices}]):
                self.assertEqual(npu_ops_probe.bind('child', 2, allocation_run_id='Parent.Run-1'),
                                 (task['task_id'], ids[:2]))
                self.assertEqual(os.environ['ASCEND_RT_VISIBLE_DEVICES'], '1,2')
                self.assertEqual(os.environ.get('ASCEND_VISIBLE_DEVICES'), '1,2' if 'ASCEND_VISIBLE_DEVICES' in mask else None)

    def test_bundled_binding_proves_unique_own_running_exact_argv_task(self):
        task, _, _ = self.parent_allocation()
        invalid = [[], [dict(task, user_id='other')], [dict(task, status='queued')],
                   [dict(task, kind='sandbox')], [dict(task, mode='shell')],
                   [dict(task, command_argv='bundle Parent.Run-1')],
                   [dict(task, command_argv=['bundle', 'prefix-Parent.Run-1'])],
                   [dict(task, command_argv=['bundle', 'child'])],
                   [task, dict(task, task_id='second')],
                   [dict(task, device_num=2, devices=task['devices'][:2])],
                   [dict(task, devices=task['devices'][:-1]+task['devices'][:1])]]
        for rows in invalid:
            with self.subTest(rows=rows), patch.dict(os.environ, {}, clear=True), \
                 patch.object(npu_ops_probe.getpass, 'getuser', return_value='owner'), \
                 patch.object(npu_ops_probe, 'cli', return_value={'queue': rows}) as cli:
                with self.assertRaises(RuntimeError):
                    npu_ops_probe.bind('child', 2, allocation_run_id='Parent.Run-1')
                self.assertEqual(cli.call_count, 1)
                self.assertNotIn('ASCEND_RT_VISIBLE_DEVICES', os.environ)

    def test_bundled_binding_validates_mapping_of_all_eight_even_for_one_child_device(self):
        task, devices, _ = self.parent_allocation()
        invalid = [devices[:-1], devices+[devices[-1]],
                   devices[:-1]+[dict(devices[-1], mapping_certain=False)],
                   devices[:-1]+[dict(devices[-1], identity_ambiguous=True)],
                   devices[:-1]+[dict(devices[-1], npu_id=devices[0]['npu_id'])],
                   devices[:-1]+[dict(devices[-1], npu_id=-1)]]
        for inventory in invalid:
            with self.subTest(last_row=inventory[-1]), patch.dict(os.environ, {}, clear=True), \
                 patch.object(npu_ops_probe.getpass, 'getuser', return_value='owner'), \
                 patch.object(npu_ops_probe, 'cli', side_effect=[{'queue': [task]}, {'devices': inventory}]):
                with self.assertRaisesRegex(RuntimeError, 'unique physical NPU mapping'):
                    npu_ops_probe.bind('child', 1, allocation_run_id='Parent.Run-1')
                self.assertNotIn('ASCEND_RT_VISIBLE_DEVICES', os.environ)

    def test_bundled_binding_never_widens_or_mutates_bad_inherited_masks(self):
        task, devices, ids = self.parent_allocation()
        rt = ','.join(map(str, ids))
        for mask in ('', '1', '1,2,2', '1,13', '1,99', '1, 2', rt + ',99'):
            env = {'ASCEND_RT_VISIBLE_DEVICES': rt, 'ASCEND_VISIBLE_DEVICES': mask}
            with self.subTest(mask=mask), patch.dict(os.environ, env, clear=True), \
                 patch.object(npu_ops_probe.getpass, 'getuser', return_value='owner'), \
                 patch.object(npu_ops_probe, 'cli', side_effect=[{'queue': [task]}, {'devices': devices}]):
                with self.assertRaisesRegex(RuntimeError, 'ASCEND_VISIBLE_DEVICES'):
                    npu_ops_probe.bind('child', 2, allocation_run_id='Parent.Run-1')
                self.assertEqual(dict(os.environ), env)

    def test_invalid_ids_and_bundle_count_fail_before_worker_lookup(self):
        cases = [('--all', 1, None), ('child', 1, '..'), ('child', 1, 'Parent.*'),
                 ('child', 1, 'x\n'), ('child/phase', 1, 'Parent.Run-1'), ('child', 1, ''),
                 ('child', 1, 123), ('child', 3, 'Parent.Run-1'), ('child', True, 'Parent.Run-1')]
        with patch.object(npu_ops_probe, 'cli') as cli:
            for run_id, count, parent in cases:
                with self.subTest(run_id=run_id, count=count, parent=parent), self.assertRaises(ValueError):
                    npu_ops_probe.bind(run_id, count, allocation_run_id=parent)
            cli.assert_not_called()

    def test_bundled_binding_fails_before_lookup_if_torch_already_imported(self):
        for name in ('torch', 'torch_npu'):
            with self.subTest(name=name), patch.dict(sys.modules, {name: SimpleNamespace()}), \
                 patch.object(npu_ops_probe, 'cli') as cli:
                with self.assertRaisesRegex(RuntimeError, 'before importing Torch'):
                    npu_ops_probe.bind('child', 1, allocation_run_id='Parent.Run-1')
                cli.assert_not_called()

    def test_numerical_clis_bind_parent_before_torch_and_check_visible_count(self):
        task, devices, ids = self.parent_allocation()
        full = ','.join(map(str, ids))
        real_import = __import__
        torch = SimpleNamespace(npu=SimpleNamespace(device_count=lambda: 8), set_num_threads=lambda n: None)
        for cli_module, args, count, error in (
            (npu_ops_probe, ['child', 'out'], 1, 'toolkit did not expose'),
            (npu_g1, ['child', 'model', 'out'], 2, 'not visible as distinct logical devices'),
        ):
            argv = ['program', *args, '--allocation-run-id', 'Parent.Run-1']
            observed = []

            def fake_import(name, *args, **kwargs):
                if name in ('torch', 'torch_npu'):
                    observed.append((name, os.environ['ASCEND_RT_VISIBLE_DEVICES']))
                    return torch if name == 'torch' else SimpleNamespace()
                return real_import(name, *args, **kwargs)

            with self.subTest(count=count), patch.object(sys, 'argv', argv), \
                 patch.dict(os.environ, {'ASCEND_RT_VISIBLE_DEVICES': full}, clear=True), \
                 patch.object(Path, 'exists', return_value=False), patch.object(Path, 'mkdir'), \
                 patch.object(npu_ops_probe.getpass, 'getuser', return_value='owner'), \
                 patch.object(npu_ops_probe, 'cli', side_effect=[{'queue': [task]}, {'devices': devices}]) as cli, \
                 patch('builtins.__import__', side_effect=fake_import):
                with self.assertRaisesRegex(RuntimeError, error):
                    cli_module.main()
                cli.assert_any_call('tasks', '--all', '-u', 'owner', '--command', re.escape('Parent.Run-1'))
                expected = ','.join(map(str, ids[:count]))
                self.assertEqual(observed, [('torch', expected), ('torch_npu', expected)])

    def test_replay_factory_forwards_optional_parent_and_checks_torch_visibility(self):
        cfg = dict(backend_kind='ascend', test_only=False, model_root='model', weight_audit='audit.json',
                   weight_audit_sha256='audit-hash', model_sha256='model-hash', _runtime_run_id='child')
        audit = dict(status='LOCAL_WEIGHTS_HASHED', fingerprint='model-hash', assets={})
        torch = SimpleNamespace(npu=SimpleNamespace(device_count=lambda: 2))

        async def start(config):
            async with npu_runtime.factory(config, Path('out')):
                self.fail('replay must not start with the wrong visibility count')

        for options in ({}, {'allocation_run_id': 'Parent.Run-1'}):
            with self.subTest(options=options), patch.dict(os.environ), \
                 patch.dict(sys.modules, {'torch': torch, 'torch_npu': SimpleNamespace()}), \
                 patch.object(npu_runtime, 'sha256_file', return_value='audit-hash'), \
                 patch.object(npu_runtime, 'load_json', return_value=audit), \
                 patch.object(npu_runtime, 'bind', return_value=('task', list(range(8)))) as bind:
                with self.assertRaisesRegex(ValueError, 'did not honor the NeuBox eight-device mapping'):
                    asyncio.run(start(dict(cfg, **options)))
                bind.assert_called_once_with('child', 8, allocation_run_id=options.get('allocation_run_id'))

    def test_neubox_observed_missing_workdir_requires_bound_argv(self):
        n=object.__new__(NeuBox)
        n.owner='my-user'
        cwd='/tmp/owner/campaign'
        argv=['/usr/bin/env','--chdir='+cwd,'--','/bin/bash','probe','RID-A']
        intent=dict(run_id='RID-A',epoch_s=420,workdir=cwd,argv=argv)
        cand=dict(kind='task',mode='argv',user_id=n.owner,task_id='aaa')
        result=dict(cand,command_argv=argv,target={'type':'host'},created_at=421)
        with patch.object(n,'command',side_effect=[dict(queue=[cand]),result]):
            self.assertEqual(n.lookup(intent),['aaa'])
        argv=['/bin/bash','probe','RID-A']
        with patch.object(n,'command',side_effect=[dict(queue=[cand]),dict(result,command_argv=argv)]):
            self.assertEqual(n.lookup(dict(intent,argv=argv)),[])
