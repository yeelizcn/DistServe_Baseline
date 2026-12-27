"""Pure CPU checks of Ascend metadata and safe deployment commands."""
import os
import unittest
from unittest.mock import patch

from long_agent import npu_ops_probe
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
