import json
import tempfile
import unittest
from pathlib import Path

from long_agent.dataset import ValidationError
from long_agent.npu_g1 import CASES
from long_agent.verify_numerics import verify_g1, verify_kernels


class NumericsEvidence(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.task = 'a1b2c3d4a5b6'

    def dump(self, file, data):
        (self.root/file).write_text(''.join(json.dumps(i)+'\n' for i in data),encoding='utf-8')

    def test_probe_rejects_nan_or_wrong_worker_mapping(self):
        common = dict(worker_task_id=self.task, assigned_npu_ids=[3], status='PASS')
        cases = [dict(**common,check='device',dtype='torch.bfloat16',name='Ascend910B'),
                 dict(**common,check='packed_p_attention',members=[17,16],max_abs=.002),
                 dict(**common,check='paged_d_attention',kv_lengths=[17,16],cache_layout=[5,8,16,128],cache_format='BnNBsD',max_abs=.003)]
        (self.root/'PASS').write_text(self.task+'\n',encoding='ascii')
        self.dump('checks.jsonl',cases)
        self.assertEqual(verify_kernels(self.root,self.task,[3])['errors']['packed_p_attention'],.002)
        with self.assertRaises(ValidationError):
            verify_kernels(self.root,self.task,[4])
        cases[2]['cache_layout'] = [5,16,8,128]
        self.dump('checks.jsonl',cases)
        with self.assertRaises(ValidationError):
            verify_kernels(self.root,self.task,[3])
        cases[2]['cache_layout'] = [5,8,16,128]
        cases[1]['max_abs']=float('nan')
        self.dump('checks.jsonl',cases)
        with self.assertRaises(ValidationError):
            verify_kernels(self.root,self.task,[3])

    def test_g1_checks_exact_steps_pages_and_topk(self):
        ranks = dict(ids=[1,2,3],scores=[12.,11.,10.])
        cases = [dict(check='allocation',status='STARTED'),
                 *[dict(check='model_loaded',status='PASS',device=i,layers=48) for i in range(2)],
                 dict(check='before_inference',status='STARTED',cases=CASES)]
        for length,budget in CASES:
            pages=(length+15)//16
            if budget > 1:
                cases.append(dict(check='actual_kv_sample',status='PASS',case=length,max_out=budget,
                                  src_pages=list(range(8,pages+8)),dst_pages=list(range(1015,1015-pages,-1)),
                                  bytes=pages*3145728,sampled_positions=[0,length-1],dtype='torch.bfloat16',
                                  shape=[4,48,8,128],sample_sha256='a'*64))
            for i in range(budget):
                cases.append(dict(check='no_cache_greedy_step',status='PASS',case=length,step=i,total_input=length+i,
                                  ref_id=1,split_id=1,ref=ranks,split=ranks))
        cases.append(dict(check='all',status='PASS',cases=CASES))
        data=[dict(**r,task_id=self.task,run_id='run',physical_ids=[3,4],elapsed_ns=i) for i,r in enumerate(cases)]
        self.dump('g1-correctness.jsonl',data)
        self.assertEqual(verify_g1(self.root,self.task,[3,4],'run')['compared_steps'],26)
        data[-2]['split_id']=2
        self.dump('g1-correctness.jsonl',data)
        with self.assertRaises(ValidationError):
            verify_g1(self.root,self.task,[3,4],'run')
