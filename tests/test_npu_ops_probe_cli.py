"""Run the whole kernel CLI as a CPU fixture; never claim NPU validity."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from long_agent import npu_ops_probe
from long_agent.verify_numerics import verify_kernels


class KernelEntrypoint(unittest.TestCase):
    task = 'fixture-worker'

    def invoke(self, out, *, corrupt=False):
        import torch
        original_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, original_threads)

        class CPUView:
            def __getattr__(self, k):
                return getattr(torch, k)

            def device(self, name):
                if name != 'npu:0':
                    raise AssertionError(f'unexpected probe device {name}')
                return torch.device('cpu')

            npu = SimpleNamespace(device_count=lambda:1,set_device=lambda logical:None,
                                  synchronize=lambda:None,get_device_name=lambda logical:'Ascend910B3 fixture')

        def dense(q, k, v, *, causal):
            q = q.float().transpose(0,1).unsqueeze(0)
            k = k.float().transpose(0,1).repeat_interleave(5,dim=0).unsqueeze(0)
            v = v.float().transpose(0,1).repeat_interleave(5,dim=0).unsqueeze(0)
            return torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=causal)[0].transpose(0,1)

        def packed(q,k,v,heads,layout,**kw):
            self.assertEqual((heads,layout),(40,'TND'))
            self.assertEqual(kw['actual_seq_qlen'],[17,33])
            self.assertEqual(kw['actual_seq_kvlen'],[17,33])
            return torch.cat([dense(q[a:b],k[a:b],v[a:b],causal=True) for a,b in ((0,17),(17,33))]),

        def paged(q,k,v,**kw):
            self.assertEqual(kw['input_layout'],'BSH')
            self.assertEqual(tuple(k.shape), (5,8,16,128))
            self.assertEqual(tuple(v.shape), (5,8,16,128))
            self.assertEqual(kw['block_table'].tolist(), [[3,1],[4,0]])
            out = []
            for ix,(blocks,length) in enumerate(zip(kw['block_table'].tolist(),kw['actual_seq_lengths_kv'])):
                def unpack(t):
                    return t[blocks].transpose(1,2).reshape(-1,8,128)[:length]
                out.append(dense(q[ix].reshape(1,40,128),unpack(k),unpack(v),causal=False))
            result = torch.cat(out).reshape(2,1,-1)
            return (result + .25 if corrupt else result),

        ops = SimpleNamespace(npu_fusion_attention=packed,npu_fused_infer_attention_score=paged)
        argv = ['probe', 'fixture-kernels', str(out), '--allocation-run-id', 'fixture-allocation']
        with (patch.object(sys,'argv',argv), patch.dict(sys.modules,{'torch':CPUView(),'torch_npu':ops}),
              patch.object(npu_ops_probe,'bind',return_value=(self.task,[0])) as bind,
              contextlib.redirect_stdout(io.StringIO())):
            try:
                npu_ops_probe.main()
            finally:
                bind.assert_called_once_with('fixture-kernels',1,allocation_run_id='fixture-allocation')

    def test_whole_entrypoint_writes_three_records_and_final_marker(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'output'
            self.invoke(path)
            data = [json.loads(s) for s in (path/'checks.jsonl').read_text().splitlines()]
            self.assertEqual([r['check'] for r in data], ['device','packed_p_attention','paged_d_attention'])
            self.assertEqual((path/'PASS').read_text().strip(),self.task)
            self.assertEqual(verify_kernels(path,self.task,[0])['errors'],
                             dict(packed_p_attention=0.0,paged_d_attention=0.0))

    def test_bad_decode_cannot_write_final_marker(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'output'
            with self.assertRaisesRegex(RuntimeError,'paged attention max absolute error'):
                self.invoke(path,corrupt=True)
            self.assertFalse((path/'PASS').exists())
            self.assertEqual(len((path/'checks.jsonl').read_text().splitlines()),2)


if __name__ == '__main__':
    unittest.main()
