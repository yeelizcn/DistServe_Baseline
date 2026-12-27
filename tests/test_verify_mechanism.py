import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from long_agent.artifacts import json_line
from long_agent.dataset import ValidationError
from long_agent.verify_mechanism import PAGE_BYTES, verify_mechanism


class MechanismEvidence(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)
        self.physical=list(range(8))
        self.dataset=SimpleNamespace(sessions={'S':[SimpleNamespace(request_id='r',budget=2,token_ids=[7]*16)]})
        self.events=[dict(event='submit',request_id='r',engine_request_id=0,d_replica=2,t_ns=101),
                     dict(event='token',request_id='r',t_ns=110,token_id=51),
                     dict(event='token',request_id='r',t_ns=165,token_id=70)]
        self.trace=[dict(event='forward',stage='P',logical_device=1,replica=1,forward_id=1,engine_request_ids=[0],
                         input_lengths=[16],positions=[0],output_token_ids=[51],npu_stream_ms=.000002,t_begin_ns=102,t_done_ns=109),
                    dict(event='migration',engine_request_id=0,from_p=1,to_d=2,src_pages=[0],dst_pages=[55],bytes=PAGE_BYTES,
                         t_begin_ns=111,t_done_ns=151),
                    dict(event='forward',stage='D',logical_device=6,replica=2,forward_id=2,engine_request_ids=[0],
                         input_lengths=[1],positions=[16],output_token_ids=[70],npu_stream_ms=.000002,t_begin_ns=152,t_done_ns=164)]
        self.run=dict(phase='G2-sample',device_map=self.physical,T0_ns=100,end_ns=170,
                      mechanism=dict(trace='mechanism.jsonl',actual_forward_calls={str(i):int(i in (1,6)) for i in self.physical},
                                     work_devices=[1,6],p_to_d_transfers=1,p_to_d_bytes=PAGE_BYTES))
        (self.path/'events.jsonl').write_bytes(b''.join(map(json_line,self.events)))

    def verify(self, trace):
        (self.path/'mechanism.jsonl').write_bytes(b''.join(map(json_line,trace)))
        return verify_mechanism(self.path,self.dataset,self.run)

    def test_sample_verifies_both_stages_on_two_of_eight_assigned(self):
        proof=self.verify(self.trace)
        self.assertEqual(proof['transfer_bytes'],PAGE_BYTES)
        self.assertEqual(proof['work_devices'],[1,6])

    def test_fails_missing_device_time_wrong_kv_or_spliced_outputs(self):
        for idx,field,bad in [(0,'npu_stream_ms',0),(0,'positions',[1]),(1,'bytes',42),
                              (1,'t_done_ns',153),(2,'replica',1),(2,'output_token_ids',[51]),
                              (2,'positions',[15]),(2,'t_done_ns',167)]:
            with self.subTest(idx=idx,field=field):
                trace=copy.deepcopy(self.trace)
                trace[idx][field]=bad
                with self.assertRaises(ValidationError):
                    self.verify(trace)

    def test_sample_cannot_be_relabelled_as_eight_card_test(self):
        self.run['phase']='G2-32'
        with self.assertRaisesRegex(ValidationError,'all eight'):
            self.verify(self.trace)
