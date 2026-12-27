import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from long_agent.artifacts import atomic_json
from long_agent.bundle import PHASES, _worker_deadline, fingerprint, validate, wait_for_business
from long_agent.campaign import validate as validate_campaign
from long_agent.dataset import ValidationError


def manifest():
    cfg = dict(protocol_id='long-agent-v1',system='DistServe',config_id='C1',seed=20261228,
               backend_kind='ascend',test_only=False,factory='long_agent.npu_runtime:factory',run_authorized=True,
               mode='integrated',code_sha256='a'*40,phase_cap_s={k:60 for k in PHASES},
               max_worker_timeout_s=1800,early_stage_limit_s=120,business_no_progress_s=45,dataset_root='D:/data' if __import__('os').name=='nt' else '/data',
               model_root='D:/model' if __import__('os').name=='nt' else '/model',weight_audit='D:/model.json' if __import__('os').name=='nt' else '/model.json')
    cfg['environment_manifest']=cfg['weight_audit']
    cfg.update({k:'b'*64 for k in ('data_sha256','sample_sha256','model_sha256','weight_audit_sha256','environment_sha256')})
    cfg['frozen_fingerprint'] = fingerprint(cfg)
    return cfg


class Bundle(unittest.TestCase):
    def test_pins_fingerprints_and_phase_caps(self):
        cfg=manifest()
        validate(cfg,'DS-bundle')
        cfg['max_worker_timeout_s']=200
        with self.assertRaisesRegex(ValidationError,'cleanup'):
            validate(cfg,'DS-bundle')
        cfg=manifest()
        cfg['data_sha256']='c'*64
        with self.assertRaisesRegex(ValidationError,'fingerprint'):
            validate(cfg,'DS-bundle')

    def test_uses_effective_hard_deadline_and_fails_if_clamped(self):
        cfg=manifest()
        task=dict(status='running',command_argv=['bin','DS-bundle'],device_num=8,devices=list(range(8)),
                  timeout_seconds=1700,effective_timeout_seconds=500,execution_started_at=100,deadline_at=590)
        self.assertEqual(_worker_deadline(task,'DS-bundle',cfg,wall=lambda:101,mono=lambda:20),(590,509))
        task['deadline_at']=400
        with self.assertRaisesRegex(ValidationError,'cannot fit'):
            _worker_deadline(task,'DS-bundle',cfg,wall=lambda:101,mono=lambda:20)

    def test_controller_declared_bundle_cannot_hide_separate_npu_task(self):
        cfg=dict(batch='A',system='DistServe',campaign_id='case',allocation_mode='single-eight-card-bundle')
        root=manifest()['dataset_root']
        cfg['steps']=[dict(logical_id='one',needs=[],phase='bundle-A',devices=8,timeout_s=900,cpu_cores=8,mem_gib=32,
                           cwd=root,output_root=root,argv=['bin','{run_id}'])]
        validate_campaign(cfg)
        cfg['steps'].append(dict(cfg['steps'][0],logical_id='two',phase='G1',devices=2))
        with self.assertRaisesRegex(ValueError,'exactly one'):
            validate_campaign(cfg)

    def test_heartbeat_without_business_counts_does_not_mask_stall(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            child = Mock(returncode=None)
            child.poll.return_value=None
            state = dict(run_id='RID',stage='measuring',done=0,tokens=0,monotonic_ns=0)
            atomic_json(root/'heartbeat.json',state)
            def sleep(_):
                state['monotonic_ns']+=1
                atomic_json(root/'heartbeat.json',state)
            with self.assertRaisesRegex(TimeoutError,'business progress'):
                wait_for_business(child,root,'RID',100,3,mono=lambda:state['monotonic_ns'],sleep=sleep)
