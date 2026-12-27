"""Foreground ordered Batch A in one existing eight-card NeuBox assignment.

This task-local entry point never submits, cancels, or extends Worker jobs.
Each subphase has its own immutable identity, hard cap and durable evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import signal
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .artifacts import atomic_json, json_line, load_json, rows_json
from .dataset import PROTOCOL, ValidationError, load_dataset, sha256_file
from .npu_ops_probe import bind, cli
from .supervisor import SAFE_ID, subset
from .verify_numerics import verify_g1, verify_kernels
from .verify_run import verify_run

PHASES = ('kernels','G1','G2-sample','G2-abort','G2-32','G3')
CLEANUP_S = 120
HEX = re.compile(r'[a-f0-9]{64}\Z')


def require(flag, message):
    if not flag:
        raise ValidationError(message)


def fingerprint(config):
    return hashlib.sha256(json_line({k:config[k] for k in (
        'protocol_id','system','config_id','seed','factory','code_sha256','model_sha256',
        'weight_audit_sha256','data_sha256','sample_sha256','environment_sha256',
    )})).hexdigest()


def validate(config, run_id):
    require(SAFE_ID.fullmatch(run_id) and len(run_id) <= 111, 'invalid bundle run ID')
    require(config.get('protocol_id') == PROTOCOL and config.get('system') == 'DistServe' and
            config.get('config_id') == 'C1' and config.get('seed') == 20261228 and
            config.get('backend_kind') == 'ascend' and config.get('test_only') is False and
            config.get('factory') == 'long_agent.npu_runtime:factory' and
            config.get('run_authorized') is True and config.get('mode') in {'integrated','validation-only'},
            'explicit authorized frozen Batch A bundle required')
    require(not ({'deadline_s','allocation_run_id','unattended_gate','unattended_gate_sha256'} & config.keys()), 'dynamic child fields cannot be pre-populated')
    for key in ('dataset_root','model_root','weight_audit','environment_manifest'):
        require(Path(config[key]).is_absolute(), f'absolute {key} path required')
    for key in ('data_sha256','sample_sha256','model_sha256','weight_audit_sha256','environment_sha256'):
        require(isinstance(config.get(key),str) and HEX.fullmatch(config[key]), f'invalid {key}')
    require(re.fullmatch(r'[a-f0-9]{40}',config.get('code_sha256','')), 'exact source commit is required')
    caps = config.get('phase_cap_s',{})
    require(set(caps) == set(PHASES) and all(type(x) is int and x >= 30 for x in caps.values()) and caps['G2-abort'] >= 60,
            'every prerequisite phase needs an explicit finite cap')
    require(type(config.get('max_worker_timeout_s')) is int and
            config['max_worker_timeout_s'] >= sum(caps.values())+CLEANUP_S,
            'bounded request must allow prerequisite phase caps and cleanup')
    require(type(config.get('early_stage_limit_s')) is int and
            caps['kernels']+caps['G1'] <= config['early_stage_limit_s'] <= config['max_worker_timeout_s'],
            'early single/dual participant stages need a separate bounded occupancy limit')
    require(type(config.get('business_no_progress_s')) is int and 10 <= config['business_no_progress_s'] <= 600,
            'explicit measuring-phase business watchdog required')
    require(fingerprint(config) == config.get('frozen_fingerprint'), 'frozen fingerprint mismatch')


def _worker_deadline(task, run_id, config, *, wall=time.time, mono=time.monotonic):
    require(task.get('status') == 'running' and run_id in task.get('command_argv',()) and
            task.get('device_num') == len(task.get('devices',())) == 8, 'running eight-card allocation not confirmed')
    requested, effective = task.get('timeout_seconds'),task.get('effective_timeout_seconds')
    started = task.get('execution_started_at')
    for x in (requested,effective,started):
        require(type(x) in (int,float) and math.isfinite(x) and x > 0, 'Worker effective deadline unknown')
    require(effective <= requested <= config['max_worker_timeout_s'], 'Worker request exceeds bound')
    end = started+effective
    explicit = task.get('deadline_at')
    if explicit is not None:
        require(type(explicit) in (int,float) and math.isfinite(explicit) and explicit > started,
                'ambiguous Worker hard deadline')
        end = min(end,explicit)
    remaining = end-wall()
    require(remaining >= sum(config['phase_cap_s'].values())+CLEANUP_S,
            'effective Worker deadline cannot fit declared prerequisite stage limits and cleanup')
    return end, mono()+remaining


def require_unattended(config):
    """No made-up PASS marker: admissible evidence must cover all U cases."""
    path = Path(config.get('unattended_gate','-'))
    require(path.is_absolute() and path.is_file() and sha256_file(path) == config.get('unattended_gate_sha256'),
            'matched unattended evidence not available; G4 blocked')
    proof = load_json(path)
    require(proof.get('status') == 'PASS' and proof.get('frozen_fingerprint') == config.get('frozen_fingerprint') and
            proof.get('allocation_mode') == 'single-eight-card-bundle', 'unmatched unattended release; G4 blocked')
    cases = proof.get('cases',[])
    require(isinstance(cases,list) and len(cases) == 6 and {r.get('id') for r in cases} == {f'U{i}' for i in range(1,7)},
            'all U1–U6 must be documented; G4 blocked')
    for case in cases:
        evidence = path.parent/case.get('evidence','-')
        require(case.get('status') == 'PASS' and case.get('site_tested') is True and evidence.is_file() and
                evidence.resolve().is_relative_to(path.parent.resolve()) and sha256_file(evidence) == case.get('sha256'),
                f"missing site evidence for {case.get('id')}; G4 blocked")
    return config['unattended_gate_sha256']


def read_unattended_precheck(config):
    """Read pre-reviewed U evidence. The real abort is still required in this allocation."""
    path = Path(config.get('unattended_precheck','-'))
    require(path.is_absolute() and path.is_file() and sha256_file(path) == config.get('unattended_precheck_sha256'),
            'pinned unattended precheck not available')
    report = load_json(path)
    require(report.get('status') == 'PRECHECK_VERIFIED' and report.get('frozen_fingerprint') == config['frozen_fingerprint'] and
            report.get('allocation_mode') == 'single-eight-card-bundle', 'unattended precheck fingerprint/scope mismatch')
    cases = report.get('cases',[])
    require(isinstance(cases,list) and len(cases) == 6 and {r.get('id') for r in cases} == {f'U{i}' for i in range(1,7)},
            'unattended precheck U case index incomplete')
    out = []
    for case in cases:
        live_abort = case['id'] in {'U4','U5'}
        evidence = (path.parent/case.get('evidence','-')).resolve()
        require(case.get('status') == ('PENDING_REAL_CHILD_CLEANUP' if live_abort else 'PASS') and
                (live_abort or case.get('site_tested') is True) and
                evidence.is_relative_to(path.parent.resolve()) and evidence.is_file() and
                sha256_file(evidence) == case.get('sha256'), 'unattended precheck case is incomplete or drifted')
        out.append((case,evidence))
    return out


def materialize_unattended(config, output):
    # This file is finalized only after the actual in-allocation GPU child cleanup
    # and the successful successor replay. Fixture/zero-card data alone cannot mint it.
    proof = load_json(output/'G2-abort'/'verification.json')
    successor = load_json(output/'G2-32'/'verification.json')
    abort = proof.get('summary',{})
    require(proof.get('status') == successor.get('status') == 'IN_ALLOCATION_PASS' and
            abort.get('state') == 'ABORT_CONFIRMED' and abort.get('child_cleaned') is True and
            abort.get('npu_contexts_cleaned') is True and abort.get('child_returncode') == -int(signal.SIGKILL) and
            sha256_file(output/'G2-abort'/'abort-intent.json') == abort.get('witness_sha256'),
            'actual assigned-device abort, cleanup and subsequent replay not confirmed')
    cases = read_unattended_precheck(config)
    gate_root = output/'unattended'
    gate_root.mkdir(exist_ok=False)
    final = []
    for case,source in cases:
        ident = case['id']
        raw = gate_root/f'{ident}-precheck.json'
        shutil.copyfile(source,raw)
        require(sha256_file(raw) == case['sha256'], 'U evidence changed while being copied')
        row = dict(id=ident,precheck_evidence=raw.name,precheck_sha256=case['sha256'],site_tested=True,status='PASS')
        if ident in {'U4','U5'}:
            row['real_own_child_abort'] = abort
            row['real_successor_run_id'] = successor['run_id']
        atomic_json(gate_root/f'{ident}.json',row)
        final.append(dict(id=ident,site_tested=True,status='PASS',evidence=f'{ident}.json',
                          sha256=sha256_file(gate_root/f'{ident}.json')))
    path = gate_root/'gate.json'
    atomic_json(path,dict(status='PASS',cases=final,frozen_fingerprint=config['frozen_fingerprint'],
                allocation_mode='single-eight-card-bundle'))
    return dict(unattended_gate=str(path),unattended_gate_sha256=sha256_file(path))


def formal_limit(config, pilot_run, pilot_setup_wall, sample32, data):
    def units(d):
        return (sum(len(x.token_ids) for calls in d.sessions.values() for x in calls),
                sum(x.budget-1 for calls in d.sessions.values() for x in calls),len(d.sessions))
    base,pilot = units(data),units(subset(data,64))
    require(all(x > 0 for x in pilot), 'pilot did not cover both model stages')
    scale = max(a/b for a,b in zip(base,pilot))
    estimate = pilot_run['JCT_s']*scale+pilot_setup_wall+sample32['JCT_s']+CLEANUP_S
    return dict(demand_scale=scale, estimated_s=estimate, per_full_cap_s=math.ceil(1.3*estimate),
                dataset_units=base, pilot_units=pilot)


def group_live(pid):
    try:
        os.killpg(pid,0)
        return True
    except ProcessLookupError:
        return False


def stop_own_group(child):
    """Use only the known new session's PGID, including descendants after entry exit."""
    try:
        os.killpg(child.pid,signal.SIGTERM)
    except ProcessLookupError:
        return
    until = time.monotonic()+8
    while group_live(child.pid) and time.monotonic() < until:
        child.poll()  # reap the own entry once it exited
        time.sleep(.1)
    if group_live(child.pid):
        try:
            os.killpg(child.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
    child.wait(timeout=5)


def wait_for_business(child, output, rid, end, limit, *, mono=time.monotonic, sleep=time.sleep):
    """A changing heartbeat timestamp alone cannot reset measuring progress."""
    since = None
    last = (0,0)
    while child.poll() is None:
        now = mono()
        if now >= end:
            raise TimeoutError('subphase hard cap elapsed')
        hb = None
        try:
            hb = load_json(output/'heartbeat.json')
        except FileNotFoundError:
            pass
        if hb is not None:
            require(hb.get('run_id') == rid,'heartbeat belongs to a different attempt')
            if hb.get('stage') == 'measuring':
                counts = (hb['done'],hb['tokens'])
                require(all(type(v) is int for v in counts) and counts[0] >= last[0] and counts[1] >= last[1],
                        'business counters regressed or malformed')
                if since is None or counts != last:
                    since,last = now,counts
                if now-since >= limit:
                    raise TimeoutError('business progress stalled while measuring')
            else:
                since = None  # setup and verification are controlled by the separate hard cap
        sleep(min(.5,max(0,end-now)))
    return child.returncode


class Stages:
    def __init__(self, *, root, config, parent_run, task_id, devices, deadline):
        self.root,self.config,self.parent_run = root,config,parent_run
        self.task_id,self.devices,self.deadline = task_id,devices,deadline
        self.journal = root/'journal.jsonl'
        self.formal_gate = {}

    def record(self, **event):
        with self.journal.open('ab') as f:
            f.write(json_line(dict(bundle_run_id=self.parent_run,worker_task_id=self.task_id,epoch_s=time.time(),**event)))
            f.flush()
            os.fsync(f.fileno())

    def npu_processes(self):
        d = cli('devices')
        cards = [r for r in d['devices'] if r.get('npu_id') in self.devices]
        require(d.get('available') is True and len(cards) == 8 and
                all(r.get('processes_known') is True and isinstance(r.get('processes'),list) for r in cards),
                'cannot confirm assigned-device processes after controlled abort')
        return {p['pid'] for r in cards for p in r['processes'] if p.get('alive') is not False}

    def run(self, step, phase, cap):
        require(self.deadline-time.monotonic() >= cap+CLEANUP_S, f'{step}: insufficient allocation time to start')
        root = self.root/step
        root.mkdir(exist_ok=False)
        out = root/'output'
        rid = f'{self.parent_run}-{step}'
        base = [sys.executable,'-u','-m']
        if phase == 'kernels':
            argv = base+['long_agent.npu_ops_probe',rid,str(out),'--allocation-run-id',self.parent_run]
        elif phase == 'G1':
            argv = base+['long_agent.npu_g1',rid,self.config['model_root'],str(out),'--allocation-run-id',self.parent_run]
        else:
            actual_phase = 'G2-32' if phase == 'G2-abort' else phase
            ready = dict(self.config,allocation_run_id=self.parent_run,deadline_s=max(1,cap-10))
            if phase == 'G4':
                require_unattended(dict(self.config,**self.formal_gate))
                ready.update(self.formal_gate)
            atomic_json(root/'config.json',ready)
            argv = base+['long_agent.supervisor',actual_phase,rid,str(root/'config.json'),str(out)]
        atomic_json(root/'intent.json',dict(step=step,phase=phase,run_id=rid,cap_s=cap,physical_ids=
                    self.devices[:1] if phase == 'kernels' else self.devices[:2] if phase == 'G1' else self.devices))
        self.record(step=step,phase=phase,state='RUNNING',run_id=rid)
        start = time.monotonic()
        if phase == 'G2-abort':
            return self.abort_trial(root,out,argv,rid,cap,start)
        with (root/'stage.log').open('xb') as log:
            child = subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                if phase in ('G2-sample','G2-32','G3','G4'):
                    rc = wait_for_business(child,out,rid,start+cap-10,self.config['business_no_progress_s'])
                else:
                    rc = child.wait(timeout=max(1,cap-10))
                if group_live(child.pid):
                    raise ValidationError('inference child session did not exit cleanly')
            except BaseException as exc:
                stop_own_group(child)
                atomic_json(root/'exit.json',dict(returncode=child.returncode,wall_s=time.monotonic()-start,
                                                 exception=type(exc).__name__,process_group_gone=not group_live(child.pid)))
                raise
            finally:
                log.flush()
                os.fsync(log.fileno())
        elapsed = time.monotonic()-start
        atomic_json(root/'exit.json',dict(returncode=rc,wall_s=elapsed))
        require(rc == 0, f'{step}: child failed rc={rc}; see stage.log')
        if phase == 'kernels':
            result = verify_kernels(out,self.task_id,self.devices[:1])
        elif phase == 'G1':
            result = verify_g1(out,self.task_id,self.devices[:2],rid)
        else:
            run = load_json(out/'run.json')
            require(run.get('phase') == phase and run.get('worker_task_id') == self.task_id and
                    run.get('device_map') == self.devices and run.get('model_sha256') == self.config['model_sha256'] and
                    run.get('code_sha256') == self.config['code_sha256'], 'stage run/phase identity or asset mismatch')
            result = verify_run(out,Path(self.config['dataset_root']),expected_run_id=rid,
                                expected_config_sha256=sha256_file(root/'config.json'))
            if phase == 'G3':
                self.check_headroom(root,run['mechanism']['device_memory'])
        atomic_json(root/'verification.json',dict(status='IN_ALLOCATION_PASS',run_id=rid,summary=result))
        self.record(step=step,phase=phase,state='IN_ALLOCATION_PASS',run_id=rid)
        return result, elapsed


    def abort_trial(self, root, out, argv, rid, cap, start):
        # Intentionally stop only this test child's process group. The eight-card
        # Worker lease remains intact; this is not a forced Worker lease failure.
        baseline = self.npu_processes()
        with (root/'stage.log').open('xb') as log:
            child = subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            witness = None
            try:
                while child.poll() is None and time.monotonic() < start+cap-35:
                    path = out/'events.jsonl'
                    if path.is_file():
                        try:
                            witness = next((r for r in rows_json(path) if r.get('event') == 'token' and
                                            r.get('run_id') == rid),None)
                        except ValueError:
                            pass  # tail may be concurrently written; retry read only
                    if witness is not None:
                        break
                    time.sleep(.25)
                require(witness is not None and child.poll() is None,
                        'abort trial did not find live actual token progress')
                atomic_json(root/'abort-intent.json',dict(run_id=rid,child_pid=child.pid,witness=witness,
                                                         reason='bounded own inference child cleanup trial'))
                os.killpg(child.pid,signal.SIGKILL)
                child.wait(timeout=5)
            finally:
                if group_live(child.pid):
                    stop_own_group(child)
                log.flush()
                os.fsync(log.fileno())
        vanished = False
        while time.monotonic() < start+cap-3:
            try:
                os.killpg(child.pid,0)  # check only; never use a foreign PID
            except ProcessLookupError:
                vanished = True
            if vanished and self.npu_processes() <= baseline:
                break
            time.sleep(1)
        else:
            raise ValidationError('abort trial left unconfirmed child/device cleanup')
        require(child.returncode == -int(signal.SIGKILL), 'abort trial did not observe the intended hard kill')
        elapsed = time.monotonic()-start
        result = dict(state='ABORT_CONFIRMED', child_cleaned=True, npu_contexts_cleaned=True,
                      child_returncode=child.returncode, witness_sha256=sha256_file(root/'abort-intent.json'))
        atomic_json(root/'exit.json',dict(returncode=child.returncode,kind='controlled_abort',wall_s=elapsed))
        atomic_json(root/'verification.json',dict(status='IN_ALLOCATION_PASS',run_id=rid,summary=result))
        self.record(step='G2-abort',phase='G2-abort',state='IN_ALLOCATION_PASS',run_id=rid)
        return result, elapsed

    def check_headroom(self, root, mem):
        require(set(mem) == {str(i) for i in self.devices}, 'G3 missing per-device HBM evidence')
        headroom = {}
        for name,m in mem.items():
            total,free,reserved,peak = (m[k] for k in ('total_bytes','free_bytes','reserved_bytes','peak_reserved_bytes'))
            require(all(type(i) is int for i in (total,free,reserved,peak)) and 0 <= free <= total and
                    0 <= reserved <= peak <= total and total > 0, 'invalid NPU memory high-water evidence')
            # Combine instantaneous device occupancy with observed in-process allocator high-water.
            external = max(0,total-free-reserved)
            headroom[name] = (total-external-peak)/total
        atomic_json(root/'hbm-headroom.json',dict(allocator_plus_non_allocator_baseline_headroom=headroom))
        require(all(x >= .1 for x in headroom.values()), 'G3 did not retain 10% HBM headroom under C1')


def run(config, run_id, output, *, config_sha256):
    validate(config,run_id)
    require(output.is_absolute(), 'bundle output path must be absolute')
    output.mkdir(parents=True,exist_ok=False)
    phase = 'allocation'
    verdict = {'status':'INVALID','run_id':run_id,'bundle_config_sha256':config_sha256,'formal_runs':0}
    runner = None
    try:
        task, physical = bind(run_id,8)
        verdict.update(worker_task_id=task,physical_ids=physical,frozen_fingerprint=config['frozen_fingerprint'])
        detail = cli('result',task)
        require(detail.get('task_id') == task, 'Worker task identity drift')
        hard,deadline = _worker_deadline(detail,run_id,config)
        atomic_json(output/'allocation.json',dict(worker_task_id=task,run_id=run_id,physical_ids=physical,
                    effective_timeout_s=detail['effective_timeout_seconds'],hard_deadline_epoch_s=hard))
        runner = Stages(root=output,config=config,parent_run=run_id,task_id=task,devices=physical,deadline=deadline)
        phase = 'input'
        dataset = Path(config['dataset_root'])
        if config['mode'] == 'integrated':
            read_unattended_precheck(config)
        require(sha256_file(dataset/'data.jsonl') == config['data_sha256'] and
                sha256_file(dataset/'sample.jsonl') == config['sample_sha256'], 'frozen source data drift')
        require(sha256_file(Path(config['weight_audit'])) == config['weight_audit_sha256'], 'model weight manifest drift')
        require(sha256_file(Path(config['environment_manifest'])) == config['environment_sha256'], 'frozen environment attestation drift')
        stages = {}
        for phase in PHASES:
            stages[phase],wall = runner.run(phase,phase,config['phase_cap_s'][phase])
        phase = 'pilot-budget'
        data = load_dataset(dataset)
        estimate = formal_limit(config,stages['G3'],max(0.,wall-stages['G3']['JCT_s']),stages['G2-32'],data)
        atomic_json(output/'formal-estimate.json',estimate)
        if config['mode'] == 'validation-only':
            verdict.update(status='PREREQUISITES_ONLY',formal_runs=0)
            return
        phase = 'unattended-release'
        runner.formal_gate = materialize_unattended(config,output)
        require_unattended(dict(config,**runner.formal_gate))
        cap = estimate['per_full_cap_s']
        require(deadline-time.monotonic() >= 3*cap+CLEANUP_S, 'remaining Worker lease cannot fit three formal runs')
        for i in range(1,4):
            phase = f'R{i}'
            stages[phase],_ = runner.run(phase,'G4',cap)
            verdict.update(formal_runs=i)
        write_index(output,run_id,task,stages)
        verdict.update(status='BUNDLE_COMPLETED_PENDING_WORKER_RELEASE')
    except BaseException as exc:
        verdict.update(failed_phase=phase,error_class=type(exc).__name__)
        if runner is not None:
            runner.record(step=phase,state='STOPPED',error_class=type(exc).__name__)
        raise
    finally:
        atomic_json(output/'bundle-result.json',verdict)


def write_index(output, run_id, task, stages):
    items = {key: dict(run_id=val['run_id'], JCT_s=val['JCT_s'],calls=val['by_kind']['all']['calls'],
                      output_tokens=val['output_tokens'],path=f'{key}/output',
                      checksums_sha256=sha256_file(output/key/'output'/'checksums.sha256'))
             for key,val in stages.items() if key in ('R1','R2','R3')}
    require(len(items) == 3 and all(row['calls'] == 14705 for row in items.values()), 'wrong formal run completeness')
    atomic_json(output/'bundle-index.json',dict(status='PENDING_TERMINAL_AND_RESOURCE_RELEASE',run_id=run_id,
                worker_task_id=task,formal_runs=items))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_id')
    p.add_argument('config',type=Path)
    p.add_argument('output',type=Path)
    a = p.parse_args()
    def stop(_signum,_frame):
        raise InterruptedError('bundle supervisor interrupted')
    for sig in (signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,stop)
    run(load_json(a.config),a.run_id,a.output,config_sha256=sha256_file(a.config))


if __name__ == '__main__':
    main()
