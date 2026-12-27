"""Verify an attempt from raw events without issuing tasks or mutating the run."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .artifacts import load_json, raw_digest, summarize, verify_files
from .dataset import PROTOCOL, ValidationError, load_dataset
from .supervisor import REQUIRED, subset
from .verify_mechanism import verify_mechanism


def compare_table(path: Path, expected: list[dict]):
    if not expected:
        raise ValidationError('independent recomputation produced no rows')
    with path.open(encoding='utf-8', newline='') as f:
        csv_rows = csv.DictReader(f)
        if csv_rows.fieldnames != list(expected[0]):
            raise ValidationError('derived CSV columns do not match')
        for i, row in enumerate(csv_rows):
            if i >= len(expected):
                raise ValidationError('extra derived CSV rows')
            canonical = {k: json.dumps(v, sort_keys=True) if isinstance(v, dict) else '' if v is None else str(v)
                         for k, v in expected[i].items()}
            if row != canonical:
                raise ValidationError('derived CSV disagrees with original events and data')
        if csv_rows.line_num != len(expected) + 1:
            raise ValidationError('derived CSV has missing rows')


def verify_run(root: Path, dataset_root: Path, *, fixture: bool = False, expected_run_id: str | None = None,
               expected_config_sha256: str | None = None):
    verify_files(root, REQUIRED | (set() if fixture else {'mechanism.jsonl'}))
    run, check, exit_status = (load_json(root / name) for name in ('run.json', 'validation.json', 'exit.json'))
    if run.get('protocol_id') != PROTOCOL or run.get('system') != 'DistServe' or run.get('seed') != 20261228:
        raise ValidationError('unexpected run context')
    if expected_run_id is not None and run['run_id'] != expected_run_id:
        raise ValidationError('run ID mismatch')
    if expected_config_sha256 is not None and run.get('config_sha256') != expected_config_sha256:
        raise ValidationError('run configuration fingerprint mismatch')
    phase = run['phase']
    if (run.get('test_only') is not fixture or check.get('test_only') is not fixture or
        (phase == 'CPU_TEST') != fixture or run['d_replicas'] != 4 or run['active_sessions_per_d'] != 8):
        raise ValidationError('invalid run phase, test marker, or topology')
    if (check.get('status') != 'LOCAL_PASS' or exit_status.get('status') != 'COMPLETE' or
        type(exit_status.get('returncode')) is not int or exit_status['returncode'] != 0 or
        check.get('run_id') != run['run_id'] or exit_status.get('run_id') != run['run_id']):
        raise ValidationError('task-local reports do not show complete successful work')
    if not fixture and (phase not in {'G2-sample', 'G2-32', 'G3', 'G4'} or expected_run_id is None
                        or expected_config_sha256 is None or not run.get('model_sha256') or not run.get('code_sha256')):
        raise ValidationError('real target verification requires independently pinned context')
    data = load_dataset(dataset_root, sample=phase in {'CPU_TEST', 'G2-sample'})
    if phase in {'G2-32', 'G3'}:
        data = subset(data, 32 if phase == 'G2-32' else 64)
    if data.source_sha256 != run['data_sha256'] or raw_digest(data) != run['requests_sha256']:
        raise ValidationError('run input/request fingerprint mismatch')
    results = summarize(data, root / 'events.jsonl', run['run_id'])
    summary = results['summary']
    if summary != load_json(root / 'summary.json') or any(run[k] != summary[k] for k in ('T0_ns','end_ns','JCT_s')):
        raise ValidationError('run or summary disagrees with raw timebase')
    for name in ('calls', 'sessions', 'tasks'):
        compare_table(root / f'{name}.csv', results[name])
    if not fixture:
        verify_mechanism(root, data, run)
    return results['summary']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('dataset_root', type=Path)
    p.add_argument('--run-id')
    p.add_argument('--config-sha256')
    p.add_argument('--fixture', action='store_true')
    a = p.parse_args()
    s = verify_run(a.output, a.dataset_root, fixture=a.fixture, expected_run_id=a.run_id,
                   expected_config_sha256=a.config_sha256)
    print(json.dumps(dict(status='FIXTURE_RECOMPUTED' if a.fixture else 'RECOMPUTED_NOT_WORKER_VALIDATED',
                          run_id=s['run_id'], call_count=s['by_kind']['all']['calls']), sort_keys=True))


if __name__ == '__main__':
    main()
