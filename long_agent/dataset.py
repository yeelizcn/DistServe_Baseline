"""Validate and normalize a frozen long-agent-v1 dataset without executing text."""
from __future__ import annotations

import argparse
import hashlib
import json
from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import takewhile
from operator import eq
from pathlib import Path
from typing import Iterable

PROTOCOL = 'long-agent-v1'
MODE = 'offline_reference_replay'
DATA_SHA256 = 'e1402de48b60507b5c7f1c7addc95ff9ce952c9641a1330807d915ed9dd47036'
SAMPLE_SHA256 = 'ddc48512aa5af86d49166aa2d18b2755cc79d9a415bd4a99a024719b30f5e357'
SCHEMA_SHA256 = 'ae8479800f331d8ca9748f0a759faa761c3bc7fe110eb665ca8fa14421f2a4dd'
MODEL_LEN, PAGE_SIZE, MAX_TOKEN_ID = 8192, 16, 151664
FULL_COUNTS = (721, 1313, 14705, 13392)
SAMPLE_COUNTS = (1, 1, 24, 23)


class ValidationError(ValueError):
    """A malformed or mismatched experiment input."""


@dataclass(frozen=True)
class Call:
    request_id: str
    instance_id: str
    session_id: str
    traj_id: str
    source_revision: str
    shard: str
    row: int
    turn_index: int
    previous_request_id: str | None
    kind: str
    h_ref: int
    new_tokens: int
    budget: int
    # Read-only compact views keep the 300+ MB release well under the
    # memory needed for millions of boxed Python ints. Convert at submission.
    token_ids: memoryview
    output_ids: memoryview

    def metadata(self) -> dict:
        return dict(request_id=self.request_id, instance_id=self.instance_id,
                    session_id=self.session_id, traj_id=self.traj_id,
                    source_revision=self.source_revision, shard=self.shard, row=self.row,
                    turn_index=self.turn_index, previous_request_id=self.previous_request_id,
                    kind=self.kind, input_tokens=len(self.token_ids), max_output_tokens=self.budget,
                    H_ref=self.h_ref, reference_new_tokens=self.new_tokens)


@dataclass
class Dataset:
    sessions: dict[str, tuple[Call, ...]]
    source_sha256: str

    def ordered_sessions(self) -> list[str]:
        return sorted(self.sessions, key=lambda sid: (hashlib.sha256(sid.encode('utf-8')).digest(), sid))

    def normalized(self, d_replicas: int = 4) -> Iterable[dict]:
        if type(d_replicas) is not int or d_replicas < 1:
            raise ValidationError('D replica count must be positive')
        for rank, sid in enumerate(self.ordered_sessions()):
            for call in self.sessions[sid]:
                yield dict(call.metadata(), session_rank=rank, d_replica=rank % d_replicas,
                           input_sha256=hash_ids(call.token_ids),
                           reference_output_sha256=hash_ids(call.output_ids))

    def counts(self) -> tuple[int, int, int, int]:
        tasks = {calls[0].instance_id for calls in self.sessions.values()}
        sessions = len(self.sessions)
        calls = sum(map(len, self.sessions.values()))
        return len(tasks), sessions, calls, calls - sessions


def hash_ids(ids: memoryview) -> str:
    """Canonical little-endian packed uint32, independent of host byte order."""
    from sys import byteorder
    if byteorder == 'little':
        return hashlib.sha256(ids.cast('B')).hexdigest()
    copy = array('I', ids)
    copy.byteswap()
    return hashlib.sha256(copy).hexdigest()


def text(r: dict, k: str) -> str:
    v = r.get(k)
    if not isinstance(v, str) or not v or any(ord(c) < 32 for c in v):
        raise ValidationError(f'invalid metadata field {k}')
    return v


def integer(r: dict, k: str, lo: int = 0, hi: int | None = None) -> int:
    v = r.get(k)
    if type(v) is not int or v < lo or (hi is not None and v > hi):
        raise ValidationError(f'invalid integer field {k}')
    return v


def token_ids(r: dict, k: str) -> memoryview:
    v = r.get(k)
    if not isinstance(v, list) or not 0 < len(v) <= MODEL_LEN:
        raise ValidationError(f'invalid array size for {k}')
    if any(type(i) is not int or not 0 <= i <= MAX_TOKEN_ID for i in v):
        raise ValidationError(f'invalid token ID in {k}')
    packed = array('I', v)
    if packed.itemsize != 4:
        raise ValidationError('host does not provide uint32 arrays')
    return memoryview(packed.tobytes()).cast('I')


def parse_call(r: dict) -> Call:
    if not isinstance(r, dict) or r.get('mode') != MODE:
        raise ValidationError('invalid row object or mode')
    kind = text(r, 'kind')
    if kind not in ('prefill', 'reprefill'):
        raise ValidationError('invalid kind')
    if 'previous_request_id' not in r:
        raise ValidationError('missing previous_request_id')
    predecessor = None if r['previous_request_id'] is None else text(r, 'previous_request_id')
    x, y = token_ids(r, 'token_ids'), token_ids(r, 'reference_output_ids')
    h, n = integer(r, 'history_tokens', hi=MODEL_LEN), integer(r, 'new_tokens', 1, MODEL_LEN)
    b = integer(r, 'max_output_tokens', 1, MODEL_LEN)
    if b != len(y) or len(x) + b > MODEL_LEN or h % PAGE_SIZE or len(x) != n + h:
        raise ValidationError('inconsistent input, history or output budget')
    return Call(*(text(r, k) for k in ('request_id', 'instance_id', 'session_id', 'traj_id',
                                       'source_revision', 'shard')),
                integer(r, 'row'), integer(r, 'turn_index'), predecessor, kind, h, n, b, x, y)


def lcp_with_previous(call: Call, prev: Call) -> int:
    from itertools import chain
    return sum(1 for _ in takewhile(bool, map(eq, call.token_ids, chain(prev.token_ids, prev.output_ids))))


def unique_fields(pairs: list[tuple[str, object]]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValidationError('duplicate JSON field')
    return obj


def validate_rows(lines: Iterable[bytes], expected_sha: str | None = None,
                  expected_counts: tuple[int, int, int, int] | None = None) -> Dataset:
    digest = hashlib.sha256()
    ids: set[str] = set()
    groups: dict[str, list[Call]] = defaultdict(list)
    for line_no, raw in enumerate(lines, 1):
        digest.update(raw)
        try:
            call = parse_call(json.loads(raw, object_pairs_hook=unique_fields))
            if call.request_id in ids:
                raise ValidationError('duplicate request ID')
        except (ValueError, UnicodeError) as e:
            # Never echo a raw row, decoded source code, or generated text.
            detail = str(e) if isinstance(e, ValidationError) else 'invalid JSON or UTF-8'
            raise ValidationError(f'line {line_no}: {detail}') from None
        ids.add(call.request_id)
        groups[call.session_id].append(call)
    actual_sha = digest.hexdigest()
    if not groups or (expected_sha is not None and actual_sha != expected_sha):
        raise ValidationError('empty input or dataset SHA-256 mismatch')
    for calls in groups.values():
        calls.sort(key=lambda c: c.turn_index)
        first = calls[0]
        identity = (first.instance_id, first.traj_id, first.source_revision, first.shard, first.row)
        for i, call in enumerate(calls):
            prev = calls[i-1] if i else None
            predecessor = prev.request_id if prev else None
            if (call.turn_index != i or call.previous_request_id != predecessor or
                (call.instance_id, call.traj_id, call.source_revision, call.shard, call.row) != identity):
                raise ValidationError('invalid turn index, predecessor, or session identity')
            h = 0 if prev is None else lcp_with_previous(call, prev) // PAGE_SIZE * PAGE_SIZE
            if call.h_ref != h or call.kind != ('reprefill' if h else 'prefill'):
                raise ValidationError('invalid referential history length or kind')
    data = Dataset({sid: tuple(calls) for sid, calls in groups.items()}, actual_sha)
    if expected_counts and data.counts() != expected_counts:
        raise ValidationError(f'unexpected task/session/request/followup counts: {data.counts()}')
    return data


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_dataset(root: Path, *, sample: bool = False) -> Dataset:
    with (root / 'manifest.json').open(encoding='utf-8') as f:
        m = json.load(f, object_pairs_hook=unique_fields)
    expected = dict(schema_version=1, schema='schema.json', mode=MODE, data='data.jsonl',
                    sample='sample.jsonl', sha256=DATA_SHA256, max_model_len=MODEL_LEN,
                    page_size=PAGE_SIZE, tasks=FULL_COUNTS[0], sessions=FULL_COUNTS[1],
                    requests=FULL_COUNTS[2], followups=FULL_COUNTS[3])
    if any(type(m.get(k)) is not type(v) or m[k] != v for k, v in expected.items()):
        raise ValidationError('manifest does not identify the frozen release')
    h = m.get('artifact_hashes')
    if not isinstance(h, dict) or h.get('sample.jsonl') != SAMPLE_SHA256 or h.get('schema.json') != SCHEMA_SHA256:
        raise ValidationError('invalid released sample/schema hashes')
    if sha256_file(root / m['schema']) != SCHEMA_SHA256:
        raise ValidationError('schema SHA-256 mismatch')
    with (root / m['sample' if sample else 'data']).open('rb') as f:
        return validate_rows(f, SAMPLE_SHA256 if sample else DATA_SHA256,
                             SAMPLE_COUNTS if sample else FULL_COUNTS)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--sample', action='store_true')
    p.add_argument('--manifest-out', type=Path, required=True)
    args = p.parse_args()
    data = load_dataset(args.root, sample=args.sample)
    kinds: Counter[str] = Counter()
    token_totals: Counter[str] = Counter()
    digest = hashlib.sha256()
    with args.manifest_out.open('xb') as f:
        for item in data.normalized():
            kinds[item['kind']] += 1
            for k in ('input_tokens', 'max_output_tokens', 'H_ref'):
                token_totals[k] += item[k]
            line = (json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(',', ':')) + '\n').encode('utf-8')
            digest.update(line)
            f.write(line)
    print(json.dumps(dict(protocol=PROTOCOL, data_sha256=data.source_sha256,
                          counts=data.counts(), kinds=dict(kinds), tokens=dict(token_totals),
                          normalized_sha256=digest.hexdigest(),
                          manifest=str(args.manifest_out)), sort_keys=True))


if __name__ == '__main__':
    main()
