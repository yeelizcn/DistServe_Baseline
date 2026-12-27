"""Durable raw event stream and independent re-computation helpers."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import queue
import tempfile
import threading
from pathlib import Path

from .dataset import Dataset, ValidationError, sha256_file, unique_fields
from .metrics import recompute


class EventWriter:
    """Nonblocking bounded spool; overflow or disk failure invalidates a run."""
    _END = object()

    def __init__(self, path: Path, capacity: int = 65536):
        self.path, self.pending = path, queue.Queue(maxsize=capacity)
        self.f = path.open('xb')
        self.error = None
        self.thread = threading.Thread(target=self._drain, name='raw-events', daemon=True)
        self.thread.start()

    def _drain(self):
        try:
            with self.f as file:
                while True:
                    first = self.pending.get()
                    if first is self._END:
                        break
                    items = [first]
                    terminate = False
                    while len(items) < 2048:
                        try:
                            item = self.pending.get_nowait()
                        except queue.Empty:
                            break
                        if item is self._END:
                            terminate = True
                            break
                        items.append(item)
                    file.writelines(json_line(item) for item in items)
                    file.flush()  # keep completed batches visible to supervisor
                    if terminate:
                        break
                file.flush()
                os.fsync(file.fileno())
        except Exception as exc:
            self.error = exc

    def emit(self, event: dict):
        if self.error:
            raise OSError('event writer failed') from self.error
        try:
            self.pending.put_nowait(event)
        except queue.Full as exc:
            raise OSError('event writer cannot drain at measurement rate') from exc

    def close(self):
        while self.thread.is_alive():
            try:
                self.pending.put(self._END, timeout=0.1)
                break
            except queue.Full:
                pass
        self.thread.join()
        if self.error:
            raise OSError('event writer failed') from self.error


def json_line(x):
    return (json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False, ensure_ascii=False) + '\n').encode('utf-8')


def atomic_json(path: Path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', delete=False) as f:
        name = Path(f.name)
        try:
            f.write(json_line(value))
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            name.unlink(missing_ok=True)
            raise
    try:
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)


def load_json(path: Path):
    with path.open(encoding='utf-8') as f:
        return json.load(f, object_pairs_hook=unique_fields)


def rows_json(path: Path):
    with path.open('rb') as f:
        for line in f:
            yield json.loads(line, object_pairs_hook=unique_fields)


def raw_digest(data: Dataset):
    h = hashlib.sha256()
    for row in data.normalized():
        h.update(json_line(row))
    return h.hexdigest()


def summarize(data: Dataset, path: Path, run_id: str, *, replicas: int = 4, limit: int = 8):
    return recompute(data, rows_json(path), run_id, d_replicas=replicas, active_sessions=limit)


def write_tables(path: Path, result: dict):
    for k in ('calls', 'sessions', 'tasks'):
        rows = result[k]
        with (path / f'{k}.csv').open('x', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            for r in rows:
                w.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, dict) else v for k, v in r.items()})
    atomic_json(path / 'summary.json', result['summary'])


def frozen_files(path: Path, names: list[str]):
    records = {name: sha256_file(path / name) for name in sorted(names)}
    with (path / 'checksums.sha256').open('x', encoding='ascii', newline='\n') as f:
        f.writelines(f'{digest}  {name}\n' for name, digest in records.items())
        f.flush()
        os.fsync(f.fileno())
    return records


def verify_files(path: Path, required: set[str]):
    names = set()
    for line in (path / 'checksums.sha256').read_text(encoding='ascii').splitlines():
        digest, sep, name = line.partition('  ')
        if not sep or name in names or Path(name).name != name or '/' in name or '\\' in name:
            raise ValidationError('invalid artifact checksum filename or duplicate')
        file = path / name
        if file.is_symlink() or sha256_file(file) != digest:
            raise ValidationError('artifact hash mismatch')
        names.add(name)
    if not required <= names:
        raise ValidationError('artifact checksums incomplete')
