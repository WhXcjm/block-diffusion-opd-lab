"""Publish training metrics only for an atomically committed round."""
import json
from pathlib import Path
import os
import hashlib

from .data import file_sha256
from .metrics import append_event
from .checkpoint import atomic_text


def rewind_events(root,boundary):
    """Keep unsaved attempts as audit records, outside the canonical metrics."""
    root=Path(root);path=root/'metrics.jsonl'
    if not path.exists():return
    kept=[];discarded=[]
    for line in path.read_text(encoding='utf8').splitlines(keepends=True):
        try:row=json.loads(line)
        except json.JSONDecodeError:discarded.append(line);continue
        (discarded if row.get('kind')!='evaluation' and (row.get('round') or 0)>boundary else kept).append(line)
    if discarded:
        payload=''.join(discarded);digest=hashlib.sha256(payload.encode('utf8')).hexdigest()
        archive=root/'logs'/f'recomputed-after-r{boundary:04d}-{digest[:16]}.jsonl'
        if archive.exists() and archive.read_text(encoding='utf8')!=payload:
            raise ValueError('Recomputed-attempt archive content changed')
        # Archive first. A crash before the replacement simply repeats this
        # idempotent operation at the same durable checkpoint boundary.
        atomic_text(archive,payload);atomic_text(path,''.join(kept))


def publish_committed_events(root,record):
    root=Path(root).resolve();source=Path(record['path']).resolve()
    if not source.is_relative_to(root) or file_sha256(source)!=record['sha256']:
        raise ValueError('Committed event buffer identity changed')
    path=root/'metrics.jsonl'
    if path.exists():
        raw=path.read_bytes()
        if raw and not raw.endswith(b'\n'):
            end=raw.rfind(b'\n')+1
            tail=root/'logs'/('interrupted-metrics-tail-'+file_sha256(path)[:16]+'.bin')
            tail.write_bytes(raw[end:])
            with path.open('r+b') as stream:stream.truncate(end);stream.flush();os.fsync(stream.fileno())
    # Replays append the identical timestamped events. The common exporter
    # deduplicates them by run/event identity and rejects conflicting content.
    for event in json.loads(source.read_text(encoding='utf8')):
        if event['kind']!='training' or event['status']!='completed' or not event.get('recorded_at_utc'):
            raise ValueError('Invalid committed training event')
        append_event(path,event,fsync=False)
    with path.open('ab') as stream:stream.flush();os.fsync(stream.fileno())
