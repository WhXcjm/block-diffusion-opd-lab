"""Controller-written metric events with reproducible, idempotent CSV export."""
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from .config import TASK_COUNTS


def generation_request_identity(rows):
    manifest = [{'prompt_ids':list(row['prompt_ids']),
                 'seed':row.get('seed',row['actual_request'].get('seed')),
                 'weight_version':row['weight_version'],'decode':dict(row['actual_request'])} for row in rows]
    digest = hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    return {'request_manifest':manifest,'request_manifest_sha256':digest}


def verify_evaluation_evidence(event, root):
    root = Path(root).resolve()
    def verified_file(reference):
        relative = Path(reference['path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Metric evidence must stay inside its run directory')
        path = (root/relative).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError('Metric evidence link escapes the run directory')
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(8*1024**2),b''):digest.update(block)
        if digest.hexdigest() != reference['sha256']:
            raise ValueError('Metric evidence content hash mismatch')
        return path
    evidence = event['evidence']
    manifest = json.loads(verified_file(evidence['question_manifest']).read_text(encoding='utf8'))
    if manifest['task'] != event['task'] or manifest['data'] != event['identity']['data']:
        raise ValueError('Metric question manifest identity mismatch')
    expected = manifest['doc_ids']
    if len(expected) != len(set(expected)) or len(expected) != event['metrics']['eval/expected_docs']:
        raise ValueError('Question manifest is incomplete or duplicated')
    if not event['diagnostic'] and len(expected) != TASK_COUNTS[event['task']]:
        raise ValueError('Formal task count differs from the frozen full benchmark')
    observed, correct = set(), 0
    with verified_file(evidence['score_records']).open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['doc_id'] in observed or not isinstance(row['correct'],bool):
                raise ValueError('Duplicate or invalid per-question score')
            for key in ['data','protocol','scorer']:
                if row['identity'][key] != event['identity'][key]:raise ValueError('Per-question scoring identity mismatch')
            if row['weight_version'] != event['weight_version']:
                raise ValueError('Per-question weight identity mismatch')
            observed.add(row['doc_id'])
            correct += row['correct']
    if observed != set(expected) or correct != event['metrics']['eval/correct']:
        raise ValueError('Final accuracy does not reconstruct from the complete per-question scores')


def counter_delta(before, after):
    if set(before)-set(after):
        raise ValueError('Forward counter phases disappeared within one request batch')
    result = {}
    for phase, counts in after.items():
        delta = {name:value-before.get(phase,{}).get(name,0) for name,value in counts.items()}
        if any(value < 0 for value in delta.values()):
            raise ValueError('Forward counters moved backwards within one request batch')
        if any(delta.values()):
            result[phase] = delta
    return result


def validate_event(event):
    if event['schema_version'] != 1 or event['status'] not in ['completed','failed','partial','cancelled','reused']:
        raise ValueError('Invalid metric schema or completion status')
    if event['kind'] not in ['training','evaluation','phase','generation'] or not isinstance(event['diagnostic'],bool):
        raise ValueError('Invalid metric kind or diagnostic flag')
    if not isinstance(event['identity'],dict) or not event['identity']:
        raise ValueError('Metric provenance is required')
    for field in ['event_id','run_id','method','phase','weight_version']:
        if not isinstance(event[field],str) or not event[field]:
            raise ValueError(f'Missing metric identity: {field}')
    for field in ['round','optimizer_step']:
        if event[field] is not None and (not isinstance(event[field],int) or event[field] < 0):
            raise ValueError(f'Invalid progress coordinate: {field}')
    metrics = event['metrics']
    for name,value in metrics.items():
        if value is not None and (not isinstance(value,(int,float)) or isinstance(value,bool) or not math.isfinite(value)):
            raise ValueError(f'Metric must be a finite number or explicit missing value: {name}')
    if event['kind']=='generation' and not event['diagnostic']:
        identity = event['identity']
        if (not identity.get('request_manifest') or not identity.get('request_manifest_sha256')
                or not all(identity.get(key) for key in ['protocol','tokenizer','data','code','backend'])):
            raise ValueError('Formal generation requires actual requests and frozen protocol/data/tokenizer/code/backend identities')
        required_decode = {'do_sample','temperature','top_p','top_k','n','max_tokens','ignore_eos','stop'}
        if any(not required_decode <= set(request['decode']) or 'seed' not in request for request in identity['request_manifest']):
            raise ValueError('Formal generation request lacks actual decoding parameters or its seed field')
    if event['kind']=='generation' and 'request_manifest' in event['identity']:
        requests = event['identity']['request_manifest']
        digest = hashlib.sha256(json.dumps(requests,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        if (digest != event['identity']['request_manifest_sha256'] or len(requests) != metrics['generation/requests']
                or any(r['weight_version'] != event['weight_version'] or r['decode']['max_tokens'] != metrics['generation/max_new_tokens']
                       for r in requests)):
            raise ValueError('Generation metric identity differs from the ordered actual requests')
    if event['kind'] == 'evaluation' and event['status'] == 'completed':
        if not event.get('task') or not all(event['identity'].get(k) for k in ['data','protocol','scorer']):
            raise ValueError('An evaluation metric requires task, data, protocol and scorer identities')
        n, expected, correct = [metrics[k] for k in ['eval/doc_count','eval/expected_docs','eval/correct']]
        if not all(isinstance(x,int) for x in [n,expected,correct]) or n != expected or n <= 0 or not 0 <= correct <= n:
            raise ValueError('Only a complete verified question set can publish final accuracy')
        if abs(metrics['eval/accuracy']-correct/n) > 1e-12:
            raise ValueError('Accuracy disagrees with correct/doc_count')
    return event


def append_event(path, event, *, fsync=True):
    """One controller owns this journal under the scheduler's existing lock."""
    event = dict(event)
    event.setdefault('schema_version',1)
    event.setdefault('recorded_at_utc',datetime.now(timezone.utc).isoformat())
    validate_event(event)
    content = (json.dumps(event,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode()
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if event['kind']=='evaluation' and event['status']=='completed':
        verify_evaluation_evidence(event,path.parent)
    if path.exists() and path.stat().st_size:
        with path.open('rb') as stream:
            stream.seek(-1,os.SEEK_END);complete=stream.read(1)==b'\n'
        if not complete:
            raw=path.read_bytes();end=raw.rfind(b'\n')+1
            logs=path.parent/'logs';logs.mkdir(exist_ok=True)
            (logs/('interrupted-metrics-tail-'+hashlib.sha256(raw).hexdigest()[:16]+'.bin')).write_bytes(raw[end:])
            with path.open('r+b') as stream:
                stream.truncate(end);stream.flush();os.fsync(stream.fileno())
    with path.open('ab') as stream:
        stream.write(content)
        stream.flush()
        if fsync:os.fsync(stream.fileno())


def export_metrics(paths, output, *, include_diagnostics=False):
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    seen, events, warnings, sources = {}, [], [], []
    for path in map(Path,paths):
        raw = path.read_bytes()
        sources.append({'path':str(path.resolve()),'sha256':hashlib.sha256(raw).hexdigest()})
        lines = raw.splitlines(keepends=True)
        for index,line in enumerate(lines):
            try:
                event = validate_event(json.loads(line))
            except json.JSONDecodeError:
                if index == len(lines)-1 and not line.endswith(b'\n'):
                    warnings.append({'path':str(path),'incomplete_last_line':index+1})
                    continue
                raise
            canonical = json.dumps(event,sort_keys=True,ensure_ascii=False,allow_nan=False)
            if event['kind']=='evaluation' and event['status']=='completed':
                verify_evaluation_evidence(event,path.parent)
            key = (event['run_id'],event['event_id'])
            if key in seen:
                if seen[key] != canonical:
                    raise ValueError('One metric event identity has conflicting contents')
                continue
            seen[key] = canonical
            events.append(event)
    tables = {'events':events,
        'training':[e for e in events if e['kind']=='training' and e['status']=='completed' and (include_diagnostics or not e['diagnostic'])],
        'evaluation':[e for e in events if e['kind']=='evaluation' and e['status']=='completed' and (include_diagnostics or not e['diagnostic'])],
        'performance':[e for e in events if e['kind'] in ['phase','generation'] and e['status']=='completed'
                       and (include_diagnostics or not e['diagnostic'])]}
    base = ['run_id','method','round','optimizer_step','task','phase','weight_version','event_id','status',
            'recorded_at_utc','diagnostic','identity_json']
    for name,rows in tables.items():
        metric_names = sorted({key for row in rows for key in row['metrics']})
        destination = output/(name+'.csv')
        temporary = destination.with_suffix('.csv.tmp')
        with temporary.open('w',encoding='utf-8-sig',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=base+metric_names)
            writer.writeheader()
            for row in rows:
                value = {k:row.get(k) for k in base}
                value['identity_json'] = json.dumps(row['identity'],sort_keys=True,ensure_ascii=False)
                value.update(row['metrics'])
                writer.writerow(value)
        os.replace(temporary,destination)
    manifest = {'schema_version':1,'sources':sources,'unique_events':len(events),'warnings':warnings,
                'include_diagnostics':include_diagnostics,'tables':{name:len(rows) for name,rows in tables.items()}}
    target = output/'export.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    os.replace(temporary,target)
    return manifest
