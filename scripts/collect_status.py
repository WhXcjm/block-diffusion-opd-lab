"""Read a bounded OPD status snapshot; never start, stop or repair a job."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from opd.config import METHODS


def freshness(snapshot,now=None):
    age=(time.time() if now is None else now)-snapshot['collected_at_unix']
    return 'collection_interrupted' if age>600 else 'current'


def last_event(path):
    if not path.is_file():return None
    with path.open('rb') as stream:
        stream.seek(0,2);size=stream.tell();stream.seek(max(0,size-2*1024**2))
        lines=stream.read().splitlines()
    for line in reversed(lines):
        try:row=json.loads(line)
        except (ValueError,UnicodeError):continue
        return {key:row[key] for key in ['event_id','recorded_at_utc','kind','status','method',
                'round','optimizer_step','task','phase','weight_version','metrics'] if key in row}
    return None


def collect(project,run_name,*,now=None,read_resources=True):
    project=Path(project).resolve(strict=True);runs=(project/'runs').resolve(strict=True)
    run=(runs/run_name).resolve(strict=True)
    if run.parent!=runs or not run.is_dir():raise ValueError('Select one existing run directly under project/runs')
    now=time.time() if now is None else now
    result={'schema_version':1,'collected_at_unix':now,
        'collected_at_utc':datetime.fromtimestamp(now,timezone.utc).isoformat(),
        'run_root':str(run),'collection_errors':[],'methods':{}}
    def read(path):
        if not path.is_file():return None
        try:
            if path.stat().st_size>16*1024**2:raise ValueError('Status JSON exceeds size limit')
            return json.loads(path.read_text(encoding='utf8'))
        except (OSError,ValueError) as exc:
            result['collection_errors'].append({'file':str(path),'error':type(exc).__name__});return None
    manifest=read(run/'manifest.json') or {}
    result['identity']={k:manifest[k] for k in ['run_id','project_commit','release_id','purpose',
        'configuration_sha256','formal_training'] if k in manifest}
    for queue_path in [run/'submission.json',runs/'queue.json']:
        queue=read(queue_path)
        if not queue or queue.get('identity',{}).get('experiment_id')!=run_name:continue
        tasks=queue['tasks']
        result['queue']={'state':queue['state'],'identity':queue['identity'],
            'counts':dict(Counter(row['state'] for row in tasks)),
            'active':[{'state':row['state'],'attempts':len(row['attempts']),
                'spec':{k:row['spec'][k] for k in ['task_id','kind','method','task','through_round'] if k in row['spec']}}
                for row in tasks if row['state'] in ['running','paused']]}
        break
    for name in ['', *METHODS, 'original-ar']:
        base=run/name
        if not base.is_dir():continue
        row={};state=read(base/'state.json');controller=read(base/'controller.json')
        if state:row['phase']={k:state[k] for k in ['phase','phase_sequence'] if k in state}
        if controller:
            row['training']={k:controller[k] for k in ['completed_round','optimizer_step','sample_position',
                'attempt','phase','last_phase_reservation'] if k in controller}
            row['pending_round']=(controller.get('pending') or {}).get('round')
            row['evaluation_states']=dict(Counter(e['state'] for e in controller['evaluations']))
        try:row['last_metric']=last_event(base/'metrics.jsonl')
        except OSError as exc:result['collection_errors'].append({'file':str(base/'metrics.jsonl'),'error':type(exc).__name__})
        if row:result['methods'][name or 'root']=row
    if read_resources:
        try:
            check=subprocess.run(['npu-smi','info'],capture_output=True,text=True,timeout=10,check=True)
            result['resources']={'npu_smi':check.stdout[:8192],
                'idle_physical_groups':check.stdout.count('No running processes found in NPU')}
        except (OSError,subprocess.SubprocessError) as exc:
            result['collection_errors'].append({'resource':'npu-smi','error':type(exc).__name__})
    result['collection_status']='partial' if result['collection_errors'] else 'collected'
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--project-root',type=Path,required=True)
    parser.add_argument('--run-id',required=True);parser.add_argument('--publish',action='store_true')
    args=parser.parse_args();value=collect(args.project_root,args.run_id)
    text=json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n'
    if args.publish:
        from opd.checkpoint import atomic_text
        atomic_text(args.project_root/'runs/status.json',text)
    print(text,end='')


if __name__=='__main__':main()
