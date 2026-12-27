"""One host entry for release creation, formal queue, eval-only and rescoring."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from opd.checkpoint import atomic_text
from opd.config import fingerprint
from opd.experiment_queue import ExperimentQueue
from opd.release import (prepare_release, verify_release, continue_experiment, continuation_sources,
                         continuation_replaced_methods, config_without_methods)
from opd.queue import experiment_queue_plan
from opd.host_resources import (lock_until, wait_until, execution_owner, prepare_lease,
                                labels_for, reclaim_owned, completed_response, create_owned, DockerProcess, read_lease)
from opd.env import environment, npu_devices

SETTINGS = environment()
ROOT = Path(SETTINGS['OPD_PROJECT_ROOT'])
IMAGE = SETTINGS['OPD_DOCKER_IMAGE']


def call(*args,timeout=30): return subprocess.check_output(args, text=True,timeout=timeout).strip()


def write(path, value): atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def owned_run(name):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,100}', name):
        raise ValueError('Invalid run name')
    path = ROOT/'runs'/name
    if path.is_symlink() or path.resolve().parent != (ROOT/'runs').resolve():
        raise ValueError('Run path escapes the project')
    return path


def static_manifest(release, config, purpose):
    return {'kind': 'opd_application', 'image': release['image'], 'release_id': release['release_id'],
        'project_commit': release['project_commit'], 'purpose': purpose, 'formal_training': purpose=='formal',
        'source_files': {name:digest for name,digest in release['files'].items() if name.endswith('.py')},
        'dependency_snapshots': {name:fingerprint(row) for name,row in release['dependencies'].items()},
        'configuration_sha256': fingerprint(config)}


def continuation_arguments(batch, release_path):
    """Use the existing formal queue after all three reevaluations complete."""
    options=batch.get('continue_training')
    if options is None:return None
    source=Path(batch['source_run']).resolve()
    if source!=owned_run(source.name).resolve():raise ValueError('Continuation must use the batch source run')
    arguments=['train','--resume','--run-id',source.name,'--release',str(release_path)]
    for key in ['continue_from','previous_acceptance_file','acceptance_file','acceptance_root','reuse_ar_gsm8k']:
        path=Path(options[key]).resolve()
        if not path.is_relative_to(ROOT.resolve()):raise ValueError('Continuation files must stay in the project')
        arguments+=['--'+key.replace('_','-'),str(path)]
    return arguments


def wait_machine(deadline):
    def remaining():
        seconds=deadline-time.monotonic()
        if seconds<=0:raise TimeoutError('Resource waiting deadline exceeded')
        return min(30.,seconds)
    def available():
        ids=call('docker','ps','-q',timeout=remaining()).splitlines()
        if ids:
            containers=json.loads(call('docker','inspect',*ids,timeout=remaining()))
            if any(device.get('PathOnHost','').startswith('/dev/davinci')
                   for container in containers for device in container['HostConfig'].get('Devices',[]) or []):return False
        return call('npu-smi','info',timeout=remaining()).count('No running processes found in NPU')==8
    wait_until(available,deadline)  # Read-only for unrelated jobs.


def run_container(release_path, release, config, request, *, deadline, queue):
    from verifier_host import run_pending_verifiers
    run = Path(request['run_root']); (run/'logs').mkdir(exist_ok=True)
    nonce = uuid.uuid4().hex[:12]; tag = request['task']['task_id']+'-'+nonce
    request_path = run/'logs'/('application-'+tag+'-request.json')
    response_path = run/'logs'/('application-'+tag+'-response.json')
    lease_path = run/'logs'/('application-'+tag+'-owner.json')
    request = dict(request, response_file=str(response_path),execution_lease=str(lease_path),execution_nonce=nonce)
    write(request_path, request)
    owner=execution_owner(request)
    runtime = ROOT/'.runtime/tmp'/('application-'+nonce); runtime.mkdir(parents=True)
    cpu = request['task']['kind']=='rescore' or request.get('prepare_only',False); image = release['image']
    original = next((v.partition('=')[2] for v in json.loads(call('docker','image','inspect',image))[0]['Config']['Env']
                     if v.startswith('PYTHONPATH=')), '')
    name = 'opd-application-'+nonce
    user = SETTINGS['OPD_CONTAINER_USER']
    command = ['docker','create','--name',name,'--network','none','--shm-size','12g',
        '--sysctl','net.ipv4.ip_local_reserved_ports=60000-60031',
        '--user',f'{os.getuid()}:{os.getgid()}','--workdir','/workspace',
        '-e','HOME=/tmp','-e',f'USER={user}','-e',f'LOGNAME={user}','-e','OMP_NUM_THREADS=1',
        '-e',f'OPD_PROJECT_ROOT={ROOT}',
        '-e','HF_HUB_OFFLINE=1','-e','VLLM_ENABLE_V1_MULTIPROCESSING=0','-e','VLLM_ASCEND_ENABLE_NZ=0',
        '-e','RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=',
        '-e','PYTHONPATH=/workspace/src:'+original,
        '--mount',f'type=bind,src={release_path},dst=/workspace,readonly',
        '--mount',f'type=bind,src={ROOT}/assets,dst={ROOT}/assets,readonly',
        '--mount',f'type=bind,src={ROOT}/runs,dst={ROOT}/runs',
        '--mount',f'type=bind,src={ROOT}/.runtime/handoffs,dst={ROOT}/.runtime/handoffs',
        '--mount',f'type=bind,src={ROOT}/env/harness,dst={ROOT}/env/harness,readonly',
        '--mount',f'type=bind,src={ROOT}/env/versions.lock.json,dst={ROOT}/env/versions.lock.json,readonly',
        '--mount',f'type=bind,src={runtime},dst=/tmp',
        '--mount','type=bind,src=/usr/local/Ascend/driver/lib64,dst=/usr/local/Ascend/driver/lib64,readonly']
    for key,value in labels_for(owner,nonce).items():command+=['--label',key+'='+value]
    for dependency in release['dependencies']:
        command += ['--mount',f'type=bind,src={release_path}/deps/{dependency},dst={ROOT}/code/{dependency},readonly']
    if cpu:
        command += ['-e','TORCH_DEVICE_BACKEND_AUTOLOAD=0','--entrypoint',str(ROOT/'env/harness/bin/python')]
    else:
        devices = npu_devices(SETTINGS['OPD_NPU_DEVICES'], config['resources']['npu_count'])
        command += ['--group-add',str(Path('/dev/davinci_manager').stat().st_gid),
            '-e','ASCEND_RT_VISIBLE_DEVICES='+','.join(devices),
            '--mount','type=bind,src=/etc/ascend_install.info,dst=/etc/ascend_install.info,readonly','--entrypoint','python3']
        for device in ['davinci_manager','devmm_svm','hisi_hdc']+[f'davinci{i}' for i in devices]:
            command += ['--device','/dev/'+device]
    command += [image,'/workspace/scripts/run_application_task.py',str(request_path)]
    write(run/'logs'/('application-'+tag+'-command.json'), command)
    execution=prepare_lease(lease_path,request,request_path,response_path,nonce)
    if queue is not None:queue.bind_execution(request['task']['task_id'],execution)  # Persist before Docker can create the process.
    started = time.monotonic(); code = None;process=None
    try:
        if time.monotonic()>=deadline:raise TimeoutError('Task deadline expired before container creation')
        with (run/'logs'/('application-'+tag+'.log')).open('w') as log, (run/'logs'/('npu-'+tag+'.jsonl')).open('w') as samples:
            start_command=create_owned(lease_path,owner,command,deadline=deadline)
            write(run/'logs'/('application-'+tag+'-start-command.json'),start_command)
            process = subprocess.Popen(start_command, stdout=log, stderr=subprocess.STDOUT)
            while process.poll() is None:
                if request['task'].get('method') == 'dopd-top16':
                    run_pending_verifiers(ROOT, image, run, runtime, release_path=release_path,
                                          dependencies=release['dependencies'],deadline=deadline,
                                          parent_execution={'lease_path':str(lease_path),'owner':owner})
                if not cpu:
                    remaining=deadline-time.monotonic()
                    if remaining<=0:raise TimeoutError('Task execution deadline exceeded')
                    samples.write(json.dumps({'time':time.time(),'npu_smi':call('npu-smi','info',timeout=min(30.,remaining))})+'\n'); samples.flush()
                if time.monotonic()>=deadline: raise TimeoutError('Task execution deadline exceeded')
                time.sleep(min(5.,max(0.,deadline-time.monotonic())))
            code = process.returncode
        final_container=DockerProcess().inspect(start_command[-1])
        if final_container is None or final_container['State']['Running']:
            raise RuntimeError('Container completion was not observed for the committed ID')
        if final_container['State']['ExitCode']!=0:code=final_container['State']['ExitCode']
        result = json.loads(response_path.read_text()) if response_path.exists() else None
        if code != 0 or result is None or result.get('passed') is not True:
            if result and result.get('error_type') in ['TimeoutError','ConnectionError']:
                raise TimeoutError('Transient runtime failure; inspect '+str(response_path))
            raise RuntimeError('Application task failed; inspect '+str(response_path if result else request_path))
        return result
    finally:
        cleanup_error=None
        try:reclaim_owned(lease_path,owner,expected_task=request['task'])
        except BaseException as exc:cleanup_error=exc
        finally:
            if process is not None and process.poll() is None:
                try:process.wait(timeout=30)
                except subprocess.TimeoutExpired:process.kill();process.wait(timeout=10)
            write(run/'logs'/('application-'+tag+'-exit.json'), {'exit_code':code,'wall_seconds':time.monotonic()-started,
                'requested_npus':0 if cpu else 16,'response_file':str(response_path),'ownership_record':str(lease_path),
                'cleanup_error':repr(cleanup_error) if cleanup_error else None})
        if cleanup_error is not None:raise RuntimeError('Task container cleanup failed; durable owner retained') from cleanup_error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['freeze','train','eval-only','rescore','eval-batch'])
    parser.add_argument('--release',type=Path)
    parser.add_argument('--plan',type=Path,help='Evaluation batch with per-task answer reuse sources')
    parser.add_argument('--prepare-only',action='store_true',help='Prepare answer/score completion marks without generation or scoring')
    parser.add_argument('--decoding-mode',choices=['ar_greedy','static_greedy','dynamic_greedy'])
    parser.add_argument('--run-id')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--continue-from',type=Path,help='Prior immutable release for an explicitly authorized full-state code upgrade')
    parser.add_argument('--previous-acceptance-file',type=Path)
    parser.add_argument('--selection',default='original-ar')
    parser.add_argument('--tasks',nargs='+')
    parser.add_argument('--doc-ids',type=int,nargs='+')
    parser.add_argument('--acceptance-file',type=Path)
    parser.add_argument('--acceptance-root',type=Path)
    parser.add_argument('--reuse-ar-gsm8k',type=Path)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--acceptance-probe',action='store_true')
    parser.add_argument('--deadline-seconds',type=int,default=86400)
    args = parser.parse_args()
    if (args.plan is not None or args.prepare_only) and args.command!='eval-batch':
        raise ValueError('--plan/--prepare-only require eval-batch')
    if (args.continue_from is not None or args.previous_acceptance_file is not None) and (
            args.command!='train' or not args.resume or args.continue_from is None or args.previous_acceptance_file is None):
        raise ValueError('Code continuation requires train --resume and both prior release and acceptance')
    if not 1 <= args.deadline_seconds <= 604800: raise ValueError('Use a finite task deadline of at most seven days')
    if not ROOT.is_absolute():
        raise ValueError('Set OPD_PROJECT_ROOT to an absolute directory')
    if args.command=='freeze':
        if not IMAGE:
            parser.error('Set OPD_DOCKER_IMAGE before freezing a release')
        (ROOT / '.runtime').mkdir(exist_ok=True)
        image_id = call('docker', 'image', 'inspect', '--format', '{{.Id}}', IMAGE)
        with lock_until(ROOT/'.runtime/scheduler.lock',time.monotonic()+args.deadline_seconds):
            release = prepare_release(ROOT,image_id); print(json.dumps({'release':str(release)}),flush=True)
        return
    if args.release is None: raise ValueError('An immutable release is required')
    release_path = args.release.resolve(strict=True)
    if release_path.parent != (ROOT/'code/releases').resolve() or release_path.name.startswith('.'):
        raise ValueError('Select a published release directly under project code/releases')
    if Path(__file__).resolve().parents[1] != release_path:
        # Re-exec from an immutable release with no private environment file.
        for key in ('OPD_PROJECT_ROOT', 'OPD_CONTAINER_USER', 'OPD_NPU_DEVICES'):
            os.environ[key] = SETTINGS[key]
        os.execv(sys.executable,[sys.executable,str(release_path/'scripts/run_experiment.py'),*sys.argv[1:]])
    release,config = verify_release(release_path,project_root=ROOT,verify_contents=False)
    if 'configuration_sha256' in release and Path(config['project_root']) != ROOT:
        raise ValueError('Use the project root recorded in the frozen release')
    if args.command=='train' and (args.doc_ids or args.tasks or args.acceptance_probe):
        raise ValueError('Formal training uses the complete frozen method/task plan')
    from opd.application import resolve_weight, verify_task_result, publish_experiment_summary
    purpose = 'formal' if args.command=='train' else ('acceptance' if args.acceptance_probe else args.command)
    manifest = static_manifest(release,config,purpose)
    previous=None
    if args.continue_from:
        prior_path=args.continue_from.resolve(strict=True)
        if prior_path.parent!=release_path.parent:raise ValueError('Prior release must be a published project release')
        prior_release,prior_config=verify_release(prior_path,project_root=ROOT,verify_contents=False)
        if prior_config!=config or prior_release['dependencies']!=release['dependencies']:
            raise ValueError('Code continuation cannot change experiment or backend dependencies')
        previous=(prior_path,prior_release,static_manifest(prior_release,config,purpose))
    name = args.run_id or (('qwen3-opd-' if args.command=='train' else args.command+'-')+
                          time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'-'+uuid.uuid4().hex[:6])
    (ROOT / '.runtime').mkdir(exist_ok=True)
    (ROOT / 'runs').mkdir(exist_ok=True)
    experiment = owned_run(name)
    # This lifetime lock prevents two host processes from keeping divergent
    # in-memory copies of the same queue between machine-lock boundaries.
    owner_path=ROOT/'.runtime'/('queue-owner.lock' if args.command=='train' else 'run-'+name+'.lock')
    with owner_path.open('a+') as owner_lock:
        fcntl.flock(owner_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.resume and not experiment.exists(): raise FileNotFoundError('No run to resume')
        if not args.resume and experiment.exists(): raise FileExistsError('Use a new run ID or explicit resume')
        if args.command=='train':
            plan = experiment_queue_plan(config)
            for task in plan['tasks']:
                if task['kind']=='baseline_evaluation':
                    task.update(selection='original-ar',weight_selection=resolve_weight('original-ar',config))
                    if task['task']=='gsm8k' and args.reuse_ar_gsm8k:
                        task['reuse_source']=str(args.reuse_ar_gsm8k.resolve(strict=True))
            queue_path=ROOT/'runs/queue.json'
        elif args.command=='eval-batch':
            from opd.evaluation.identity import decoding_options
            if args.plan is None:raise ValueError('eval-batch requires --plan')
            batch=json.loads(args.plan.read_text())
            tasks=[];selections={}
            for group in batch['groups']:
                if group['selection'] not in selections:selections[group['selection']]=resolve_weight(group['selection'],config)
                selection=selections[group['selection']]
                mode=decoding_options(group['decoding_mode'])['mode']
                if (mode=='ar_greedy')!=(selection['decoding']=='ar'):raise ValueError('Model and decoding mode differ')
                label=group['id']
                if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,60}',label):raise ValueError('Invalid batch group ID')
                if any(row['task_id']==label for row in tasks):raise ValueError('Duplicate batch group ID')
                tasks.append({'kind':'evaluation','task_id':label,'depends_on':[],
                    'tasks':config['evaluation']['tasks'],'selection':group['selection'],'weight_selection':selection,
                    'decoding_mode':mode,'reuse_sources':group.get('reuse_sources',{}),'doc_ids':None})
            if {t['decoding_mode'] for t in tasks}!={'ar_greedy','static_greedy','dynamic_greedy'} or len(tasks)!=3:
                raise ValueError('The reevaluation batch requires AR and two diffusion modes')
            static, dynamic = (next(t['weight_selection'] for t in tasks if t['decoding_mode'] == mode)
                               for mode in ('static_greedy', 'dynamic_greedy'))
            batch_method = static['method']
            final_round = config['training']['final_round']
            if static != dynamic or batch_method not in config['methods'] or static['round'] != final_round:
                raise ValueError('Both diffusion modes must use the same final checkpoint')
            if batch.get('source_run'):
                source=Path(batch['source_run']).resolve(strict=True)
                if source.parent!=(ROOT/'runs').resolve():raise ValueError('Batch source must be an existing project run')
                expected = source / batch_method / 'checkpoints' / f'global_step_{final_round}'
                if any(Path(t['selection']).resolve()!=expected for t in tasks if t['decoding_mode']!='ar_greedy'):
                    raise ValueError('Reevaluation checkpoint does not belong to its source experiment')
            plan={'schema_version':1,'tasks':tasks,'max_retries':config['evaluation']['retries'],
                  'continue_training':batch.get('continue_training')}
            continuation=continuation_arguments(batch,release_path)
            if continuation and not args.prepare_only:
                state=json.loads((ROOT/'runs/queue.json').read_text())
                if state['identity']['experiment_id']!=Path(batch['source_run']).name:
                    raise ValueError('Formal queue belongs to a different experiment')
                if any(row['state'] in ['running','paused'] for row in state['tasks']):
                    raise ValueError('Resolve the interrupted formal queue before starting the batch')
            queue_path=experiment/'submission.json'
        else:
            if args.command=='rescore':
                if args.source is None: raise ValueError('Rescore needs an existing result directory')
                source=args.source.resolve(strict=True);source_manifest=json.loads((source/'manifest.json').read_text())
                task={'kind':'rescore','source':str(source),'task':source_manifest['task']}
            else:
                names=args.tasks or config['evaluation']['tasks']
                if not names or len(set(names))!=len(names) or not set(names)<=set(config['evaluation']['tasks']):
                    raise ValueError('Unknown or duplicated evaluation tasks')
                if args.doc_ids is not None and len(args.doc_ids)<16 and not args.acceptance_probe:
                    raise ValueError('A device acceptance subset must give every NPU a real question')
                task={'kind':'evaluation','tasks':names,'selection':args.selection,
                      'weight_selection':resolve_weight(args.selection,config),'doc_ids':args.doc_ids}
                if args.decoding_mode:task['decoding_mode']=args.decoding_mode
            task.update(task_id=fingerprint({'run_id':name,'spec':task})[:24],depends_on=[])
            plan={'schema_version':1,'tasks':[task],
                  'max_retries':0 if args.acceptance_probe else config['evaluation']['retries']}
            queue_path=experiment/'submission.json'
        experiment.mkdir(exist_ok=True);(ROOT/'.runtime/handoffs').mkdir(exist_ok=True)
        owner={'experiment_id':name,'release_id':release['release_id'],'configuration_sha256':fingerprint(config),'purpose':purpose}
        if previous:
            with lock_until(ROOT/'.runtime/scheduler.lock',time.monotonic()+args.deadline_seconds):
                continue_experiment(experiment,queue_path,previous[2],manifest,config,
                                    previous_acceptance=args.previous_acceptance_file)
        admitted={release['release_id']:(release_path,release,manifest)}
        acceptances={release['release_id']:args.acceptance_file}
        baseline=admitted[release['release_id']]
        replaced=continuation_replaced_methods(experiment,manifest)
        comparable_config=config_without_methods(config,replaced) if replaced else config
        for source,source_acceptance in continuation_sources(experiment,manifest):
            source_path=release_path.parent/source['release_id'][:16]
            source_release,source_config=verify_release(source_path,project_root=ROOT,verify_contents=False)
            comparable_source=config_without_methods(source_config,replaced) if replaced else source_config
            if comparable_source!=comparable_config or static_manifest(source_release,source_config,purpose)!=source:
                raise ValueError('Admitted historical release no longer matches its publication')
            baseline=(source_path,source_release,source)
            admitted[source['release_id']]=baseline
            acceptances[source['release_id']]=source_acceptance
        queue=ExperimentQueue(queue_path,plan,owner,resume=args.resume)
        # Completed tasks are durable queue state; verify new results when published.
        def task_release(task):
            return (release_path,release,manifest)
        def task_request(task,number,selected_manifest=None):
            run=experiment/task['method'] if args.command=='train' else (experiment/task['task_id'] if args.command=='eval-batch' else experiment)
            selected_manifest=selected_manifest or task_release(task)[2]
            handoff=name+'-'+task.get('method','eval')
            if len(admitted)>1 and selected_manifest==manifest:handoff+='-'+release['release_id'][:8]
            acceptance_path=acceptances[selected_manifest['release_id']]
            return {'configuration_sha256':selected_manifest.get('configuration_sha256',fingerprint(config)),
                'runtime_manifest':selected_manifest,'purpose':purpose,
                'run_id':name+'-'+task['method'] if args.command=='train' else (name+'-'+task['task_id'] if args.command=='eval-batch' else name),'run_root':str(run),
                'handoff_root':str(ROOT/'.runtime/handoffs'/handoff),'task':task,
                'resume':args.resume or number>1,
                'acceptance_file':str(acceptance_path) if acceptance_path else None,
                'acceptance_root':str(args.acceptance_root) if args.acceptance_root else None}
        if args.prepare_only:
            progress={}
            with lock_until(ROOT/'.runtime'/('cpu-'+name+'.lock'),time.monotonic()+args.deadline_seconds):
                for task in plan['tasks']:
                    request=task_request(task,1);request['prepare_only']=True
                    Path(request['run_root']).mkdir(exist_ok=True)
                    result=run_container(release_path,release,config,request,
                        deadline=time.monotonic()+args.deadline_seconds,queue=None)
                    progress[task['task_id']]={key:{k:v for k,v in value.items() if k!='documents'}
                        for key,value in result['progress'].items()}
            write(experiment/'preparation.json',progress)
            print(json.dumps({'run_id':name,'prepared':progress,'queue_state':queue.state['state']}),flush=True)
            return
        def attempt_owner(task,execution):
            recorded=json.loads(Path(execution['lease_path']).read_text())['owner']['release_id']
            if recorded not in admitted:raise ValueError('Execution lease belongs to an unadmitted release')
            return execution_owner(task_request(task,1,admitted[recorded][2]))
        def recover_attempt(task,execution):
            if execution is None:return None  # Host stopped before it could create a container.
            expected=attempt_owner(task,execution)
            lease=reclaim_owned(execution['lease_path'],expected,expected_task=task)
            return completed_response(lease,task,lambda spec,result:verify_task_result(spec,result,config))
        def sweep_revoked_creations():
            for row in queue.state['tasks']:
                for attempt in row['attempts']:
                    execution=attempt.get('execution')
                    if execution is None:continue
                    expected=attempt_owner(row['spec'],execution)
                    lease=read_lease(execution['lease_path'],expected,expected_task=row['spec'])
                    children=[read_lease(child['lease_path'],child['owner']) for child in lease['children']]
                    if any(value['state'] in ['revoked_pending_create','cleanup_failed'] for value in [lease,*children]):
                        reclaim_owned(execution['lease_path'],expected,expected_task=row['spec'])
        reconciled=False
        while True:
            # Release this lock after each task/segment so an independently queued
            # eval-only process can acquire the same resource owner at a boundary.
            lock_path=ROOT/'.runtime'/('cpu-'+name+'.lock' if args.command=='rescore' else 'scheduler.lock')
            deadline=time.monotonic()+args.deadline_seconds  # Includes lock and resource waiting.
            with lock_until(lock_path,deadline):
                sweep_revoked_creations()
                if not reconciled:
                    queue.recover_interrupted(recover_attempt);reconciled=True
                task=queue.next_task()
                if task is None: break
                if args.command!='rescore': wait_machine(deadline)
                selected_path,selected_release,_=task_release(task)
                number=queue.begin(task['task_id'])
                request=task_request(task,number);run=Path(request['run_root'])
                run.mkdir(exist_ok=True)
                try:
                    result=run_container(selected_path,selected_release,config,request,deadline=deadline,queue=queue)
                    queue.finish(task['task_id'],result)
                except BaseException as exc:
                    retry=queue.fail(task['task_id'],repr(exc),transient=isinstance(exc,(TimeoutError,subprocess.TimeoutExpired)))
                    if not retry: raise
            print(json.dumps({'task_id':task['task_id'],'queue_state':queue.state['state'],'attempt':number}),flush=True)
        if args.command=='train': publish_experiment_summary(experiment,queue,config)
        if args.command=='eval-batch' and queue.state['state']=='completed':
            from opd.evaluation.results import publish_comparison
            modes={row['spec']['decoding_mode']:{key:Path(value['path']).parent
                for key,value in row['result']['value']['summaries'].items()} for row in queue.state['tasks']}
            publish_comparison(experiment/'final_summary.json',modes,config,method=batch_method, round_number=final_round)
            if batch.get('source_run'):
                source=Path(batch['source_run']).resolve(strict=True)
                if source.parent!=(ROOT/'runs').resolve():raise ValueError('Batch source must be an existing project run')
                write(source/'reevaluation.json',{'result_root':str(experiment)})
        print(json.dumps({'run_id':name,'queue_state':queue.state['state'],'result_root':str(experiment)}),flush=True)
        if args.command=='eval-batch' and queue.state['state']=='completed' and continuation:
            owner_lock.close()
            os.execv(sys.executable,[sys.executable,str(release_path/'scripts/run_experiment.py'),*continuation,
                                    '--deadline-seconds',str(args.deadline_seconds)])


if __name__=='__main__': main()
