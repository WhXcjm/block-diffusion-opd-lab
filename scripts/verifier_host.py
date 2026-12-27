"""Host-owned CPU verifier jobs; isolate RLIMIT_NPROC from Ray's user threads."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import uuid

from opd.host_resources import (execution_owner,prepare_lease,read_lease,register_child,labels_for,
                                create_owned,reclaim_owned,DockerProcess,container_name)


VERIFIER_UID=65534


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def publish(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w',encoding='utf8') as stream:
        json.dump(value,stream,ensure_ascii=False,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)


def checked_job(evidence,path):
    path=Path(path);job=json.loads(path.read_text())
    if not re.fullmatch(r'verifier-[0-9]{6}(?:-a[0-9]+)?(?:-preflight)?-job.json',path.name):raise ValueError('Invalid verifier job name')
    tag=path.name.removesuffix('-job.json')
    if job.get('request_file')!=tag+'-request.json' or job.get('response_file')!=tag+'-response.json':
        raise ValueError('Verifier job escaped its own request/response names')
    request=Path(evidence)/'logs'/job['request_file']
    if request.is_symlink() or digest(request)!=job['request_sha256']:raise ValueError('Verifier request changed')
    return job,tag,request


def run_pending_verifiers(root, image, evidence, runtime, *, release_path=None, dependencies=None,
                          deadline=None, parent_execution):
    root=Path(root);evidence=Path(evidence);runtime=Path(runtime)
    parent=read_lease(parent_execution['lease_path'],parent_execution['owner'])
    base=parent['owner']
    if parent['state']!='start_authorized':raise RuntimeError('Verifier parent has been revoked')
    if base['run_root']!=str(evidence.resolve()) or base['image']!=image:raise ValueError('Verifier parent/runtime changed')
    # The caller owns this run. Clear only its previous verifier executions,
    # before checking the shared UID; unrelated UID users remain untouched.
    for prior in sorted((evidence/'logs').glob('application-verify-*-owner.json')):
        saved=json.loads(prior.read_text());owner=saved['owner']
        # A repaired run may contain children from its previous code release.
        # Reclaim with each child's recorded owner, not the new release identity.
        if owner['role']!='verifier' or any(owner[k]!=base[k] for k in
                ['run_id','run_root','image','configuration_sha256']):
            raise ValueError('Verifier cleanup encountered a different run identity')
        reclaim_owned(prior,owner)
    for path in sorted((evidence/'logs').glob('verifier-*-job.json')):
        receipt=path.with_name(path.name.removesuffix('-job.json')+'-job-result.json')
        if receipt.exists():continue
        job,tag,request=checked_job(evidence,path);started=time.monotonic()
        result={'request_sha256':job['request_sha256'],'passed':False,'npu_devices':0,
                'execution':'isolated_cpu_sibling_container','uid':VERIFIER_UID,'rlimit_nproc':32}
        nonce=uuid.uuid4().hex[:12];lease_path=None;owner=None
        try:
            # RLIMIT_NPROC counts threads by real UID across containers. Refuse
            # to share this UID with another job, rather than raising its limit.
            users=subprocess.check_output(['ps','-eLo','uid='],text=True,timeout=30).split()
            if str(VERIFIER_UID) in users:raise RuntimeError('CPU verifier UID is already in use')
            output=runtime/(tag+'-'+nonce+'-output');output.mkdir(mode=0o770);output.chmod(0o770)
            task_id='verify-'+tag;prefix='application-'+task_id+'-'+nonce
            request_path=evidence/'logs'/(prefix+'-request.json')
            lease_path=evidence/'logs'/(prefix+'-owner.json')
            owned_request={'run_id':base['run_id'],'run_root':base['run_root'],
                'configuration_sha256':base['configuration_sha256'],
                'runtime_manifest':{'release_id':base['release_id'],'image':image},'execution_role':'verifier',
                'task':{'task_id':task_id,'kind':'verifier','request_sha256':job['request_sha256']},
                'execution_nonce':nonce,'execution_lease':str(lease_path),
                'parent_execution':parent_execution,'verifier_request':'/evidence/logs/'+request.name,
                'verifier_output':'/verifier-output/result.json'}
            publish(request_path,owned_request);owner=execution_owner(owned_request)
            prepare_lease(lease_path,owned_request,request_path,evidence/'logs'/(prefix+'-response.json'),nonce)
            register_child(parent_execution['lease_path'],lease_path,parent_execution['owner'])
            command=['docker','create','--name',container_name(owner,nonce),'--network','none','--pids-limit','32',
                '--memory','4g','--cpus','2','--shm-size','256m','--cap-drop','ALL','--security-opt','no-new-privileges',
                '--user',f'{VERIFIER_UID}:{os.getgid()}','--workdir','/workspace',
                '-e','HOME=/tmp','-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1',
                '-e','TOKENIZERS_PARALLELISM=false','-e','TORCH_DEVICE_BACKEND_AUTOLOAD=0',
                '-e','HF_HUB_OFFLINE=1','-e','PYTHONPATH=/workspace/src',
                '-e',f'OPD_PROJECT_ROOT={root}',
                '--mount',f'type=bind,src={root}/code,dst={root}/code,readonly',
                '--mount',f'type=bind,src={root}/code/opd,dst=/workspace,readonly',
                '--mount',f'type=bind,src={root}/assets,dst={root}/assets,readonly',
                '--mount',f'type=bind,src={root}/env/harness,dst={root}/env/harness,readonly',
                '--mount',f'type=bind,src={evidence},dst=/evidence,readonly',
                '--mount',f'type=bind,src={evidence},dst={evidence},readonly',
                '--mount',f'type=bind,src={output},dst=/verifier-output',
                '--mount','type=bind,src=/usr/local/Ascend/driver/lib64,dst=/usr/local/Ascend/driver/lib64,readonly',
                '--entrypoint',str(root/'env/harness/bin/python'),image,'/workspace/scripts/run_owned_verifier.py',
                str(request_path)]
            index=command.index('--entrypoint')
            labels=[]
            for key,value in labels_for(owner,nonce).items():labels+=['--label',key+'='+value]
            command[index:index]=labels
            if release_path is not None:
                project_mount=f'type=bind,src={root}/code/opd,dst=/workspace,readonly'
                command[command.index(project_mount)]=f'type=bind,src={release_path},dst=/workspace,readonly'
                root_mount=f'type=bind,src={root}/code,dst={root}/code,readonly'
                index=command.index(root_mount)-1;del command[index:index+2]
                index=command.index('--entrypoint')
                mounts=[]
                for dependency in dependencies:
                    mounts+=['--mount',f'type=bind,src={release_path}/deps/{dependency},dst={root}/code/{dependency},readonly']
                command[index:index]=mounts
            with path.with_name(tag+'.log').open('w') as log:
                end=min(time.monotonic()+300,deadline) if deadline is not None else time.monotonic()+300
                start_command=create_owned(lease_path,owner,command,deadline=end)
                publish(path.with_name(prefix+'-command.json'),{'create':command,'start':start_command})
                timeout=end-time.monotonic()
                if timeout<=0:raise TimeoutError('Parent task execution deadline exceeded')
                subprocess.run(start_command,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=timeout)
                container=DockerProcess().inspect(start_command[-1])
                if container is None or container['State']['Running'] or container['State']['ExitCode']!=0:
                    raise RuntimeError('Owned verifier did not complete successfully')
            response=output/'result.json'
            if response.is_symlink():raise ValueError('Verifier response is a symlink')
            value=json.loads(response.read_text());target=path.with_name(job['response_file'])
            publish(target,value);result.update(passed=True,response_sha256=digest(target))
        except Exception as exc:result['error']=repr(exc)
        finally:
            cleanup_error=None
            if lease_path is not None and lease_path.exists():
                try:reclaim_owned(lease_path,owner)
                except Exception as exc:cleanup_error=exc;result.update(passed=False,cleanup_error=repr(exc))
            result.update(seconds=time.monotonic()-started,ownership_record=str(lease_path) if lease_path else None)
            publish(receipt,result)
            if cleanup_error is not None:raise RuntimeError('CPU verifier cleanup did not finish') from cleanup_error
