"""Finite host waits and durable ownership of one task's Docker process."""
from contextlib import contextmanager
import json
from pathlib import Path
import re
import subprocess
import time

from .checkpoint import atomic_text
from .config import fingerprint
from .data import file_sha256


def wait_until(available, deadline, *, now=time.monotonic, sleep=time.sleep):
    while True:
        remaining=deadline-now()
        if remaining<=0:raise TimeoutError('Resource waiting deadline exceeded')
        if available():return
        sleep(min(1.,remaining))


@contextmanager
def lock_until(path, deadline):
    import fcntl
    with Path(path).open('a+') as handle:
        def acquire():
            try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);return True
            except BlockingIOError:return False
        wait_until(acquire,deadline)
        try:yield
        finally:fcntl.flock(handle,fcntl.LOCK_UN)


def execution_owner(request):
    return {'run_id':request['run_id'],'run_root':str(Path(request['run_root']).resolve()),
        'release_id':request['runtime_manifest']['release_id'],'image':request['runtime_manifest']['image'],
        'configuration_sha256':request['configuration_sha256'],'task_id':request['task']['task_id'],
        'role':request.get('execution_role','application')}


def container_name(owner,nonce):
    if owner['role'] not in ['application','verifier']:raise ValueError('Unknown owned container role')
    return 'opd-'+owner['role']+'-'+nonce


def _write_lease(path, value):
    body={k:v for k,v in value.items() if k!='record_sha256'}
    atomic_text(path,json.dumps(dict(body,record_sha256=fingerprint(body)),sort_keys=True,indent=2)+'\n')


def prepare_lease(path, request, request_path, response_path, nonce):
    if not re.fullmatch(r'[0-9a-f]{12}',nonce):raise ValueError('Invalid execution nonce')
    owner=execution_owner(request)
    value={'schema_version':2,'owner':owner,'nonce':nonce,
        'container_name':container_name(owner,nonce),'request_path':str(Path(request_path).resolve()),
        'request_sha256':file_sha256(request_path),'response_path':str(Path(response_path).resolve()),
        'state':'prepared','container_id':None,'children':[],
        'created_at_unix':time.time(),'creation_attempted':False}
    if Path(path).exists():raise FileExistsError('An execution ownership record cannot be replaced')
    _write_lease(path,value)
    read_lease(path,value['owner'],expected_task=request['task'])
    return {'lease_path':str(Path(path).resolve())}


def read_lease(path, owner, *, expected_task=None):
    path=Path(path).resolve();root=Path(owner['run_root']).resolve();value=json.loads(path.read_text())
    body={k:v for k,v in value.items() if k!='record_sha256'}
    if (value.get('schema_version')!=2 or fingerprint(body)!=value.get('record_sha256')
            or value['owner']!=owner or not re.fullmatch(r'[0-9a-f]{12}',value['nonce'])):
        raise ValueError('Execution ownership identity changed')
    tag='application-'+owner['task_id']+'-'+value['nonce']
    if (path!=root/'logs'/(tag+'-owner.json') or value['container_name']!=container_name(owner,value['nonce'])
            or Path(value['request_path']).resolve()!=root/'logs'/(tag+'-request.json')
            or Path(value['response_path']).resolve()!=root/'logs'/(tag+'-response.json')):
        raise ValueError('Execution record paths escaped their owned task')
    request=json.loads(Path(value['request_path']).read_text())
    if file_sha256(value['request_path'])!=value['request_sha256'] or execution_owner(request)!=owner:
        raise ValueError('Execution request no longer matches its durable intent')
    if expected_task is not None and request['task']!=expected_task:
        raise ValueError('Execution request task differs from the frozen queue')
    return value


def labels_for(owner, nonce):
    return {'io.dopd.owner':fingerprint(owner),'io.dopd.launch':nonce}


def _check_container(value,container):
    owner=value['owner'];labels=container['Config'].get('Labels') or {}
    if (container['Name']!='/'+value['container_name'] or container['Image']!=owner['image']
            or any(labels.get(k)!=v for k,v in labels_for(owner,value['nonce']).items())
            or value['container_id'] is not None and value['container_id']!=container['Id']):
        raise ValueError('Refusing to modify a container with different ownership')


def register_child(parent_path,child_path,owner):
    parent=read_lease(parent_path,owner)
    if parent['state']!='start_authorized':raise RuntimeError('Parent execution is no longer authorized')
    child=json.loads(Path(child_path).read_text());read_lease(child_path,child['owner'])
    if (child['owner']['role']!='verifier' or any(child['owner'][k]!=owner[k] for k in
            ['run_id','run_root','release_id','image','configuration_sha256'])):
        raise ValueError('Verifier belongs to a different parent run')
    reference={'lease_path':str(Path(child_path).resolve()),'owner':child['owner']}
    if reference not in parent['children']:parent['children'].append(reference);_write_lease(parent_path,parent)


def assert_start_permitted(request):
    """Container entry checks revocation before importing any model runtime."""
    owner=execution_owner(request);value=read_lease(request['execution_lease'],owner,expected_task=request['task'])
    if value['nonce']!=request['execution_nonce'] or value['state']!='start_authorized' or value['container_id'] is None:
        raise RuntimeError('Execution startup permission was revoked or never committed')
    if request.get('parent_execution') is not None:
        parent=request['parent_execution'];record=read_lease(parent['lease_path'],parent['owner'])
        expected={'lease_path':str(Path(request['execution_lease']).resolve()),'owner':owner}
        if record['state']!='start_authorized' or expected not in record['children']:
            raise RuntimeError('Verifier parent execution was revoked')
    return value


class DockerProcess:
    def create(self,command,timeout):
        if command[:2]!=['docker','create'] or '--rm' in command:raise ValueError('Use create-only with explicit lifetime')
        result=subprocess.run(command,capture_output=True,text=True,timeout=timeout,check=True)
        identity=result.stdout.strip()
        if not re.fullmatch(r'[0-9a-f]{64}',identity):raise ValueError('Docker did not return an immutable container ID')
        return identity

    def inspect(self,name):
        result=subprocess.run(['docker','inspect',name],capture_output=True,text=True,timeout=30)
        if result.returncode:
            if 'No such object:' in result.stderr or 'No such container:' in result.stderr:return None
            result.check_returncode()
        rows=json.loads(result.stdout)
        if len(rows)!=1:raise ValueError('Expected exactly one task container')
        return rows[0]

    def remove(self,container_id):
        # Remove even a stopped/created object: a delayed start by this exact
        # immutable ID must fail instead of reviving it after a stop.
        subprocess.run(['docker','rm','--force',container_id],capture_output=True,timeout=30)
        if self.inspect(container_id) is not None:raise RuntimeError('Owned task container was not removed')


def create_owned(path,owner,command,*,deadline,docker=None):
    docker=docker or DockerProcess();value=read_lease(path,owner)
    if value['state']!='prepared':raise RuntimeError('Execution cannot issue a second create request')
    if command[:2]!=['docker','create'] or '--rm' in command:raise ValueError('Creation must never implicitly start')
    if time.monotonic()>=deadline:raise TimeoutError('Container creation deadline exceeded')
    value.update(state='creating',creation_attempted=True);_write_lease(path,value)
    identity=docker.create(command,min(120.,deadline-time.monotonic()))
    # Recovery can revoke an in-flight create. A late response must never
    # restore startup permission or be turned into an implicit docker run.
    value=read_lease(path,owner)
    if value['state']!='creating':
        reclaim_owned(path,owner,docker=docker)
        raise RuntimeError('Execution was revoked while Docker was creating it')
    container=docker.inspect(identity)
    if container is None:raise RuntimeError('New container disappeared before startup authorization')
    _check_container(value,container)
    if container['State']['Running']:raise RuntimeError('Create unexpectedly started a container')
    value.update(container_id=identity,state='start_authorized');_write_lease(path,value)
    return ['docker','start','--attach',identity]


def reclaim_owned(path, owner, *, expected_task=None, docker=None):
    """Caller holds the machine lock and this run's lifetime owner lock."""
    value=read_lease(path,owner,expected_task=expected_task);docker=docker or DockerProcess()
    if (value['state']=='released' and not value['children']
            and (value['container_id'] is not None or not value['creation_attempted'])):return value
    unresolved_create=value['creation_attempted'] and value['container_id'] is None
    value['state']='revoked';_write_lease(path,value)  # Fence startup before querying Docker.
    errors=[];causes=[]
    for child in value['children']:
        try:
            child_owner=child['owner']
            if (child_owner['role']!='verifier' or any(child_owner[k]!=owner[k] for k in
                    ['run_id','run_root','release_id','image','configuration_sha256'])):
                raise ValueError('Child ownership changed')
            reclaim_owned(child['lease_path'],child_owner,docker=docker)
        except Exception as exc:errors.append(repr(exc));causes.append(exc)
    try:
        container=docker.inspect(value['container_name'])
        if container is not None:
            _check_container(value,container)
            value['container_id']=container['Id'];value['last_container_state']={k:container['State'].get(k) for k in
                ['Running','StartedAt','FinishedAt','ExitCode','OOMKilled']}
            _write_lease(path,value);docker.remove(container['Id']);unresolved_create=False
    except Exception as exc:errors.append(repr(exc));causes.append(exc)
    value['state']='cleanup_failed' if errors else ('revoked_pending_create' if unresolved_create else 'released')
    value['cleanup_errors']=errors;value['cleanup_at_unix']=time.time();_write_lease(path,value)
    if errors:raise causes[0]
    return value


def completed_response(value, task, verify_result):
    path=Path(value['response_path'])
    if not path.exists():return None
    result=json.loads(path.read_text())
    if result.get('passed') is not True:return None
    if result.get('task_id')!=task['task_id']:raise ValueError('Completed execution response belongs to another task')
    verify_result(task,result)
    return result
