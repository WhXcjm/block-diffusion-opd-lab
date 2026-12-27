"""Freeze reused source copies and verify their contents before a task starts."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import uuid
import copy

from .checkpoint import atomic_text, sync_directory
from .config import fingerprint, load
from .data import file_sha256

GIT_SOURCE_SETTINGS = ('core.autocrlf', 'core.eol', 'core.filemode')


def checkpoint_source_identity(checkpoint, target_identity, continuations):
    """Resolve an unchanged full checkpoint through explicitly admitted code repairs."""
    source = checkpoint['progress']['run_identity']; identity = source
    for row in continuations:
        if row['source_identity'] != identity or row['checkpoint_id'] != checkpoint['checkpoint_id']:
            continue
        target = row['target_identity']
        if (row['optimizer_step'] != checkpoint['progress']['optimizer_step']
                or {k:v for k,v in identity.items() if k!='code_sha256'}
                   != {k:v for k,v in target.items() if k!='code_sha256'}):
            raise ValueError('Checkpoint continuation changes state progress or experiment identity')
        identity = target
    if identity != target_identity:
        raise ValueError('Checkpoint code change has no admitted full-state continuation')
    return source


def config_without_methods(config, methods):
    remaining = copy.deepcopy(config)
    for method in methods:
        remaining['method_configs'].pop(method, None)
    return remaining


def _continuation_chain(directory, manifest):
    directory=Path(directory);target=manifest;seen={target['release_id']};sources=[]
    replaced_methods = set()
    while True:
        record=directory/('continuation-'+target['release_id'][:16]+'.json')
        if not record.exists():
            baseline=directory/'original-ar/manifest.json'
            if baseline.exists():
                original=json.loads(baseline.read_text(encoding='utf8'));original.pop('run_id',None)
                if original!=target:
                    raise ValueError('Continuation release chain is incomplete at the original AR baseline')
            elif sources:
                raise ValueError('Continuation release chain has no original AR baseline')
            return sources, replaced_methods
        transaction=json.loads(record.read_text(encoding='utf8'));header=transaction['identity']
        source=header['source_manifest']
        replaced = (transaction.get('replaced_methods') or ()
                    if transaction.get('policy') == 'method-config-replacement' else ())
        shared_fields = ['image', 'dependency_snapshots']
        if not replaced:
            shared_fields.append('configuration_sha256')
        if (transaction.get('applied') is not True or header['target_manifest']!=target
                or source['release_id'] in seen
                or any(source[key]!=target[key] for key in shared_fields)):
            raise ValueError('Continuation release chain is incomplete or incompatible')
        sources.append((source,header['previous_acceptance']))
        replaced_methods.update(replaced)
        seen.add(source['release_id']);target=source


def continuation_sources(directory, manifest):
    """Read the admitted release chain, newest first, retaining each acceptance."""
    return _continuation_chain(directory, manifest)[0]


def continuation_replaced_methods(directory, manifest):
    return _continuation_chain(directory, manifest)[1]


def replace_method_experiment(directory, queue_path, backup_root, old_manifest, new_manifest,
                              old_config, new_config, *, method, previous_acceptance, handoff_roots=()):
    """Back up one method and reset its queue tasks while the operator holds both scheduler locks."""
    directory = Path(directory).resolve()
    queue_path = Path(queue_path).resolve()
    backup_root = Path(backup_root).resolve()
    if (config_without_methods(old_config, [method]) != config_without_methods(new_config, [method])
            or old_manifest['image'] != new_manifest['image']
            or old_manifest['dependency_snapshots'] != new_manifest['dependency_snapshots']):
        raise ValueError('Method replacement requires unchanged configuration outside that method and unchanged dependencies')
    queue = json.loads(queue_path.read_text(encoding='utf8'))
    if (queue['identity']['release_id'] != old_manifest['release_id']
            or any(row['state'] == 'running' for row in queue['tasks'])):
        raise ValueError('Method replacement requires an idle queue on the source release')

    backup_root.mkdir(parents=True)
    shutil.copy2(queue_path, backup_root/'queue-before-replace.json')
    summary = directory/'summary.json'
    if summary.is_file():
        shutil.move(summary, backup_root/'summary-before-replace.json')
    for path in [directory/method, *map(Path, handoff_roots)]:
        if path.is_dir():
            shutil.move(path, backup_root/path.name)

    reset_ids = set()
    for row in queue['tasks']:
        if row['spec'].get('method') == method or any(dep in reset_ids for dep in row['spec'].get('depends_on', ())):
            reset_ids.add(row['spec']['task_id'])
            row.update(state='pending', attempts=[], result=None)
            row.pop('repairs', None)
    queue['identity'].update(release_id=new_manifest['release_id'],
                             configuration_sha256=new_manifest['configuration_sha256'])
    queue['plan']['configuration_sha256'] = new_manifest['configuration_sha256']
    queue['state'] = 'paused' if any(row['state'] == 'paused' for row in queue['tasks']) else 'ready'
    atomic_text(queue_path, json.dumps(queue, ensure_ascii=False, indent=2)+'\n')

    record = directory/f'continuation-{new_manifest["release_id"][:16]}.json'
    transaction = {'schema_version': 1, 'applied': True, 'policy': 'method-config-replacement',
                   'replaced_methods': [method], 'backup_root': str(backup_root),
                   'identity': {'source_manifest': old_manifest, 'target_manifest': new_manifest,
                                'previous_acceptance': str(previous_acceptance), 'queue_path': str(queue_path)}}
    atomic_text(record, json.dumps(transaction, ensure_ascii=False, indent=2)+'\n')
    return record


def continue_experiment(directory,queue_path,old_manifest,new_manifest,config,*,previous_acceptance):
    """Admit an explicit code-only upgrade at a complete, evaluated save boundary.

    The host owns both scheduler locks. A durable before/after record makes the
    small journal/manifest migration restartable and preserves the old version.
    Full MM payloads and all evaluation outputs remain immutable.
    """
    from .controller import checked_checkpoint
    directory=Path(directory).resolve();queue_path=Path(queue_path).resolve()
    if (old_manifest['configuration_sha256']!=fingerprint(config)
            or new_manifest['configuration_sha256']!=fingerprint(config)
            or old_manifest['image']!=new_manifest['image']
            or old_manifest['dependency_snapshots']!=new_manifest['dependency_snapshots']
            or old_manifest['release_id']==new_manifest['release_id']):
        raise ValueError('Continuation requires unchanged configuration, dependencies and state format')
    record=directory/('continuation-'+new_manifest['release_id'][:16]+'.json')
    header={'source_manifest':old_manifest,'target_manifest':new_manifest,
            'previous_acceptance':str(previous_acceptance),'queue_path':str(queue_path)}
    if record.exists():
        transaction=json.loads(record.read_text(encoding='utf8'))
        if transaction['identity']!=header:raise ValueError('Continuation admission identity changed')
    else:
        queue=json.loads(queue_path.read_text(encoding='utf8'))
        if (queue['identity']['release_id']!=old_manifest['release_id']
                or queue['identity']['experiment_id']!=directory.name
                or queue['identity']['configuration_sha256']!=fingerprint(config)
                or any(t['state'] in ['running','paused'] for t in queue['tasks'])):
            raise ValueError('Finish the interrupted evaluation/queue boundary before upgrading')
        changes=[]
        for method in config['methods']:
            run=directory/method;path=run/'controller.json'
            if not path.exists():continue
            state=json.loads(path.read_text(encoding='utf8'));checkpoint=state['checkpoint']
            initial=(checkpoint is None and all(state[key]==0 for key in
                     ['completed_round','optimizer_step','sample_position']))
            if initial:
                pending=state['pending']
                if (state['evaluations'] or state.get('metrics_to_publish')
                        or state['weights']['sha256']!=state['identity']['initial_weights_sha256']
                        or any((run/'checkpoints').iterdir())
                        or (pending is not None and (pending['round']!=1
                            or pending['input_checkpoint'] is not None or 'save' in pending
                            or pending['input_weights']!=state['weights']))):
                    raise ValueError('Initial continuation needs zero progress and no published training state')
            elif (state['pending'] is not None or checkpoint is None
                    or state['optimizer_step']!=checkpoint['progress']['optimizer_step']
                    or state['sample_position']!=checkpoint['progress']['sample_position']
                    or state['completed_round']*config['training']['updates_per_round']!=state['optimizer_step']):
                raise ValueError('Continuation needs a complete full-state boundary with no unfinished evaluation')
            if (any(t['state']!='completed' for t in state['evaluations'])
                    or state['identity']['code_sha256']!=fingerprint(old_manifest['source_files'])
                    or state['configuration_sha256']!=fingerprint(config)):
                raise ValueError('Continuation needs a complete full-state boundary with no unfinished evaluation')
            if not initial:
                full=checked_checkpoint(checkpoint['path'],expected_id=checkpoint['checkpoint_id'])
                if full['progress']!=checkpoint['progress'] or full['kind']!='full':
                    raise ValueError('Source checkpoint does not match the committed training state')
                checkpoint_source_identity(full,state['identity'],state.get('continuations',[]))
            target=copy.deepcopy(state);identity=dict(state['identity'],code_sha256=fingerprint(new_manifest['source_files']))
            target['identity']=identity
            target.setdefault('continuations',[]).append({'source_identity':state['identity'],'target_identity':identity,
                'checkpoint_id':checkpoint['checkpoint_id'] if checkpoint else None,'round':state['completed_round'],
                'optimizer_step':state['optimizer_step'],'source_release':old_manifest['release_id'],
                'target_release':new_manifest['release_id'],'record':str(record)})
            old_run=dict(old_manifest,run_id=identity['run_id']);new_run=dict(new_manifest,run_id=identity['run_id'])
            if json.loads((run/'manifest.json').read_text(encoding='utf8'))!=old_run:
                raise ValueError('Source run manifest differs from the admitted release')
            changes.extend([{'path':str(run/'manifest.json'),'before':old_run,'after':new_run},
                            {'path':str(path),'before':state,'after':target}])
        if not changes:raise ValueError('No existing full training state to continue')
        updated=copy.deepcopy(queue);updated['identity']['release_id']=new_manifest['release_id']
        changes.append({'path':str(queue_path),'before':queue,'after':updated})
        transaction={'schema_version':1,'identity':header,'policy':'same-state-format-full-state-code-continuation',
                     'changes':changes}
        atomic_text(record,json.dumps(transaction,ensure_ascii=False,indent=2)+'\n')
    allowed={queue_path,*[directory/method/name for method in config['methods'] for name in ['manifest.json','controller.json']]}
    if transaction.get('applied'):
        for change in transaction['changes']:
            path=Path(change['path']).resolve()
            if path not in allowed:raise ValueError('Continuation update escaped its run')
            current=json.loads(path.read_text(encoding='utf8'));expected=change['after']
            if path==queue_path:
                valid=current['identity']==expected['identity']
            elif path.name=='controller.json':
                valid=(current['identity']==expected['identity']
                       and expected['continuations'][-1] in current.get('continuations',[]))
            else:valid=current==expected
            if not valid:raise ValueError('Applied continuation no longer matches the running version')
        return record
    for change in transaction['changes']:
        path=Path(change['path']).resolve()
        if path not in allowed:raise ValueError('Continuation update escaped its run')
        current=json.loads(path.read_text(encoding='utf8'))
        if current==change['after']:continue
        if current!=change['before']:raise ValueError('Run changed during continuation admission')
        atomic_text(path,json.dumps(change['after'],ensure_ascii=False,indent=2)+'\n')
    transaction['applied']=True
    atomic_text(record,json.dumps(transaction,ensure_ascii=False,indent=2)+'\n')
    return record


def source_git_settings(root):
    settings = {}
    for key in GIT_SOURCE_SETTINGS:
        result = subprocess.run(['git', '-C', str(root), 'config', '--get', key], capture_output=True, text=True)
        if result.returncode not in (0, 1): result.check_returncode()
        settings[key] = result.stdout.strip() if result.returncode == 0 else None
    return settings


def git(root, *arguments):
    return subprocess.check_output(['git', '-C', str(root), *arguments], text=True).strip()


def source_files(root):
    raw = subprocess.check_output(['git', '-C', str(root), 'ls-files', '-z', '--cached', '--others', '--exclude-standard'])
    paths = sorted(set(raw.decode().split('\0'))-{''})
    files = {}
    for name in paths:
        path = Path(root)/name
        if path.is_file(): files[name] = file_sha256(path)
    return files


def copy_source(source, target, files):
    for name, digest in files.items():
        path = Path(name)
        if path.is_absolute() or '..' in path.parts: raise ValueError('Source file escaped the repository')
        destination = Path(target)/path; destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(source)/path, destination)
        if file_sha256(destination) != digest: raise ValueError('Source changed while creating release')


def copy_dependency(source, destination, record):
    destination = Path(destination); destination.mkdir(parents=True)
    subprocess.run(['git', 'init', '-q', str(destination)], check=True)
    # Preserve only source interpretation settings, never credentials, hooks,
    # remotes or arbitrary Git configuration. A byte-identical CRLF worktree
    # otherwise appears modified to the pinned harness's Git check.
    for key, value in record['git_settings'].items():
        if key not in GIT_SOURCE_SETTINGS: raise ValueError('Unexpected source Git setting')
        if value is None:
            result = subprocess.run(['git', '-C', str(destination), 'config', '--local', '--unset-all', key])
            if result.returncode not in (0, 5): result.check_returncode()
        else:
            subprocess.run(['git', '-C', str(destination), 'config', '--local', key, value], check=True)
    subprocess.run(['git', '-C', str(destination), 'fetch', '-q', '--depth=1', '--no-tags', str(source), record['commit']], check=True)
    subprocess.run(['git', '-C', str(destination), 'checkout', '-q', '--detach', 'FETCH_HEAD'], check=True)
    tracked = subprocess.check_output(['git', '-C', str(destination), 'ls-files', '-z']).decode().split('\0')
    for relative in tracked:
        if relative and relative not in record['files'] and (destination/relative).is_file():
            (destination/relative).unlink()
    copy_source(source, destination, record['files'])
    if source_files(source) != record['files']: raise ValueError('Dependency changed during release copy')


def prepare_release(project_root, image):
    root = Path(project_root); project = root/'code/opd'
    if git(project, 'status', '--porcelain'): raise ValueError('Commit the project candidate before freezing a release')
    lock = json.loads((root/'env/versions.lock.json').read_text())
    files = source_files(project)
    if any(name in {'.env', '.env.local', 'configs/experiment.yaml'}
           or name.startswith(('archive/', 'configs/local/')) for name in files):
        raise ValueError('Private files are tracked by the project repository')
    resolved = load(project / 'configs/experiment.yaml')
    if Path(resolved['project_root']) != root:
        raise ValueError('Configured project_root differs from OPD_PROJECT_ROOT')
    dependencies = {}
    for name, expected in lock['repositories'].items():
        source = root/'code'/name
        if git(source, 'rev-parse', 'HEAD') != expected['commit']:
            raise ValueError('Dependency revision changed: '+name)
        dependencies[name] = {'commit': expected['commit'], 'files': source_files(source),
                              'worktree_status': git(source, 'status', '--porcelain'),
                              'git_settings': source_git_settings(source)}
    body = {'schema_version': 1, 'project_commit': git(project, 'rev-parse', 'HEAD'), 'image': image,
            'files': files, 'dependencies': dependencies, 'configuration_sha256': fingerprint(resolved),
            'dependency_identity': {'repositories': lock['repositories'], 'runtime_processes': lock['runtime_processes']}}
    release_id = fingerprint(body); parent = root/'code/releases'; parent.mkdir(exist_ok=True)
    target = parent/release_id[:16]
    if target.exists():
        verify_release(target, project_root=root); return target
    staging = parent/('.'+release_id[:16]+'.'+uuid.uuid4().hex+'.pending'); staging.mkdir()
    copy_source(project, staging, files)
    for name, record in dependencies.items():
        source = root/'code'/name; destination = staging/'deps'/name
        # Local fetch reuses the existing repository, retaining the exact
        # commit needed by harness/verifier revision checks inside containers.
        copy_dependency(source, destination, record)
    # Resolve variables once on the host. Every process reads the same validated snapshot.
    atomic_text(staging/'resolved-config.json', json.dumps(resolved, ensure_ascii=False, indent=2)+'\n')
    command = ['docker', 'run', '--rm', '--network', 'none', '--user', f'{os.getuid()}:{os.getgid()}',
        '-e', f'OPD_PROJECT_ROOT={root}',
        '-e', 'PYTHONPATH=/workspace/src', '--mount', f'type=bind,src={staging},dst=/workspace,readonly',
        '--entrypoint', '/opt/dopd-env/bin/python', image, '-c',
        'from opd.config import load, fingerprint; print(fingerprint(load("/workspace/resolved-config.json")))']
    if subprocess.check_output(command, text=True, timeout=120).strip() != fingerprint(resolved):
        raise ValueError('Container and host resolved different configurations')
    body.update(release_id=release_id, resolved_configuration_sha256=fingerprint(resolved))
    atomic_text(staging/'release.json', json.dumps(body, ensure_ascii=False, indent=2)+'\n')
    os.replace(staging, target); sync_directory(parent)
    verify_release(target, project_root=root)
    return target


def verify_release(directory, *, project_root=None, verify_contents=True):
    directory = Path(directory).resolve(strict=True)
    manifest = json.loads((directory/'release.json').read_text())
    if not verify_contents:
        # Runtime reads the published configuration; source/evidence audits are offline.
        from .config import validate
        resolved = json.loads((directory/'resolved-config.json').read_text())
        validate(resolved)
        if 'configuration_sha256' in manifest and fingerprint(resolved) != manifest['configuration_sha256']:
            raise ValueError('Frozen configuration differs from its release')
        return manifest, resolved
    body = {k:v for k,v in manifest.items() if k not in ['release_id', 'resolved_configuration_sha256']}
    if fingerprint(body) != manifest['release_id']:
        raise ValueError('Release content manifest seal changed')
    for name, digest in manifest['files'].items():
        path = directory/name
        if not path.resolve().is_relative_to(directory) or file_sha256(path) != digest:
            raise ValueError('Project release source changed: '+name)
    expected_python = {name for name in manifest['files'] if name.endswith('.py')}
    observed_python = {p.relative_to(directory).as_posix() for p in directory.rglob('*.py') if 'deps' not in p.relative_to(directory).parts}
    if observed_python != expected_python: raise ValueError('Unexpected project Python source in release')
    for name, record in manifest['dependencies'].items():
        repository = directory/'deps'/name
        if source_git_settings(repository) != record['git_settings']:
            raise ValueError('Frozen dependency source interpretation changed')
        if git(repository, 'rev-parse', 'HEAD') != record['commit']:
            raise ValueError('Frozen dependency commit changed')
        for relative, digest in record['files'].items():
            path = repository/relative
            if not path.resolve().is_relative_to(repository) or file_sha256(path) != digest:
                raise ValueError('Frozen dependency source changed: '+name+'/'+relative)
        observed = {p.relative_to(repository).as_posix() for p in repository.rglob('*.py') if '.git' not in p.relative_to(repository).parts}
        if observed != {p for p in record['files'] if p.endswith('.py')}:
            raise ValueError('Unexpected dependency Python source in release: '+name)
    resolved = json.loads((directory/'resolved-config.json').read_text())
    if (fingerprint(resolved) != manifest['resolved_configuration_sha256']
            or manifest.get('configuration_sha256', fingerprint(resolved)) != fingerprint(resolved)):
        raise ValueError('Resolved release configuration changed')
    if project_root is not None:
        versions = json.loads((Path(project_root)/'env/versions.lock.json').read_text())
        current = {'repositories': versions['repositories'], 'runtime_processes': versions['runtime_processes']}
        if current != manifest['dependency_identity']:
            raise ValueError('Live dependency identity differs from the frozen release')
    return manifest, resolved
