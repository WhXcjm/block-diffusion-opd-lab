"""Checkpoint and evaluation decisions; storage is provided by the MM adapter."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import uuid

from .config import TASK_COUNTS


@dataclass(frozen=True)
class RoundActions:
    save_full: bool
    save_model_archive: bool
    permanent_full: bool
    evaluate: tuple[str, ...]


def round_actions(round_number, *, final_round, rolling_interval=10, model_interval=50):
    if not 1 <= round_number <= final_round or min(rolling_interval, model_interval) <= 0:
        raise ValueError("Invalid checkpoint round or interval")
    final = round_number == final_round
    periodic = round_number % model_interval == 0
    return RoundActions(
        save_full=final or round_number % rolling_interval == 0,
        save_model_archive=periodic and not final,
        permanent_full=final,
        evaluate=tuple(TASK_COUNTS) if final else (("gsm8k",) if periodic else ()),
    )


def file_sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):digest.update(block)
    return digest.hexdigest()


def sync_directory(path):
    if os.name=='nt':return  # Actual server durability uses Linux directory fsync.
    descriptor=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(descriptor)
    finally:os.close(descriptor)


def atomic_text(path, text):
    path=Path(path);temporary=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temporary.open('x',encoding='utf8',newline='\n') as stream:
        stream.write(text);stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path);sync_directory(path.parent)


def verify_model_source(full,model):
    """Bind two already verified manifests before evaluating and resuming them."""
    if full['kind']!='full' or model['kind']!='model':raise ValueError('Expected a full checkpoint and model archive')
    if (model['identity'].get('source_checkpoint_id')!=full['checkpoint_id']
            or model['progress'].get('source_checkpoint_id')!=full['checkpoint_id']):
        raise ValueError('Evaluation model does not originate from the resumed full checkpoint')
    if (model['round']!=full['round'] or model['progress'].get('round')!=full['round']
            or model['progress']['optimizer_step']!=full['progress']['optimizer_step']):
        raise ValueError('Model and full checkpoint progress disagree')
    backend_fields={'tensor_parallel','data_parallel','backend','state_format'}
    for key,value in full['identity'].items():
        if key not in backend_fields and model['identity'].get(key)!=value:
            raise ValueError('Model and full checkpoint run identity differ: '+key)
    return True


class CheckpointStore:
    """A controller-owned publication transaction on one local filesystem."""
    def __init__(self, root, identity):
        self.root=Path(root).resolve();self.root.mkdir(parents=True,exist_ok=True)
        if not isinstance(identity,dict) or not identity:raise ValueError('Checkpoint identity is required')
        self.identity=identity

    def begin(self, round_number, *, kind='full'):
        if kind not in ['full','model'] or not isinstance(round_number,int) or round_number<0:
            raise ValueError('Invalid checkpoint coordinate or kind')
        name=f'global_step_{round_number}' if kind=='full' else f'model_round_{round_number:04d}'
        if (self.root/name).exists():raise FileExistsError('Published checkpoints are immutable: '+name)
        staging=self.root/('.'+name+'.'+uuid.uuid4().hex+'.pending')
        staging.mkdir();sync_directory(self.root)
        return staging

    def _child(self, path):
        path=Path(path)
        if path.is_symlink() or path.resolve().parent!=self.root:
            raise ValueError('Checkpoint must be a direct, non-symlink child of its store')
        return path.resolve()

    def verify(self, path, *, expected_id=None, verify_payload=True):
        path=self._child(path)
        if path.name.startswith('.'):raise ValueError('Incomplete checkpoint cannot be loaded')
        manifest=json.loads((path/'complete.json').read_text(encoding='utf8'))
        body={k:v for k,v in manifest.items() if k!='checkpoint_id'}
        digest=hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        if (manifest['schema_version']!=1 or manifest['identity']!=self.identity
                or digest!=manifest['checkpoint_id'] or expected_id is not None and digest!=expected_id):
            raise ValueError('Checkpoint identity or manifest seal mismatch')
        expected_name=(f'global_step_{manifest["round"]}' if manifest['kind']=='full'
                       else f'model_round_{manifest["round"]:04d}')
        if manifest['kind'] not in ['full','model'] or path.name!=expected_name:
            raise ValueError('Checkpoint directory disagrees with its published coordinate')
        if not manifest['files']:raise ValueError('Empty checkpoint')
        expected=set()
        for record in manifest['files']:
            relative=Path(record['path']);target=path/relative
            if relative.is_absolute() or '..' in relative.parts or target.is_symlink() or not target.resolve().is_relative_to(path):
                raise ValueError('Checkpoint payload escapes the publication directory')
            if record['path'] in expected:raise ValueError('Duplicate checkpoint payload')
            expected.add(record['path'])
            if verify_payload and (target.stat().st_size!=record['bytes'] or file_sha256(target)!=record['sha256']):
                raise ValueError('Checkpoint payload hash mismatch')
        actual={p.relative_to(path).as_posix() for p in path.rglob('*') if p.is_file() and p.name!='complete.json'}
        if actual!=expected or any(p.is_symlink() for p in path.rglob('*')):
            raise ValueError('Checkpoint contains missing or unlisted payloads')
        return manifest

    def publish(self, staging, *, round_number, progress, kind='full', permanent=False, update_latest=True):
        staging=self._child(staging)
        pattern=r'\.(global_step_\d+|model_round_\d+)\.[0-9a-f]{32}\.pending'
        match=re.fullmatch(pattern,staging.name)
        expected=f'global_step_{round_number}' if kind=='full' else f'model_round_{round_number:04d}'
        if not match or match.group(1)!=expected or kind not in ['full','model']:
            raise ValueError('Checkpoint transaction target changed')
        target=self.root/expected
        if target.exists():raise FileExistsError('Refusing to overwrite published checkpoint')
        files=[]
        for path in sorted(staging.rglob('*')):
            if path.is_symlink():raise ValueError('Published checkpoints must be self contained')
            if path.is_file():
                if path.name=='complete.json':raise ValueError('Unexpected completion marker in unfinished checkpoint')
                with path.open('r+b') as stream:os.fsync(stream.fileno())
                files.append({'path':path.relative_to(staging).as_posix(),'bytes':path.stat().st_size,'sha256':file_sha256(path)})
        if not files:raise ValueError('Cannot publish an empty checkpoint')
        body={'schema_version':1,'kind':kind,'round':round_number,'permanent':bool(permanent or kind=='model'),
              'identity':self.identity,'progress':progress,'files':files}
        body['checkpoint_id']=hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        atomic_text(staging/'complete.json',json.dumps(body,sort_keys=True,indent=2)+'\n')
        for path in sorted((p for p in staging.rglob('*') if p.is_dir()),key=lambda p:len(p.parts),reverse=True):sync_directory(path)
        sync_directory(staging);os.rename(staging,target);sync_directory(self.root)
        # Content was hashed before the atomic rename. Recheck the published
        # sealed manifest and file set, without reading the full state twice.
        self.verify(target,expected_id=body['checkpoint_id'],verify_payload=False)
        if kind=='full' and update_latest:
            atomic_text(self.root/'latest_checkpointed_iteration.txt',str(round_number)+'\n')
        return target,body

    def recover_published(self, round_number, *, expected_progress, expected_id=None, previous_checkpoint=None):
        """Finish a published transaction after a crash before latest update.

        The sole controller supplies progress from its unfinished save task.
        This never overwrites payloads or silently rolls latest backwards.
        """
        path=self.root/f'global_step_{round_number}'
        manifest=self.verify(path,expected_id=expected_id)
        if manifest['kind']!='full' or manifest['round']!=round_number or manifest['progress']!=expected_progress:
            raise ValueError('Recovery target differs from the pending checkpoint task')
        pointer=self.root/'latest_checkpointed_iteration.txt'
        current=-1
        if pointer.exists():
            text=pointer.read_text(encoding='utf8').strip()
            if not re.fullmatch(r'\d+',text):raise ValueError('Corrupt latest pointer requires explicit recovery selection')
            current=int(text)
            previous=self.root/('global_step_'+text)
            if previous_checkpoint and previous.resolve()==Path(previous_checkpoint['path']).resolve():
                CheckpointStore(self.root,previous_checkpoint['identity']).verify(previous,
                    expected_id=previous_checkpoint['checkpoint_id'],verify_payload=False)
            else:self.verify(previous,verify_payload=False)
        if current<round_number:atomic_text(pointer,str(round_number)+'\n')
        return path,manifest

    def latest(self):
        text=(self.root/'latest_checkpointed_iteration.txt').read_text(encoding='utf8').strip()
        if not re.fullmatch(r'\d+',text):raise ValueError('Invalid latest checkpoint pointer')
        path=self.root/('global_step_'+text)
        return path,self.verify(path)

    def prune_rolling(self, keep, *, protected_ids=()):
        keep=self._child(keep);current=self.verify(keep,verify_payload=False)
        latest=(self.root/'latest_checkpointed_iteration.txt').read_text(encoding='utf8').strip()
        if keep.name!='global_step_'+latest:raise ValueError('Only the published latest full checkpoint can replace a rolling one')
        removed=[]
        for path in self.root.glob('global_step_*'):
            if path==keep or path.is_symlink() or not (path/'complete.json').exists():continue
            sealed=json.loads((path/'complete.json').read_text(encoding='utf8'))
            if sealed.get('checkpoint_id') in protected_ids:
                CheckpointStore(self.root,sealed['identity']).verify(path,
                    expected_id=sealed['checkpoint_id'],verify_payload=False)
                continue
            record=self.verify(path,verify_payload=False)
            if (record['kind']!='full' or record['permanent'] or record['round']>=current['round']
                    or record['checkpoint_id'] in protected_ids):continue
            self._child(path);shutil.rmtree(path);removed.append(path.name)
        sync_directory(self.root)
        return removed
