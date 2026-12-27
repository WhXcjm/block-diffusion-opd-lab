"""Durable round orchestration; the runtime is the actual verl OPD trainer."""
import json
from pathlib import Path
import re
import shutil

from .checkpoint import CheckpointStore,verify_model_source,sync_directory
from .data import file_sha256
from .queue import RunJournal


def checked_checkpoint(path,*,expected_id=None,verify_payload=True):
    path=Path(path);identity=json.loads((path/'complete.json').read_text(encoding='utf8'))['identity']
    return CheckpointStore(path.parent,identity).verify(path,expected_id=expected_id,verify_payload=verify_payload)


class RoundController:
    def __init__(self,runtime,handoff_root,*,resume=False):
        self.runtime=runtime;self.root=Path(runtime.root)
        if Path(handoff_root).is_symlink():raise ValueError('Transient handoff root cannot be a symlink')
        self.handoff=Path(handoff_root).resolve()
        self.public=(self.root/'checkpoints').resolve()
        if (self.handoff==self.public or self.handoff.is_relative_to(self.public)
                or self.root.resolve().is_relative_to(self.handoff)):raise ValueError('Handoff state must have a separate owned root')
        self.handoff.mkdir(parents=True,exist_ok=True)
        owner=self.handoff/'owner.json'
        if owner.exists():
            if json.loads(owner.read_text())!=runtime.run_identity:raise ValueError('Handoff root belongs to another run')
        else:
            if any(self.handoff.iterdir()):raise ValueError('Refusing to adopt unowned transient files')
            from .checkpoint import atomic_text
            atomic_text(owner,json.dumps(runtime.run_identity,ensure_ascii=False,sort_keys=True)+'\n')
        self.journal=RunJournal(self.root/'controller.json',runtime.run_identity,runtime.experiment,runtime.initial,resume=resume)
        if 'recovery_weights' not in self.journal.state:
            self.journal.state['recovery_weights']=self.journal.state['weights'];self.journal._write()

    def _full(self,pending,*,recover):
        path=Path(pending['save']['full_root'])/f'global_step_{pending["round"]}'
        manifest=checked_checkpoint(path,verify_payload=False)
        for key,value in self.runtime.run_identity.items():
            if manifest['identity'].get(key)!=value:raise ValueError('Pending checkpoint belongs to another run')
        if manifest['progress']!=pending['save']['progress']:raise ValueError('Published progress differs from the save intent')
        if recover:
            store=CheckpointStore(path.parent,manifest['identity'])
            store.recover_published(pending['round'],expected_progress=pending['save']['progress'],
                expected_id=manifest['checkpoint_id'],previous_checkpoint=pending['input_checkpoint'])
        return path,manifest

    def _finish_publication(self,pending,*,backend_ready):
        # Fresh backend publication already fsynced and hashed every payload.
        # Recovery hashes it once, including the publication/latest gap case.
        full_path,full=self._full(pending,recover=not backend_ready)
        event_file=Path(pending['save']['events_file'])
        if (not event_file.resolve().is_relative_to(self.root.resolve())
                or file_sha256(event_file)!=pending['save']['events_sha256']):
            raise ValueError('Committed metrics differ from the trusted save intent')
        model=None
        if pending['actions']['permanent_full']:
            weight_path=full_path/'model';weight_checkpoint_id=full['checkpoint_id']
        elif not getattr(self.runtime,'resident_workers',False) or pending['actions']['save_model_archive']:
            weight_path=Path(pending['save']['model_root'])/f'model_round_{pending["round"]:04d}'
            existing_model=weight_path.exists()
            if not existing_model:
                if not backend_ready:
                    self.runtime.open_training({'root':str(full_path.parent),'path':str(full_path),
                        'checkpoint_id':full['checkpoint_id'],'identity':full['identity'],'progress':full['progress']})
                self.runtime.export_round_model(pending,full['checkpoint_id'])
            model=checked_checkpoint(weight_path,verify_payload=existing_model)
            verify_model_source(full,model);weight_checkpoint_id=model['checkpoint_id']
        else:
            weight_path=None;weight_checkpoint_id=None
        weights=self.runtime.identify_weights(weight_path) if weight_path else pending['save']['live_weights']
        self.journal.commit_round(full,weights,weight_checkpoint_id=weight_checkpoint_id,model=model,
                                 resident=getattr(self.runtime,'resident_workers',False))
        if not getattr(self.runtime,'resident_workers',False):
            self.runtime.close_training()
        self.runtime.publish_committed_metrics(self.journal.state['metrics_to_publish'])
        self.journal.acknowledge_metrics();self._prune()

    def reconcile(self):
        pending=self.journal.state['pending']
        if pending is not None:
            self.runtime.begin_attempt(pending['round'],pending['attempt'])
            published=(Path(pending['save']['full_root'])/f'global_step_{pending["round"]}').exists() if 'save' in pending else False
            if published:self._finish_publication(pending,backend_ready=False)
            else:self.journal.abandon_unpublished('process stopped before a complete checkpoint was published')
        if self.journal.state.get('metrics_to_publish'):
            self.runtime.publish_committed_metrics(self.journal.state['metrics_to_publish']);self.journal.acknowledge_metrics()
        if getattr(self.runtime,'resident_workers',False):
            boundary=self.journal.rewind_to_checkpoint()
            self.runtime.rewind_metrics(boundary)
        self.runtime.reset_to_committed(self.journal.state)
        for task in self.journal.state['evaluations']:
            if task['state']!='completed':self._recover_evaluation(task)
        self.journal.recover_running_evaluation();self._prune()

    def _recover_evaluation(self,task):
        if not task['attempts']:return False
        completed=self.runtime.evaluate_task(task['spec'],completed_only=True)
        if completed is None:return False
        summary,digest=completed
        self.journal.finish_evaluation(task['task_id'],summary=summary,summary_sha256=digest,
            expected_identity=task['spec'],recovery=True)
        return True

    def _drain_evaluations(self):
        while task:=self.journal.next_evaluation():
            if self._recover_evaluation(task):continue
            task=self.journal.start_evaluation(task['task_id'])
            try:
                summary,digest=self.runtime.evaluate_task(task['spec'])
                self.journal.finish_evaluation(task['task_id'],summary=summary,summary_sha256=digest,expected_identity=task['spec'])
            except Exception as exc:
                if not self.journal.fail_evaluation(task['task_id'],exc,transient=self.runtime.retryable_evaluation_error(exc)):raise

    def run(self,*,stop_round=None):
        final=self.runtime.experiment['training']['final_round'];stop=final if stop_round is None else stop_round
        if not self.journal.state['completed_round']<=stop<=final:raise ValueError('Invalid stop round')
        self.reconcile();self._drain_evaluations()
        while self.journal.state['completed_round']<stop:
            pending=self.journal.begin_round();number=pending['round']
            self.runtime.begin_attempt(number,pending['attempt'])
            try:
                records=self.runtime.generate_round(pending['input_weights'])
                self.runtime.open_training(pending['input_checkpoint'])
                self.runtime.update_round(records,pending['input_weights'])
                progress,events=self.runtime.prepare_round_commit()
                resident=getattr(self.runtime,'resident_workers',False)
                full_root=self.public if pending['actions']['save_full'] else self.handoff
                model_root=self.public if pending['actions']['save_model_archive'] else self.handoff
                pending=self.journal.prepare_save(progress,full_root=full_root,model_root=model_root,
                    events_file=events['path'],events_sha256=events['sha256'])
                if resident:
                    weights=self.runtime.sync_updated_weights()
                    self.journal.state['pending']['save']['live_weights']=weights;self.journal._write()
                    pending=self.journal.state['pending']
                if not resident or pending['actions']['save_full']:
                    self.runtime.save_round(pending)
                    self._finish_publication(pending,backend_ready=True)
                else:
                    self.journal.commit_round(None,weights,resident=True)
                    self.runtime.publish_committed_metrics(self.journal.state['metrics_to_publish'])
                    self.journal.acknowledge_metrics()
                if resident:self.runtime.finish_round()
                self._drain_evaluations()
            except BaseException as exc:
                # The immutable pending save intent survives. No failed attempt
                # can commit data progress or let a dependent round begin.
                self.journal.record_failure(exc);self.runtime.close_training(failed=True)
                raise
        self.runtime.close_training()
        return self.journal.state

    def _prune(self):
        protected=self.journal.protected_checkpoint_ids();state=self.journal.state
        pointer=self.public/'latest_checkpointed_iteration.txt'
        if pointer.exists():
            path=self.public/('global_step_'+pointer.read_text().strip());manifest=checked_checkpoint(path,verify_payload=False)
            CheckpointStore(self.public,manifest['identity']).prune_rolling(path,protected_ids=protected)
        weight_path=Path(state['weights']['root']).resolve()
        checkpoint_path=Path(state['checkpoint']['path']).resolve() if state['checkpoint'] else None
        # Only transient, direct-child publications from this exact run are
        # collectible. Public model archives and any referenced full survive.
        for path in self.handoff.iterdir():
            if path.is_symlink() or not path.is_dir() or not (path/'complete.json').is_file():continue
            if path.resolve() in [weight_path,checkpoint_path] or weight_path.is_relative_to(path.resolve()):continue
            manifest=checked_checkpoint(path,verify_payload=False)
            if any(manifest['identity'].get(k)!=v for k,v in self.runtime.run_identity.items()):
                raise ValueError('Unexpected run identity in transient handoff storage')
            if manifest['checkpoint_id'] in protected:continue
            if path.resolve().parent!=self.handoff:raise ValueError('Transient cleanup escaped its root')
            # On a public-save round, the authoritative resume point moves to
            # public/checkpoints. Clear a handoff pointer before deleting its
            # target: an interruption leaves either a valid old pointer+file,
            # or no handoff pointer, which recover_published can safely rebuild.
            latest=self.handoff/'latest_checkpointed_iteration.txt'
            if latest.exists():
                value=latest.read_text(encoding='utf8').strip()
                if not re.fullmatch(r'\d+',value):raise ValueError('Corrupt transient latest pointer')
                if path.name=='global_step_'+value:
                    latest.unlink();sync_directory(self.handoff)
            shutil.rmtree(path)
