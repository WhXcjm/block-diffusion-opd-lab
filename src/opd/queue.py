"""Controller journal: commit rounds only after publication and pin evaluation inputs."""
import copy
import json
import re
from pathlib import Path

from .checkpoint import atomic_text,round_actions
from .config import fingerprint


def training_actions(experiment, number):
    """Use the same checkpoint and evaluation boundaries for every training method."""
    actions=round_actions(number,final_round=experiment['training']['final_round'],
        rolling_interval=experiment['checkpoints']['rolling_full_interval'],
        model_interval=experiment['checkpoints']['model_archive_interval'])
    return dict(save_full=actions.save_full,save_model_archive=actions.save_model_archive,
                permanent_full=actions.permanent_full,evaluate=list(actions.evaluate))


class RunJournal:
    """One writer, under the host scheduler lock; every transition is durable."""
    def __init__(self,path,identity,experiment,initial_weights,*,resume=False):
        self.path=Path(path);self.identity=copy.deepcopy(identity);self.experiment=experiment
        if self.path.exists():
            if not resume:raise FileExistsError('Explicit resume is required for an existing controller journal')
            self.state=json.loads(self.path.read_text(encoding='utf8'))
            if self.state['identity']!=identity or self.state['configuration_sha256']!=fingerprint(experiment):
                raise ValueError('Resume run, code, data or configuration identity changed')
        else:
            if resume:raise FileNotFoundError('No controller journal to resume')
            self.state={'schema_version':1,'identity':identity,'configuration_sha256':fingerprint(experiment),
                'completed_round':0,'optimizer_step':0,'sample_position':0,'attempt':0,'phase_sequence':0,
                'checkpoint':None,'weights':initial_weights,'pending':None,'evaluations':[],
                'abandoned_attempts':[],'phase':'ready'}
            self._write()
        self._validate_progress()

    def _write(self):atomic_text(self.path,json.dumps(self.state,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

    def _validate_progress(self):
        training=self.experiment['training'];number=self.state['completed_round']
        if (not 0<=number<=training['final_round'] or self.state['optimizer_step']!=number*training['updates_per_round']
                or self.state['sample_position']!=number*training['samples_per_round']):
            raise ValueError('Committed round, update and data progress disagree')

    def begin_round(self):
        self._validate_progress()
        if self.state['pending'] is not None:raise RuntimeError('Reconcile the unfinished save/round before starting another')
        if any(task['state']!='completed' for task in self.state['evaluations']):
            raise RuntimeError('Evaluation dependencies must complete before the next training round')
        number=self.state['completed_round']+1
        self.state['attempt']+=1
        self.state['pending']={'round':number,'attempt':self.state['attempt'],'phase':'generating',
            'actions':training_actions(self.experiment,number),
            'input_weights':copy.deepcopy(self.state['weights']),'input_checkpoint':copy.deepcopy(self.state['checkpoint'])}
        self.state['phase']='running';self._write();return copy.deepcopy(self.state['pending'])

    def reserve_phase(self,phase,attempt):
        if attempt!=self.state['attempt'] or not isinstance(phase,str) or not phase:
            raise ValueError('Phase reservation belongs to a different round attempt')
        sequence=self.state.get('phase_sequence',0)+1
        self.state['phase_sequence']=sequence
        self.state['last_phase_reservation']={'sequence':sequence,'phase':phase,'attempt':attempt}
        # Persist before creating actors or emitting events. A crash may leave
        # a gap, but another process can never reuse this phase's event IDs.
        self._write();return sequence

    def prepare_save(self,progress,*,full_root,model_root,events_file,events_sha256):
        pending=self.state['pending']
        if pending is None:raise RuntimeError('No active round')
        training=self.experiment['training'];number=pending['round']
        if (progress['optimizer_step']!=number*training['updates_per_round']
                or progress['sample_position']!=number*training['samples_per_round']
                or progress['run_identity']!=self.identity):
            raise ValueError('Save intent does not describe the completed round')
        intent={'progress':progress,'full_root':str(full_root),'model_root':str(model_root),
                'events_file':str(events_file),'events_sha256':events_sha256}
        if pending.get('save') is not None and pending['save']!=intent:raise ValueError('Pending save intent is immutable')
        pending.update(phase='publishing',save=intent);self._write();return copy.deepcopy(pending)

    def abandon_unpublished(self,error):
        pending=self.state['pending']
        if pending is not None:
            self.state['abandoned_attempts'].append({'round':pending['round'],'attempt':pending['attempt'],'error':str(error)})
        self.state.update(pending=None,phase='ready');self._write()

    def commit_round(self,full,weights,*,weight_checkpoint_id=None,model=None,resident=False):
        pending=self.state['pending']
        if pending is None or 'save' not in pending:raise RuntimeError('No trusted pending save intent')
        if full is None:
            if not resident or pending['actions']['save_full']:raise ValueError('Required full checkpoint missing')
        else:
            if (full['kind']!='full' or full['round']!=pending['round'] or full['progress']!=pending['save']['progress']):
                raise ValueError('Published full checkpoint differs from the pending save intent')
            for key,value in self.identity.items():
                if full['identity'].get(key)!=value:raise ValueError('Published full checkpoint run identity changed')
        if pending['actions']['permanent_full']:
            if not full['permanent'] or weight_checkpoint_id!=full['checkpoint_id'] or model is not None:
                raise ValueError('Final evaluation must use the permanent full checkpoint model')
        elif not resident or pending['actions']['save_model_archive']:
            from .checkpoint import verify_model_source
            if model is None:raise ValueError('Next rollout needs the independently published model')
            verify_model_source(full,model)
            if model['checkpoint_id']!=weight_checkpoint_id:raise ValueError('Wrong model archive identity')
        number=pending['round'];training=self.experiment['training']
        self.state.update(completed_round=number,optimizer_step=number*training['updates_per_round'],
            sample_position=number*training['samples_per_round'],weights=copy.deepcopy(weights),
            metrics_to_publish={'path':pending['save']['events_file'],'sha256':pending['save']['events_sha256']},
            last_committed_attempt=pending['attempt'],phase='ready')
        if full is not None:
            self.state['checkpoint']={'root':pending['save']['full_root'],
                'path':str(Path(pending['save']['full_root'])/f'global_step_{number}'),
                'checkpoint_id':full['checkpoint_id'],'identity':full['identity'],'progress':full['progress']}
            self.state['recovery_weights']=copy.deepcopy(weights)
        for task in pending['actions']['evaluate']:
            modes=['static_greedy','dynamic_greedy'] if number==training['final_round'] else ['dynamic_greedy']
            for mode in modes:
                protocol={'task_config':self.experiment['task_configs'][task],
                          'protocol':self.experiment['evaluation']['protocol'],'diffusion':self.experiment['diffusion']}
                spec={'method':self.identity['method'],'run_identity':self.identity,'round':number,'task':task,
                    'weight_checkpoint_id':weight_checkpoint_id,'weights':copy.deepcopy(weights),'protocol':protocol,'decoding_mode':mode}
                task_id=fingerprint(spec)
                if any(row['task_id']==task_id for row in self.state['evaluations']):raise ValueError('Duplicate evaluation task')
                self.state['evaluations'].append({'task_id':task_id,'spec':spec,'state':'pending','attempts':0,
                    'max_retries':self.experiment['evaluation']['retries'],'summary':None})
        self.state['pending']=None;self._validate_progress();self._write()

    def rewind_to_checkpoint(self):
        """A process restart recomputes only rounds not present in full state."""
        checkpoint=self.state['checkpoint']
        progress=checkpoint['progress'] if checkpoint else {'optimizer_step':0,'sample_position':0}
        number=progress['optimizer_step']//self.experiment['training']['updates_per_round']
        # Return the durable boundary even when the journal was already rewound.
        # Log repair may have been interrupted after the preceding journal write.
        if number==self.state['completed_round']:return number
        previous=self.state['completed_round']
        if any(task['spec']['round']>number for task in self.state['evaluations']):
            raise RuntimeError('Cannot discard rounds referenced by an evaluation')
        if 'recovery_weights' not in self.state:raise RuntimeError('Missing durable recovery weight identity')
        self.state.update(completed_round=number,optimizer_step=progress['optimizer_step'],
            sample_position=progress['sample_position'],weights=copy.deepcopy(self.state['recovery_weights']),
            pending=None,phase='ready')
        self.state.pop('metrics_to_publish',None)
        self.state.setdefault('recomputed_ranges',[]).append({'after_round':number,'through_round':previous,
                                                            'before_attempt':self.state['attempt']})
        self._write();return number

    def acknowledge_metrics(self):
        self.state.pop('metrics_to_publish',None);self._write()

    def next_evaluation(self):
        return next((copy.deepcopy(task) for task in self.state['evaluations'] if task['state']!='completed'),None)

    def start_evaluation(self,task_id):
        task=self._task(task_id)
        if task['state']=='completed':return copy.deepcopy(task)
        if task['state']=='paused' or task['attempts']>=task['max_retries']+1:
            raise RuntimeError('Evaluation requires explicit repair before dependency continuation')
        task['attempts']+=1;task['state']='running';self.state['phase']='evaluation';self._write();return copy.deepcopy(task)

    def finish_evaluation(self,task_id,*,summary,summary_sha256,expected_identity,recovery=False):
        task=self._task(task_id);spec=task['spec'];expected=self.experiment['task_configs'][spec['task']]['doc_count']
        allowed=['running','completed']
        if recovery and task['attempts']>0:allowed+=['pending','paused']
        if task['state'] not in allowed or not re.fullmatch(r'[0-9a-f]{64}',summary_sha256):
            raise ValueError('Evaluation completion needs a running task and a content digest')
        budget=self.experiment['task_configs'][spec['task']]['max_new_tokens']
        if (fingerprint(expected_identity)!=fingerprint(spec) or summary['weight_version']!=spec['weights']['sha256']
                or summary['task']!=spec['task'] or summary['max_new_tokens'] not in [budget,[budget]]
                or summary['doc_count']!=expected or len(summary['doc_ids'])!=expected
                or summary['doc_ids']!=list(range(expected)) or not 0<=summary['correct']<=expected
                or abs(summary['accuracy']-summary['correct']/expected)>1e-12):
            raise ValueError('Evaluation summary does not belong to the complete frozen task')
        record={'value':summary,'sha256':summary_sha256}
        if task['state']=='completed' and task['summary']!=record:raise ValueError('Completed evaluation result changed')
        task.update(state='completed',summary=record);self.state['phase']='ready';self._write()

    def fail_evaluation(self,task_id,error,*,transient):
        task=self._task(task_id)
        if task['state']=='completed':raise ValueError('Cannot fail an already completed evaluation')
        retry=transient and task['attempts']<=task['max_retries']
        task.update(state='pending' if retry else 'paused',last_error=str(error))
        self.state['phase']='evaluation_retry' if retry else 'paused';self._write();return retry

    def recover_running_evaluation(self):
        for task in self.state['evaluations']:
            if task['state']=='running':self.fail_evaluation(task['task_id'],'controller process interrupted',transient=True)

    def _task(self,task_id):
        return next(task for task in self.state['evaluations'] if task['task_id']==task_id)

    def protected_checkpoint_ids(self):
        ids={row['checkpoint_id'] for row in self.state.get('continuations',[])}
        if self.state['checkpoint']:ids.add(self.state['checkpoint']['checkpoint_id'])
        for task in self.state['evaluations']:
            if task['state']!='completed':ids.add(task['spec']['weight_checkpoint_id'])
        if self.state['pending'] and self.state['pending']['input_checkpoint']:
            ids.add(self.state['pending']['input_checkpoint']['checkpoint_id'])
        return ids

    def record_failure(self,error):
        self.state.update(phase='paused',last_error=repr(error));self._write()


def experiment_queue_plan(experiment):
    """Each method segment owns its independently journaled evaluation tasks."""
    tasks=[];previous=None
    # The accepted preflight AR GSM8K is reused first. The other AR controls
    # remain background tasks and do not delay the first formal training round.
    for task in ['gsm8k']:
        task_id='original-ar-'+task
        tasks.append({'task_id':task_id,'kind':'baseline_evaluation','method':'original-ar','task':task,
            'depends_on':[] if previous is None else [previous],'reuse_requires_exact_identity':True,
            'max_new_tokens':experiment['task_configs'][task]['max_new_tokens']})
        previous=task_id
    final=experiment['training']['final_round'];interval=experiment['evaluation']['periodic_interval']
    boundaries=[*range(interval,final,interval),final]
    for method in experiment['methods']:
        for number in boundaries:
            actions=round_actions(number,final_round=final,model_interval=interval,
                rolling_interval=experiment['checkpoints']['rolling_full_interval'])
            task_id=f'{method}-through-r{number:04d}'
            tasks.append({'task_id':task_id,'kind':'training_segment','method':method,'through_round':number,
                'depends_on':[previous] if previous else [],'evaluation_tasks':list(actions.evaluate),
                'complete_only_after_evaluation_summaries':True})
            previous=task_id
    for task in [name for name in experiment['evaluation']['tasks'] if name!='gsm8k']:
        task_id='original-ar-'+task
        tasks.append({'task_id':task_id,'kind':'baseline_evaluation','method':'original-ar','task':task,
            'depends_on':[previous],'reuse_requires_exact_identity':True,
            'max_new_tokens':experiment['task_configs'][task]['max_new_tokens']})
        previous=task_id
    return {'schema_version':1,'configuration_sha256':fingerprint(experiment),'tasks':tasks,
            'max_retries':experiment['evaluation']['retries'],'pause_dependencies_on_failure':True,
            'single_scheduler_lock':'.runtime/scheduler.lock','npu_count':experiment['resources']['npu_count']}
