"""The durable controller binds directly to the already tested verl/MM workers."""
from datetime import datetime,timezone
import json
from pathlib import Path
import time

import numpy as np
from verl import DataProto
from verl.trainer.ppo.ray_trainer import RayPPOTrainer

from .backends.vllm_ascend.engine import weight_identity
from .controller import RoundController
from .config import fingerprint
from .data import file_sha256
from .evaluation.retry import may_retry
from .journal_metrics import publish_committed_events,rewind_events
from .methods.common import response_cap,sample_seed
from .release import checkpoint_source_identity
from .trainer import OPDTrainer,write_json
from .workers import ResidentWorker


class PersistentOPDTrainer(OPDTrainer):
    resident_workers=True
    def __init__(self,experiment,run_root,*,handoff_root,method,resume=False,diagnostic=True):
        self.active_round=0;self.attempt=0;self.buffered_training_events=[];self.diagnostic=diagnostic
        super().__init__(experiment,run_root,method=method,generation_batch=experiment['training']['samples_per_round'])
        self.initial_loader_state=self.train_dataloader.state_dict()
        self.run_identity['diagnostic']=diagnostic;self.report['diagnostic']=diagnostic
        self.report['formal_training']=not diagnostic
        self.tokenizer_files={p.name:file_sha256(p) for p in Path(self.initial['root']).iterdir()
            if p.is_file() and ('token' in p.name or p.name in ['vocab.json','merges.txt','chat_template.jinja'])}
        self.report['run_identity']=self.run_identity;write_json(self.root/'identity.json',self.run_identity)
        self.controller=RoundController(self,handoff_root,resume=resume)

    def begin_attempt(self,number,attempt):
        self.active_round=number;self.attempt=attempt;self.buffered_training_events=[]
        self.round_started=time.monotonic();self.round_timing={}

    def _artifact_path(self,relative):
        path=self.root/relative
        return path.with_name(f'r{self.active_round:04d}-a{self.attempt:04d}-p{self.phase_number:06d}-'+path.name)

    def _next_phase_number(self,phase):return self.controller.journal.reserve_phase(phase,self.attempt)

    def _verifier_tag(self,preflight):
        return f'verifier-{self.completed_updates:06d}-a{self.attempt:04d}'+('-preflight' if preflight else '')

    def _emit_metric(self,event):
        event=dict(event,round=self.active_round,diagnostic=self.diagnostic)
        event.setdefault('recorded_at_utc',datetime.now(timezone.utc).isoformat())
        event['identity']=dict(event['identity'],attempt=self.attempt)
        if event['kind']=='training':
            event['event_id']=f'a{self.attempt:04d}-'+event['event_id']
            self.buffered_training_events.append(event);return
        event['event_id']=f'a{self.attempt:04d}-'+event['event_id']
        if event['kind']=='generation':
            event['identity'].update(data=self.run_identity['data_sha256'],code=self.run_identity['code_sha256'],
                tokenizer=self.tokenizer_files,
                protocol={'diffusion':self.experiment['diffusion'],'sft_labels':self.experiment['method_configs']['sft']['label_generation']},
                backend={'image':self.runtime_manifest['image'],'versions':self.runtime_manifest.get('source_snapshot')})
        super()._emit_metric(event)

    def reset_to_committed(self,state):
        self.completed_updates=state['optimizer_step'];self.active_round=state['completed_round'];self.attempt=state['attempt']
        checkpoint=state['checkpoint']
        self.train_dataloader.load_state_dict(checkpoint['progress']['dataloader'] if checkpoint else self.initial_loader_state)
        self.data_iterator=iter(self.train_dataloader)

    def generate_round(self,weights):
        records=next(self.data_iterator)['records'];training=self.experiment['training']
        start=(self.active_round-1)*training['samples_per_round']
        if [r['position'] for r in records]!=list(range(start,start+training['samples_per_round'])):
            raise RuntimeError('Round dataloader would repeat or omit source positions')
        if self.method=='sft':
            rows,_=self._generation(records,phase='teacher_labels',identity=self.teacher,
                options=self.experiment['method_configs']['sft']['label_generation'])
            examples=[dict(record,teacher_token_ids=row['token_ids'],teacher_weight_version=self.teacher['sha256'],teacher_request=row)
                for record,row in zip(records,rows,strict=True)]
        else:
            for record in records:record['rollout_seed']=sample_seed(record['round'],record['sample_index'],0,seed=training['seed'])
            rows,_=self._generation(records,phase='student_rollout',identity=weights,
                options={'max_new_tokens':response_cap(self.active_round,self.experiment)})
            examples=[dict(record,student_rollout=row) for record,row in zip(records,rows,strict=True)]
            if self.method=='dopd-top16':self._verify_examples(examples)
        return examples

    def _ensure_resident(self,checkpoint,weights):
        if self.phase_group is not None:return
        if checkpoint:
            source_identity=checkpoint_source_identity(checkpoint,self.run_identity,
                self.controller.journal.state.get('continuations',[]))
        began=time.monotonic()
        group=self._acquire(ResidentWorker,'training');self.actor_rollout_wg=group
        # Inference is constructed first, before MM reserves its training memory.
        source=self.teacher if self.method=='sft' else self.initial
        inference=group.initialize_engine(source['root'],source)
        initialized=group.initialize_backend(self.initial['root'],16,2,str(self.root),self.method,
            self.teacher if self.method!='sft' else None)
        if len({r['assigned_npu'] for r in initialized})!=16:raise RuntimeError('Incomplete resident resource mapping')
        write_json(self._artifact_path('logs/resident-initialization.json'),{'training':initialized,'inference':inference})
        if checkpoint:
            restored=group.checkpoint_operation('restore',{'checkpoint_root':checkpoint['root'],'path':checkpoint['path'],
                'run_identity':source_identity,'expected_id':checkpoint['checkpoint_id']})
            if any(r['result']['controller']!=checkpoint['progress'] for r in restored):raise RuntimeError('Restored controller/data progress changed')
            self.completed_updates=checkpoint['progress']['optimizer_step']
            write_json(self._artifact_path('logs/training-restored.json'),restored)
        self.sync_count=0
        if self.method!='sft':self._sync_weights(weights)
        self.round_timing['initialization']=time.monotonic()-began

    def _start_generation(self,phase,identity):
        self._ensure_resident(self.controller.journal.state['checkpoint'],self.controller.journal.state['weights'])
        self.phase_number=self._next_phase_number(phase);self.generation_started=time.monotonic()
        return self.phase_group,[]

    def _finish_generation(self,phase):
        self.round_timing['generation']=time.monotonic()-self.generation_started

    def open_training(self,checkpoint):
        self._ensure_resident(checkpoint,self.controller.journal.state['weights'])

    def update_round(self,examples,weights):
        began=time.monotonic()
        batch_size=self.experiment['training']['effective_batch']
        for start in range(0,len(examples),batch_size):
            batch=DataProto.from_single_dict({'records':np.array(examples[start:start+batch_size],dtype=object)},
                meta_info={'teacher_version':self.teacher['sha256'],'rollout_version':weights['sha256'],
                           'verifier_identity':self.verifier_identity})
            self._record_update(RayPPOTrainer._update_actor(self,batch))
        if self.completed_updates!=self.active_round*self.experiment['training']['updates_per_round']:
            raise RuntimeError('Round ended at a different optimizer update')
        self.round_timing['update']=time.monotonic()-began

    def _sync_weights(self,weights):
        began=time.monotonic()
        replies=self.phase_group.checkpoint_operation('share_weights',{'identity':weights})
        descriptor=replies[0]['result']
        if any(r['result']['optimizer_step']!=self.completed_updates for r in replies):raise RuntimeError('Shared model step differs from controller')
        results=self.phase_group.sync_student(descriptor,self.sync_count<2)
        if any(r['weight_version']!=weights['sha256'] for r in results):raise RuntimeError('Inference did not accept the MM weight version')
        self.sync_count+=1
        self.round_timing['weight_sync']=time.monotonic()-began
        write_json(self._artifact_path('logs/weight-sync.json'),{'version':weights,'bytes':descriptor['bytes'],
            'seconds':self.round_timing['weight_sync'],'workers':results})

    def sync_updated_weights(self):
        version={'kind':'resident_mm_update','run_id':self.run_id,'code_sha256':self.run_identity['code_sha256'],
                 'optimizer_step':self.completed_updates,'attempt':self.attempt,
                 'source':self.controller.journal.state['weights']['sha256']}
        weights={'root':self.initial['root'],'sha256':fingerprint(version),'runtime':version}
        if self.method!='sft':self._sync_weights(weights)
        return weights

    def finish_round(self):
        seconds=time.monotonic()-self.round_started
        self._emit_metric(dict(event_id=f'round-{self.active_round}',run_id=self.run_id,kind='phase',status='completed',
            method=self.method,round=self.active_round,optimizer_step=self.completed_updates,task=None,
            phase='resident_round',diagnostic=self.diagnostic,weight_version=self.controller.journal.state['weights']['sha256'],
            identity=self.run_identity,metrics={'timing_s/round':seconds,'resource/allocated_npu_seconds':seconds*16,
                'resource/resident_npus':16,**{'timing_s/'+k:v for k,v in self.round_timing.items()}}))

    def rewind_metrics(self,boundary):
        rewind_events(self.root,boundary)

    def prepare_round_commit(self):
        expected=self.experiment['training']['updates_per_round']
        if len(self.buffered_training_events)!=expected:raise RuntimeError('Round metric buffer omitted an optimizer update')
        progress=self._state('publishing');path=self._artifact_path('logs/committed-training-events.json')
        write_json(path,self.buffered_training_events)
        return progress,{'path':str(path),'sha256':file_sha256(path)}

    def save_round(self,pending):
        began=time.monotonic()
        args={'checkpoint_root':pending['save']['full_root'],'round_number':pending['round'],
            'controller_state':pending['save']['progress'],'run_identity':self.run_identity,
            'permanent':pending['actions']['permanent_full'],'include_inference_model':pending['actions']['permanent_full']}
        receipts=self.phase_group.checkpoint_operation('save',args)
        if len({r['result']['checkpoint_id'] for r in receipts})!=1:raise RuntimeError('Checkpoint publication IDs disagree')
        write_json(self._artifact_path('logs/checkpoint-published.json'),receipts[0])
        self.round_timing['checkpoint']=time.monotonic()-began

    def export_round_model(self,pending,source_id):
        receipts=self.phase_group.checkpoint_operation('export',{'checkpoint_root':pending['save']['model_root'],
            'round_number':pending['round'],'run_identity':self.run_identity,'source_checkpoint_id':source_id})
        if len({r['result']['checkpoint_id'] for r in receipts})!=1:raise RuntimeError('Model publication IDs disagree')
        write_json(self._artifact_path('logs/model-published.json'),receipts[0])

    def identify_weights(self,path):return weight_identity(path)

    def publish_committed_metrics(self,record):publish_committed_events(self.root,record)

    def close_training(self,failed=False):
        if self.phase_group is None and self.phase_pool is None:return
        self.phase_started=time.monotonic()  # Resident rounds account for their own allocated time.
        if failed:
            self._pause(getattr(self,'current_phase','training'),RuntimeError('Durable round interrupted'))
        else:self._release('training')

    def evaluate_task(self,spec,*,completed_only=False):
        if not completed_only:self.close_training()
        if spec['run_identity']!=self.run_identity:raise ValueError('Evaluation belongs to another immutable run')
        task_config=self.experiment['task_configs'][spec['task']]
        self.active_round=spec['round']
        result=self.evaluate_published(spec['weights'],checkpoint_id=spec['weight_checkpoint_id'],
            doc_ids=list(range(task_config['doc_count'])),task_name=spec['task'],decoding=spec.get('decoding_mode','dynamic_greedy'),
            resume=True,max_retries=0,completed_only=completed_only)  # One durable retry budget.
        if result is None:return None
        summary=result['summary']['summary']
        if summary['identity']['weights']!=spec['weights']['sha256']:raise ValueError('Scored weight identity changed')
        return dict(summary,weight_version=spec['weights']['sha256']),result['summary_sha256']

    def retryable_evaluation_error(self,error):return may_retry(error,0,1) and not self.resource_release_failed

    def fit_rounds(self,*,stop_round=None):return self.controller.run(stop_round=stop_round)
