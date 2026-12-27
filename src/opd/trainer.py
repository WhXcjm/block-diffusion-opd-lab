"""OPD phases on verl's actual trainer, stateful loader and worker groups."""
import inspect
from datetime import datetime,timezone
import json
import subprocess
from pathlib import Path
import time

import numpy as np
from omegaconf import OmegaConf
import ray
from ray.util.placement_group import remove_placement_group
from torch.utils.data import SequentialSampler
from transformers import AutoTokenizer
from verl import DataProto
from verl.single_controller.ray import RayClassWithInitArgs,RayWorkerGroup,ResourcePoolManager
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.trainer.ppo.utils import Role

from opd.backends.vllm_ascend.engine import weight_identity
from opd.checkpoint import atomic_text
from opd.config import METHODS, fingerprint
from opd.data import file_sha256
from opd.evaluation.records import EvaluationRecords
from opd.evaluation.retry import may_retry
from opd.metrics import append_event,generation_request_identity
from opd.methods.common import response_cap,sample_seed
from opd.resources import release_phase_resources,ResourceCleanupError,available_npus,create_phase_pool
from opd.training_data import OrderedPromptDataset,collate_records
from opd.training_metrics import teacher_counter_metrics
from opd.workers import InferenceWorker,TrainingWorker


def write_json(path,value):atomic_text(path,json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


class OPDTrainer(RayPPOTrainer):
    """Replace PPO objectives with OPD; retain verl's data and actor dispatch.

    The resident trainer and independent evaluator share resource allocation,
    generation, scoring and metric publication.
    """
    def __init__(self, experiment, run_root, *, method='sft', generation_batch=16):
        if method not in METHODS: raise ValueError('Unknown training method')
        self.experiment=experiment;self.root=Path(run_root);self.method=method
        for name in ['logs','rollouts','checkpoints','eval']:(self.root/name).mkdir(exist_ok=True)
        self.run_id = self.root.name
        self.completed_updates=0;self.phase_pool=None;self.phase_group=None;self.phase_number=0
        self.resource_release_failed=False
        root=Path(experiment['project_root']);dataset=OrderedPromptDataset(experiment)
        self.initial=weight_identity(root/experiment['training']['initialization'])
        self.teacher=weight_identity(root/experiment['training']['teacher'])
        self.runtime_manifest=json.loads((self.root/'manifest.json').read_text())
        self.run_id=self.runtime_manifest.get('run_id',self.run_id)
        self.run_identity={'run_id':self.run_id,'method':method,'diagnostic':True,
            'configuration_sha256':fingerprint(experiment),'data_sha256':fingerprint(dataset.identity),
            'initial_weights_sha256':self.initial['sha256'],'teacher_weights_sha256':self.teacher['sha256'],
            'code_sha256':fingerprint(self.runtime_manifest['source_files']),'image':self.runtime_manifest['image']}
        tokenizer=AutoTokenizer.from_pretrained(self.initial['root'],local_files_only=True)
        config=OmegaConf.create({'actor_rollout_ref':{'hybrid_engine':True,'model':{},
            'actor':{'use_kl_loss':False,'optim':{}},'rollout':{'multi_turn':{'enable':False},'temperature':1.0}},
            'algorithm':{'use_kl_in_reward':False,'adv_estimator':'reinforce'},
            'critic':{'enable':False},'reward':{'reward_model':{'enable':False}},
            'data':{'train_batch_size':8,'gen_batch_size':generation_batch,'val_batch_size':1,
                'dataloader_num_workers':0,'validation_shuffle':False},
            'trainer':{'project_name':'opd','experiment_name':self.run_id,'device':'npu',
                'total_epochs':1,'total_training_steps':experiment['training']['total_updates'],
                'use_legacy_worker_impl':'enable'}})
        manager=ResourcePoolManager({'opd_stage':[16]},{Role.ActorRollout:'opd_stage'})
        super().__init__(config,tokenizer,{Role.ActorRollout:ray.remote(TrainingWorker)},manager,
            train_dataset=dataset,val_dataset=[dataset[0]],collate_fn=collate_records,
            train_sampler=SequentialSampler(dataset),device_name='npu')
        self.report={'passed':False,'run_id':self.run_id,'method':method,'diagnostic':True,
            'formal_training':False,'data_kind':('frozen_prompts_with_actual_vllm_teacher_labels' if method=='sft'
                else 'frozen_prompts_with_native_vllm_student_trajectories_and_real_causal_teacher'),
            'run_identity':self.run_identity,'phases':[],'updates':[],
            'verl_entries':{'trainer':inspect.getsourcefile(RayPPOTrainer),
                'dataloader':type(self.train_dataloader).__module__+'.'+type(self.train_dataloader).__name__,
                'actor_dispatch':inspect.getsourcefile(RayPPOTrainer._update_actor)}}
        write_json(self.root/'effective-config.json',experiment)
        write_json(self.root/'identity.json',self.run_identity)
        self.verifier_identity=None;self.verifier_source=None
        if method=='dopd-top16':
            source=root/'assets/data/opdlm/source.json'
            if file_sha256(source)!=experiment['training']['source_data_sha256']:
                raise ValueError('Verifier raw training data differs from the frozen source')
            # Parse the immutable source once per controller lifetime, not per
            # round or per worker; retain only fields consumed by the verifier.
            with source.open(encoding='utf8') as stream:raw=json.load(stream)
            self.verifier_source=[{key:row.get(key) for key in ['domain','ground_truth_answer','fn_name','tests_json']} for row in raw]
            del raw
            self._verify_examples([])

    def _state(self, phase):
        state={'phase':phase,'run_identity':self.run_identity,'optimizer_step':self.completed_updates,
            'sample_position':self.completed_updates*self.experiment['training']['effective_batch'],
            'dataloader':self.train_dataloader.state_dict()}
        write_json(self.root/'state.json',state);return state

    def _emit_metric(self,event):append_event(self.root/'metrics.jsonl',event)

    def _artifact_path(self,relative):return self.root/relative

    def _verifier_tag(self,preflight):
        return f'verifier-{self.completed_updates:06d}'+('-preflight' if preflight else '')

    def _next_phase_number(self,phase):return self.phase_number+1

    def _acquire(self, worker, phase, *, weight_version=None):
        if self.phase_group is not None or self.phase_pool is not None or self.resource_release_failed:
            raise RuntimeError('Release the preceding stage before allocating another')
        self._state(phase);self.phase_number=self._next_phase_number(phase)
        self.phase_weight_version=weight_version
        self.current_phase=phase
        self.phase_start_update=self.completed_updates
        self.phase_started=time.monotonic()
        create_phase_pool(self.resource_pool_manager.create_resource_pool)
        self.phase_pool=self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
        self.phase_pool.max_colocate_count=1
        self.phase_group=self.ray_worker_group_cls(self.phase_pool,RayClassWithInitArgs(ray.remote(worker)),
            device_name='npu',name_prefix=f'opd_{self.phase_number}_{phase}',ray_wait_register_center_timeout=120)
        return self.phase_group

    def _release(self, phase, *, clean=True):
        if self.phase_group is None and self.phase_pool is None:return
        close=(lambda group:group.close_backend() if phase=='training' else group.close_engine()) if clean else None
        cleanup=release_phase_resources(self.phase_group,self.phase_pool,close=close,
            kill=lambda actor:ray.kill(actor,no_restart=True),remove=remove_placement_group,
            available=lambda:available_npus(ray.available_resources(),ray._private.state.available_resources_per_node()))
        self.phase_group=None;self.phase_pool=None
        self.resource_release_failed=bool(cleanup['errors']) or not cleanup['all_npus_released']
        if self.resource_release_failed:self._state('paused_resource_cleanup_failed')
        seconds=time.monotonic()-self.phase_started
        phase_identity=dict(self.run_identity)
        weight_version=self.phase_weight_version
        if weight_version is None:
            weight_version=f'{self.run_id}:updates:{self.phase_start_update}:{self.completed_updates}'
            phase_identity.update(weight_identity_kind='training_step_range',
                start_optimizer_step=self.phase_start_update,end_optimizer_step=self.completed_updates)
        successful=clean and not self.resource_release_failed
        released=16 if cleanup['all_npus_released'] else None
        record={'phase':phase,'seconds':seconds,'released_npus':released,'allocated_npu_seconds':seconds*16,
                'successful':successful,'cleanup':cleanup}
        self.report['phases'].append(record)
        self._emit_metric(dict(event_id=f'phase-{self.phase_number}',run_id=self.run_id,
            kind='phase',status='completed' if successful else 'failed',method=self.method,round=1,optimizer_step=self.completed_updates,
            task=None,phase=phase,diagnostic=True,weight_version=weight_version,
            identity=phase_identity,metrics={'timing_s/phase':seconds,'resource/allocated_npu_seconds':seconds*16,
                                               'resource/released_npus':released}))
        if self.resource_release_failed:raise ResourceCleanupError(json.dumps(cleanup))

    def _pause(self, phase, error):
        self.report['error']=repr(error)
        self._state('paused')
        if self.phase_group is not None or self.phase_pool is not None:
            try:self._release(phase,clean=False)
            except BaseException as cleanup_error:self.report['cleanup_error']=repr(cleanup_error)

    def _start_generation(self,phase,identity):
        group=self._acquire(InferenceWorker,phase,weight_version=identity['sha256'])
        initialized=group.initialize_engine(identity['root'],identity)
        if len({r['assigned_npu'] for r in initialized})!=16:raise RuntimeError('Inference mapping is incomplete')
        return group,initialized

    def _finish_generation(self,phase):self._release(phase)

    def _generation(self, records, *, phase, identity, options):
        group,initialized=self._start_generation(phase,identity)
        results=group.generate_partition(records,phase,options)
        rows=sorted([row for result in results for row in result['rows']],key=lambda r:r['position'])
        if ([r['position'] for r in rows]!=[r['position'] for r in records]
                or any(row['weight_version']!=identity['sha256'] for row in rows)):
            raise RuntimeError('Generation omitted/duplicated samples or used another weight version')
        for result in results:
            self._emit_metric(dict(event_id=f'{phase}-{self.phase_number}-{result["rank"]}',run_id=self.run_id,
                kind='generation',status='completed',method=self.method,round=records[0]['round'],
                optimizer_step=self.completed_updates,task=None,phase=phase,diagnostic=True,
                weight_version=identity['sha256'],identity=dict(generation_request_identity(result['rows']),
                    provenance=self.run_identity,rank=result['rank']),metrics={
                    'generation/requests':len(result['rows']),'generation/tokens':sum(len(r['token_ids']) for r in result['rows']),
                    'generation/max_new_tokens':result['rows'][0]['actual_request']['max_tokens'],
                    'timing_s/generation':result['batch_seconds'],
                    **{f'forward/{p}/{k}':v for p,counts in result['forward_counts'].items() for k,v in counts.items()}}))
        evidence={'phase':phase,'identity':identity,'initialization':initialized,'ranks':results}
        write_json(self._artifact_path(f'rollouts/{phase}-{self.phase_number:03d}.json'),evidence)
        self._finish_generation(phase)
        return rows,evidence

    def _record_update(self, results):
        if len(results)!=16 or len({r['assigned_npu'] for r in results})!=16:raise RuntimeError('Training NPU coverage failed')
        updates=[r['result'] for r in sorted(results,key=lambda r:r['rank'])];first=updates[0]
        expected=self.completed_updates+1
        if any(u['optimizer_step']!=expected or u['sample_metrics']!=first['sample_metrics'] for u in updates):
            raise RuntimeError('Training rank receipts disagree on samples or update progress')
        positions=[s['sample_index'] for s in first['sample_metrics']]
        if positions!=list(range(self.completed_updates*8,expected*8)):
            raise RuntimeError('Native update sample coverage disagrees with the loader')
        if not all(any('mindspeed_mm/training.py' in frame['file'] for frame in u['call_stack']) for u in updates):
            raise RuntimeError('Native MM train_step was not executed')
        self.completed_updates=expected
        metrics={'train/loss':first['loss'],'train/gradient_norm_pre_clip':first['gradient_norm'],
            'train/learning_rate_used':first['learning_rate_used'],'train/next_learning_rate':first['next_learning_rate'],
            'train/samples':len(positions),'train/supervised_tokens':first['model_metrics']['supervised_tokens'],
            'resource/participating_npus':16,'resource/tp':2,'resource/dp':8,
            'timing_s/update_rank_max':max(u['seconds'] for u in updates),
            'resource/update_npu_seconds':sum(u['seconds'] for u in updates)}
        for key in ['model_forward_calls','input_token_positions','q_projection_calls_including_recompute']:
            if any(updates[d*2][key]!=updates[d*2+1][key] for d in range(8)):
                raise RuntimeError('TP peers disagree on forward counters')
            metrics['forward/logical_'+key]=sum(u[key] for u in updates[::2])
            metrics['forward/all_rank_'+key]=sum(u[key] for u in updates)
        for key in first['phase_seconds']:
            metrics['timing_s/'+key+'_rank_max']=max(u['phase_seconds'][key] for u in updates)
        for key,value in first['model_metrics'].items():
            if key not in ['sample_count','supervised_tokens','sample_mean_loss']:
                metrics['train/'+key]=value
        if 'teacher_scoring' in first:
            metrics.update(teacher_counter_metrics(
                [u['teacher_scoring'] for u in updates], tensor_parallel=2,
                replicated_branches=self.method == 'visopd'))
            metrics['timing_s/teacher_scoring_rank_max']=max(u['teacher_scoring']['seconds'] for u in updates)
        artifact=self._artifact_path(f'logs/update-{expected:06d}.json')
        if not getattr(self,'resident_workers',False):write_json(artifact,results)
        self.report['updates'].append({'optimizer_step':expected,'sample_positions':positions,
            'metrics':metrics,'receipt':None if getattr(self,'resident_workers',False) else str(artifact.relative_to(self.root))})
        self._emit_metric(dict(event_id=f'update-{expected}',run_id=self.run_id,
            kind='training',status='completed',method=self.method,round=1,optimizer_step=expected,task=None,
            phase='training_update',diagnostic=True,weight_version=f'{self.run_id}:update:{expected}',
            identity=dict(self.run_identity,sample_positions=positions,weight_identity_kind='unpublished_training_step'),
            metrics=metrics))

    def _harness(self, operation, request):
        """Only the pinned CPU environment imports harness and its scorer."""
        root=Path(self.experiment['project_root'])
        tag=f"harness-{request.get('task','gsm8k')}-{operation}-{fingerprint(request)[:16]}"
        request_file=self.root/'logs'/(tag+'-request.json')
        response_file=self.root/'logs'/(tag+'-response.json')
        value=dict(request,operation=operation,response_file=str(response_file))
        write_json(request_file,value)
        with (self.root/'logs'/(tag+'.log')).open('a') as log:
            subprocess.run([str(root/'env/harness/bin/python'),'/workspace/scripts/harness_service.py',str(request_file)],
                stdout=log,stderr=subprocess.STDOUT,check=True,timeout=self.experiment['resources']['worker_timeout_seconds'])
        return dict(json.loads(response_file.read_text()),response_file=str(response_file))

    def _verify_examples(self, examples):
        from opd.verification import verification_request,validate_verification,request_isolated_verification
        root=Path(self.experiment['project_root']);tokenizer_path=Path(self.initial['root'])
        files={p.name:file_sha256(p) for p in tokenizer_path.iterdir() if p.is_file()
            and ('token' in p.name or p.name in ['vocab.json','merges.txt','chat_template.jinja'])}
        items=[{'request':verification_request(record,self.experiment['training']['source_data_sha256']),
                'response_ids':record['student_rollout']['raw_tokens'],
                'source_record':self.verifier_source[record['source_id']]} for record in examples]
        tag=self._verifier_tag(not examples)
        request_file=self.root/'logs'/f'{tag}-request.json';response_file=self.root/'logs'/f'{tag}-response.json'
        write_json(request_file,{'project_root':str(root),'tokenizer_path':str(tokenizer_path),'tokenizer_files':files,
            'source_data_sha256':self.experiment['training']['source_data_sha256'],'items':items,'response_file':str(response_file)})
        result=request_isolated_verification(request_file,timeout=self.experiment['resources']['worker_timeout_seconds'])
        if self.verifier_identity is not None and self.verifier_identity!=result['identity_sha256']:
            raise ValueError('Training verifier changed after its preflight')
        self.verifier_identity=result['identity_sha256']
        if len(result['results'])!=len(examples):raise ValueError('Verifier omitted or repeated a sample')
        for record,verified in zip(examples,result['results'],strict=True):
            record['verification']=verified
            validate_verification(record,expected_identity_sha256=self.verifier_identity,
                source_data_sha256=self.experiment['training']['source_data_sha256'])
        return examples

    def _publish_evaluation_metric(self,task):
        event=task['metric_event']
        if (fingerprint(event)!=task['metric_event_sha256'] or event['event_id']!='evaluation-'+task['task_id']
                or event['run_id']!=self.run_id or event['weight_version']!=task['weights']['sha256']):
            raise ValueError('Completed evaluation metric identity changed')
        self._emit_metric(event)

    def evaluate_published(self, weight, *, checkpoint_id, doc_ids, decoding='diffusion',resume=False,max_retries=None,
                           task_name='gsm8k',completed_only=False,reuse_source=None):
        task_config=self.experiment['task_configs'][task_name]
        expected_count=task_config['doc_count']
        if (not doc_ids or len(doc_ids)!=len(set(doc_ids))
                or any(type(i) is not int or not 0<=i<expected_count for i in doc_ids)):
            raise ValueError('Invalid evaluation question IDs')
        if max_retries is not None and not 0<=max_retries<=self.experiment['evaluation']['retries']:
            raise ValueError('Evaluation retries must stay within the frozen maximum')
        from opd.evaluation.identity import result_directory, decoding_options
        policy=decoding_options(decoding);decoding=policy['mode']
        result_root=result_directory(self.root,task_name,checkpoint_id,decoding)
        task_path=result_root/'task.json'
        if completed_only:
            if not resume:raise ValueError('Completion recovery requires explicit resume')
            if not task_path.exists() or json.loads(task_path.read_text())['state']!='completed':return None
        from opd.evaluation.identity import preparation_request
        request=preparation_request(self.experiment,self.runtime_manifest,self.root,
            {'checkpoint_id':checkpoint_id,'weights':weight},task_name,decoding,doc_ids=doc_ids,
            reuse_source=reuse_source or getattr(self,'reuse_source',None))
        request['resume']=resume
        prepared=self._harness('prepare',request)
        task={'task_id':fingerprint({'checkpoint_id':checkpoint_id,'identity':prepared['identity']}),
            'checkpoint_id':checkpoint_id,'weights':weight,'identity':prepared['identity'],
            'doc_ids':doc_ids,'state':'pending','attempts':[],'result_root':str(result_root),
            'max_retries':self.experiment['evaluation']['retries'] if max_retries is None else max_retries}
        store=EvaluationRecords(result_root,prepared['identity'],prepared['requests'],task=task_name,
                                expected_count=expected_count,diagnostic=request['diagnostic'],resume=True)
        if resume and task_path.exists():
            previous=json.loads(task_path.read_text())
            if any(previous[key]!=task[key] for key in ['task_id','checkpoint_id','weights','identity','doc_ids']):
                raise ValueError('Persisted evaluation task identity changed')
            if previous['state']=='completed':
                summary=store.verify_summary()
                if (previous['summary_sha256']!=file_sha256(result_root/'summary.json')
                        or previous['summary']['summary']!=summary):raise ValueError('Completed task summary changed')
                self._publish_evaluation_metric(previous)
                return previous
            task['attempts']=previous['attempts']
            task['accounting']=previous.get('accounting',{'generation_seconds':None,'allocated_seconds':None})
        if completed_only:raise RuntimeError('Completed evaluation changed while recovering it')
        if 'accounting' not in task and (result_root/'generation-accounting.json').exists():
            account=json.loads((result_root/'generation-accounting.json').read_text())
            task['accounting']={'generation_seconds':account['generation_seconds'],'allocated_seconds':account['allocated_npu_seconds']}
        generation_seconds=task.get('accounting',{}).get('generation_seconds',0.0)
        allocated_seconds=task.get('accounting',{}).get('allocated_seconds',0.0)
        if task['attempts'] and any(store.load_raw(r['doc_id']) is not None for r in prepared['requests']):
            # Older interrupted tasks could have saved answers with zero timing.
            if generation_seconds==0:generation_seconds=None
            if allocated_seconds==0:allocated_seconds=None
        task['accounting']={'generation_seconds':generation_seconds,'allocated_seconds':allocated_seconds}
        write_json(task_path,task)
        for number in range(task['max_retries']+1):
            attempt={'number':number,'state':'running','weight_version':weight['sha256']}
            task['attempts'].append(attempt);task['state']='running';write_json(task_path,task)
            try:
                if any(store.load_raw(r['doc_id']) is None for r in prepared['requests']):
                    prior_generation,prior_allocated=generation_seconds,allocated_seconds
                    generation_seconds=allocated_seconds=None
                    task['accounting']={'generation_seconds':None,'allocated_seconds':None}
                    write_json(task_path,task)  # Raw outputs can survive a failed RPC or hard exit.
                    group=self._acquire(InferenceWorker,'evaluation',weight_version=weight['sha256'])
                    attempt['initialization']=group.initialize_engine(weight['root'],weight,self.initial['root'])
                    if len({r['assigned_npu'] for r in attempt['initialization']})!=16:
                        raise RuntimeError('Evaluation did not allocate 16 distinct NPUs')
                    began=time.monotonic()
                    attempt['ranks']=group.evaluate_questions(prepared,str(result_root),decoding,request['diagnostic'])
                    generation_seconds=(prior_generation+time.monotonic()-began) if prior_generation is not None else None
                    self._release('evaluation')
                    allocated_seconds=(prior_allocated+self.report['phases'][-1]['allocated_npu_seconds']) if prior_allocated is not None else None
                    task['accounting']={'generation_seconds':generation_seconds,'allocated_seconds':allocated_seconds}
                    write_json(task_path,task)
                    ids=[q['doc_id'] for r in attempt['ranks'] for q in r['questions']]
                    if sorted(ids)!=sorted(doc_ids):raise RuntimeError('Evaluation worker coverage differs from the question manifest')
                scored=self._harness('score',dict(request,
                    prepared_file=prepared['response_file'],
                    generation_seconds=generation_seconds,allocated_npu_seconds=allocated_seconds))
                if scored['summary']['doc_ids']!=sorted(doc_ids):raise RuntimeError('Scored question identity changed')
                event_identity={'data':prepared['identity']['data'],
                    'protocol':{'prompt':prepared['identity']['prompt'],'decoding':prepared['identity']['decoding']},
                    'scorer':prepared['identity']['scorer']}
                question_manifest=result_root/'question-manifest.json';scores=result_root/'score-records.jsonl'
                write_json(question_manifest,{'task':task_name,'data':event_identity['data'],'doc_ids':sorted(doc_ids)})
                score_rows=[{'doc_id':i,'correct':store.load(i)['correct'],'weight_version':weight['sha256'],
                             'identity':event_identity} for i in sorted(doc_ids)]
                atomic_text(scores,''.join(json.dumps(row)+'\n' for row in score_rows))
                summary=scored['summary']
                event=dict(event_id='evaluation-'+task['task_id'],run_id=self.run_id,
                    kind='evaluation',status='completed',method=self.method,round=0,optimizer_step=self.completed_updates,
                    task=task_name,phase='independent_evaluation',diagnostic=request['diagnostic'],weight_version=weight['sha256'],
                    identity=event_identity,evidence={'question_manifest':{'path':str(question_manifest.relative_to(self.root)),
                        'sha256':file_sha256(question_manifest)},'score_records':{'path':str(scores.relative_to(self.root)),
                        'sha256':file_sha256(scores)}},metrics={'eval/doc_count':len(doc_ids),'eval/expected_docs':len(doc_ids),
                        'eval/correct':summary['correct'],'eval/accuracy':summary['accuracy'],
                        'generation/tokens':summary['generated_tokens'],'generation/max_new_tokens':task_config['max_new_tokens'],
                        'timing_s/generation':generation_seconds,'timing_s/scoring':scored['scoring_seconds'],
                        'resource/allocated_npu_seconds':allocated_seconds},
                    recorded_at_utc=datetime.now(timezone.utc).isoformat())
                attempt['state']='completed';task.update(state='completed',summary=scored,
                    summary_sha256=file_sha256(result_root/'summary.json'),metric_event=event,
                    metric_event_sha256=fingerprint(event));write_json(task_path,task)
                self._publish_evaluation_metric(task)
                return task
            except BaseException as exc:
                if task['state']=='completed':
                    # A committed summary/event payload is replayed verbatim
                    # after an interrupted append, never re-scored/re-timestamped.
                    self._state('paused_metric_publication');raise
                attempt.update(state='failed',error=repr(exc));task['state']='paused'
                write_json(task_path,task)
                self._state('paused')
                if self.phase_group is not None or self.phase_pool is not None:
                    try:self._release('evaluation',clean=False)
                    except BaseException as cleanup_error:attempt['cleanup_error']=repr(cleanup_error)
                    allocated_seconds=(allocated_seconds+self.report['phases'][-1]['allocated_npu_seconds']) if allocated_seconds is not None else None
                retry=not self.resource_release_failed and may_retry(exc,number,task['max_retries'])
                task['state']='retry_pending' if retry else 'paused'
                task['accounting']={'generation_seconds':generation_seconds,'allocated_seconds':allocated_seconds}
                write_json(task_path,task)
                if not retry:raise
