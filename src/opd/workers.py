"""Registered verl workers: resource placement and RPC dispatch remain in verl."""
import os
import time

import ray
from verl.single_controller.base import Worker
from verl.single_controller.base.decorator import Dispatch, register


class TrainingWorker(Worker):
    def _await_reply(self, sequence):
        import json
        import select
        deadline=time.monotonic()+self.rpc_timeout
        while time.monotonic()<deadline:
            if select.select([self.reply_pipe],[],[],min(1.,max(0.,deadline-time.monotonic())))[0]:
                line=self.reply_pipe.readline()
                if not line:raise RuntimeError(f'MM rank {self.rank} closed its reply pipe')
                reply=json.loads(line)
                if reply['session']==self.child_session and reply['sequence']==sequence:
                    if not reply['ok']:raise RuntimeError(f'MM rank {self.rank}: '+reply['error'])
                    return {'rank':self.rank,'assigned_npu':self.assigned_npu,'result':reply['result']}
            if self.child.poll() is not None:raise RuntimeError(f'MM rank {self.rank} exited {self.child.returncode}')
        self.child.kill();self.child.wait(timeout=10)
        raise TimeoutError(f'MM rank {self.rank} operation {sequence} exceeded {self.rpc_timeout}s')

    def _command(self, operation, args):
        import json
        self.command_sequence+=1
        self.child.stdin.write(json.dumps({'session':self.child_session,'sequence':self.command_sequence,
            'operation':operation,'args':args})+'\n');self.child.stdin.flush()
        return self._await_reply(self.command_sequence)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def initialize_backend(self, model_path, world_size, tensor_parallel, task_root, method='sft', teacher_identity=None):
        import json
        import subprocess
        import uuid
        from pathlib import Path
        from opd.config import load
        config=load('/workspace/resolved-config.json')
        assigned=ray.get_runtime_context().get_accelerator_ids()['NPU']
        if len(assigned)!=1:raise RuntimeError('Training worker must own one NPU')
        self.assigned_npu=int(assigned[0]);self.child_session=uuid.uuid4().hex;self.command_sequence=0
        self.rpc_timeout=config['resources']['worker_timeout_seconds']
        root=Path(task_root);(root/'logs').mkdir(exist_ok=True)
        read_fd,write_fd=os.pipe()
        self.reply_pipe=os.fdopen(read_fd,'r')
        env=dict(os.environ,RANK=str(self.rank),WORLD_SIZE=str(world_size),LOCAL_RANK='0',
            MASTER_ADDR='127.0.0.1',MASTER_PORT='29691',ASCEND_RT_VISIBLE_DEVICES=str(self.assigned_npu),
            OPD_TP=str(tensor_parallel),OPD_OWNER_PID=str(os.getpid()),OPD_MODEL_PATH=model_path,
            OPD_TASK_ROOT=str(root),OPD_CHILD_SESSION=self.child_session,OPD_METHOD=method,
            OPD_TEACHER_IDENTITY=json.dumps(teacher_identity),OPD_REPLY_FD=str(write_fd),
            OPD_RESIDENT=str(int(getattr(self,'resident',False))))
        from opd.backends.mindspeed_mm.environment import training_environment
        env=training_environment(env,config['project_root'])
        self.child_log=(root/'logs'/f'mm-rank-{self.rank:02d}.log').open('a')
        try:
            self.child=subprocess.Popen(['/opt/dopd-env/bin/python','/workspace/scripts/mindspeed_service.py'],
                env=env,stdin=subprocess.PIPE,stdout=self.child_log,stderr=subprocess.STDOUT,text=True,pass_fds=(write_fd,))
        finally:os.close(write_fd)
        return self._await_reply(0)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def update_actor(self, batch):
        return self._command('update',{'records':batch.non_tensor_batch['records'].tolist(),
            'teacher_version':batch.meta_info['teacher_version'],
            'rollout_version':batch.meta_info.get('rollout_version'),
            'verifier_identity':batch.meta_info.get('verifier_identity')})

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def checkpoint_operation(self, operation, arguments):
        if operation not in ['save','restore','export','share_weights']:raise ValueError('Invalid checkpoint operation')
        return self._command(operation,arguments)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def close_backend(self):
        result=self._command('close',{});self.child.wait(timeout=30);self.child_log.close();self.reply_pipe.close();return result



class InferenceWorker(Worker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def generate_partition(self, records, mode, options):
        owned=records[self.rank::self.world_size]
        if not owned:raise ValueError('Every reserved inference NPU must own real requests')
        prompts=[record['prompt_ids'] for record in owned]
        if mode=='teacher_labels':result=self.engine.generate_labels(prompts,options)
        elif mode=='student_rollout':
            result=self.engine.generate_diffusion(prompts,max_new_tokens=options['max_new_tokens'],
                greedy=False,seeds=[r['rollout_seed'] for r in owned])
        else:raise ValueError('Unknown generation phase')
        for record,row in zip(owned,result['rows'],strict=True):
            row.update(position=record['position'],source_id=record['source_id'])
        return {'rank':self.rank,'assigned_npu':self.assigned_npu,**result}

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def initialize_engine(self, model_path, identity, tokenizer_path=None):
        assigned = ray.get_runtime_context().get_accelerator_ids()["NPU"]
        if len(assigned) != 1:
            raise RuntimeError(f"Expected one NPU per TP=1 inference worker: {assigned}")
        os.environ["VLLM_PORT"] = str(23000 + 100 * self.rank)
        os.environ["VLLM_ASCEND_ENABLE_NZ"] = "0"
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        from opd.backends.vllm_ascend.engine import VllmEngine
        self.engine = VllmEngine(model_path, identity, tokenizer_path=tokenizer_path,
                                verified_source=getattr(self,'resident',False),
                                # Qwen3 BF16: 585 x 128-token pages = 7.998 GiB;
                                # eight 8192-token requests need 512 pages plus the null page.
                                kv_cache_blocks=585 if getattr(self,'resident',False) else None)
        self.assigned_npu = int(assigned[0])
        return {"rank": self.rank, "assigned_npu": self.assigned_npu,
                "visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
                "load_seconds": self.engine.load_seconds, "attestation": self.engine.attestation[0]}

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def evaluate_questions(self, prepared, result_root, decoding, diagnostic):
        from opd.evaluation.records import EvaluationRecords, performance_fields
        from opd.evaluation.identity import decoding_options
        from opd.config import TASK_COUNTS
        task_name=prepared['manifest']['task']
        store=EvaluationRecords(result_root,prepared['identity'],prepared['requests'],task=task_name,
                                expected_count=TASK_COUNTS[task_name],diagnostic=diagnostic,resume=True)
        receipts=[];policy=decoding_options(decoding)
        for request in prepared['requests'][self.rank::self.world_size]:
            previous=store.load_raw(request['doc_id'])
            if previous is not None:
                receipts.append({'doc_id':request['doc_id'],'reused':True,'elapsed_seconds':previous['elapsed_seconds']});continue
            ids=request['prompt_ids'];budget=request['generation']['max_gen_toks']
            if policy['mode']!='ar_greedy':
                generation=self.engine.generate_diffusion([ids],max_new_tokens=budget,greedy=True,
                    remasking_strategy=policy['remasking_strategy'],dynamic_threshold=policy['dynamic_threshold'])
            elif policy['mode']=='ar_greedy':generation=self.engine.generate_ar([ids],max_new_tokens=budget)
            else:raise ValueError('Unknown evaluation decoding')
            generated=generation['rows'][0];tokens=generated['token_ids']
            raw={'doc_id':request['doc_id'],'identity':prepared['identity'],'prompt_ids':ids,
                'token_ids':tokens,'raw_token_ids':generated.get('raw_tokens',tokens),'output_text':generated['text'],
                'weight_version':generated['weight_version'],'generated_tokens':len(tokens),
                'actual_request':generated['actual_request'],'finish_reason':'eos' if 151645 in tokens else 'length',
                'elapsed_seconds':generation['batch_seconds'],'forward_counts':generation['forward_counts'],
                'generation_audit':generated,'compute_observation':generation['compute_observation']}
            raw.update(performance_fields(raw,policy['mode']))
            try:store.save_raw(raw)
            except Exception as exc:
                import json
                from pathlib import Path
                from opd.checkpoint import atomic_text
                atomic_text(Path(result_root)/f'rejected-doc-{request["doc_id"]:05d}.json',
                    json.dumps({'error':repr(exc),'raw_record':raw},ensure_ascii=False)+'\n')
                raise
            receipts.append({'doc_id':request['doc_id'],'reused':False,'elapsed_seconds':raw['elapsed_seconds'],
                             'generated_tokens':len(tokens),'finish_reason':raw['finish_reason']})
        return {'rank':self.rank,'assigned_npu':self.assigned_npu,'questions':receipts}

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def close_engine(self):
        self.engine.close()
        return {"rank": self.rank, "engine_closed": True}



class ResidentWorker(TrainingWorker,InferenceWorker):
    """One verl-owned NPU, with isolated MM interpreter and resident vLLM."""
    resident=True

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def sync_student(self,descriptor,verify=False):
        return {'rank':self.rank,'assigned_npu':self.assigned_npu,
                **self.engine.sync_shared_weights(descriptor,verify=verify)}

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def close_backend(self):
        try:
            if hasattr(self,'engine'):self.engine.close()
        finally:
            if hasattr(self,'child') and self.child.poll() is None:
                super().close_backend()
        return {'rank':self.rank,'closed':True}
