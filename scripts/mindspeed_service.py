"""Persistent MM child owned by one verl worker; JSON commands never emulate training."""
import json
import os
from pathlib import Path
import sys
import time
import traceback

from opd.backends.mindspeed_mm.lifetime import bind_parent_lifetime
if __name__=='__main__':bind_parent_lifetime()


def respond(reply,value,*,sequence,session,rank,operation):
    if value['ok'] and operation in ['initialize','restore']:
        import torch
        boundary={'operation':operation,'rank':rank,'pid':os.getpid(),'session':session,
                  'wall_start':time.time(),'monotonic_start':time.monotonic()}
        print(json.dumps({'device_boundary':'begin',**boundary}),flush=True)
        torch.npu.synchronize()
        boundary.update(wall_end=time.time(),monotonic_end=time.monotonic())
        print(json.dumps({'device_boundary':'completed',**boundary}),flush=True)
        value['result']['device_completion']=boundary
    if value['ok'] and operation=='share_weights':
        # MM and inference use separate allocators on the same NPU. Return
        # unused training blocks before handing the device back to inference.
        import torch
        torch.npu.synchronize()
        before={'allocated':torch.npu.memory_allocated(),'reserved':torch.npu.memory_reserved()}
        torch.npu.empty_cache()
        after={'allocated':torch.npu.memory_allocated(),'reserved':torch.npu.memory_reserved()}
        print(json.dumps({'generation_memory_handoff':True,'rank':rank,'pid':os.getpid(),
                         'session':session,'before':before,'after':after}),flush=True)
    reply.write(json.dumps(dict(value,sequence=sequence,session=session),allow_nan=False)+'\n');reply.flush()


def main():
    root=Path(os.environ['OPD_TASK_ROOT']);rank=int(os.environ['RANK'])
    session=os.environ['OPD_CHILD_SESSION'];reply=os.fdopen(int(os.environ['OPD_REPLY_FD']),'w',buffering=1)
    resident=os.environ.get('OPD_RESIDENT')=='1'
    sequence=0;operation='initialize'
    def send(value):
        respond(reply,value,sequence=sequence,session=session,rank=rank,operation=operation)
    try:
        from opd.config import load
        from opd.backends.mindspeed_mm.training import MMTrainingBackend
        from opd.backends.mindspeed_mm.checkpoint import save_full,load_full
        from opd.backends.mindspeed_mm.model_archive import save_model_archive
        from opd.training_data import select_update,sft_sample,opd_sample
        from opd.backends.mindspeed_mm.control import local_phase
        experiment=load('/workspace/resolved-config.json')
        backend=MMTrainingBackend(os.environ['OPD_MODEL_PATH'],experiment,int(os.environ['OPD_TP']))
        method=os.environ.get('OPD_METHOD','sft');teacher=None
        if method!='sft':
            from opd.backends.mindspeed_mm.teacher import FrozenTeacher
            teacher=local_phase(backend.control_group,'load_frozen_teacher',
                lambda:FrozenTeacher(json.loads(os.environ['OPD_TEACHER_IDENTITY']),mesh=backend.mesh,
                    future_cache_budget=experiment['method_configs']['dopd-top16']['future_cache_budget_bytes'],verified_source=resident))
            backend.model.teacher_scorer=teacher
        send({'ok':True,'result':{'rank':rank,'pid':os.getpid(),'mesh_coordinate':backend.mesh.get_coordinate(),
                 'load_seconds':backend.load_seconds,'precision':backend.precision(),
                 'teacher':teacher.attest() if teacher else None,
                 'local_parameter_sha256':None if resident else backend.local_parameter_sha256()}})
        for line in sys.stdin:
            request=json.loads(line);sequence=request['sequence']
            if request['session']!=session:raise ValueError('Training command belongs to another child process')
            operation=request['operation'];args=request['args']
            if operation=='update':
                def prepare():
                    own=select_update(args['records'],completed_updates=backend.scheduler.completed_updates,
                        effective_batch=experiment['training']['effective_batch'],data_rank=backend.mesh.get_coordinate()[0],
                        data_parallel=backend.args.data_parallel_size)
                    if method=='sft':return [sft_sample(r,experiment,args['teacher_version']) for r in own]
                    return [opd_sample(r,experiment,method=method,rollout_version=args['rollout_version'],
                        teacher_version=args['teacher_version'],verifier_identity=args.get('verifier_identity')) for r in own]
                samples=local_phase(backend.control_group,'prepare_real_supervision',prepare)
                before=teacher.counters() if teacher else None
                result=backend.step(samples)
                if teacher:
                    result['teacher_scoring']={k:v-before[k] for k,v in teacher.counters().items()}
                    result['teacher_attestation']=teacher.attest()
            elif operation=='save':
                checkpoint_root=args.pop('checkpoint_root',str(root/'checkpoints'))
                result=save_full(backend,checkpoint_root,tokenizer_path=os.environ['OPD_MODEL_PATH'],**args)
            elif operation=='restore':
                checkpoint_root=args.pop('checkpoint_root',str(root/'checkpoints'))
                result=load_full(backend,checkpoint_root,**args)
                if not resident:result['local_parameter_sha256']=backend.local_parameter_sha256()
            elif operation=='export':
                checkpoint_root=args.pop('checkpoint_root',str(root/'checkpoints'))
                result=save_model_archive(backend,checkpoint_root,tokenizer_path=os.environ['OPD_MODEL_PATH'],**args)
                if not resident:result['local_parameter_sha256']=backend.local_parameter_sha256()
            elif operation=='share_weights':
                from opd.backends.mindspeed_mm.model_archive import share_inference_weights
                result=share_inference_weights(backend,**args)
            elif operation=='close':
                import torch.distributed as dist
                dist.destroy_process_group();send({'ok':True,'result':{'closed':True}});return
            else:raise ValueError('Unknown MM operation: '+operation)
            send({'ok':True,'result':result})
    except BaseException as exc:
        traceback.print_exc();send({'ok':False,'error':repr(exc)});raise


if __name__=='__main__':main()
