"""MM backend state IO using PyTorch's native FSDP/DTensor checkpoint APIs."""
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict,set_state_dict,StateDictOptions

from opd.checkpoint import CheckpointStore,atomic_text
from opd.config import fingerprint
from .control import local_phase


def rng_state():
    numpy=np.random.get_state()
    return {'python':random.getstate(),'numpy':[numpy[0],numpy[1].tolist(),*numpy[2:]],
            'torch_cpu':torch.get_rng_state().tolist(),'torch_npu':torch.npu.get_rng_state().cpu().tolist()}


def restore_rng(state):
    def tuples(value):return tuple(map(tuples,value)) if isinstance(value,list) else value
    random.setstate(tuples(state['python']))
    numpy=state['numpy'];np.random.set_state((numpy[0],np.array(numpy[1],dtype=np.uint32),*numpy[2:]))
    torch.set_rng_state(torch.tensor(state['torch_cpu'],dtype=torch.uint8,device='cpu'))
    torch.npu.set_rng_state(torch.tensor(state['torch_npu'],dtype=torch.uint8,device='cpu'))


def broadcast(value):
    objects=[value];dist.broadcast_object_list(objects,src=0,device=torch.device('npu'))
    return objects[0]


def controller_call(function):
    result=None
    if dist.get_rank()==0:
        try:result={'ok':True,'value':function()}
        except Exception as exc:result={'ok':False,'error':repr(exc)}
    result=broadcast(result)
    if not result['ok']:raise RuntimeError('Checkpoint controller operation failed: '+result['error'])
    return result['value']


def backend_identity(backend, run_identity):
    return dict(run_identity,configuration_sha256=fingerprint(backend.experiment),
                tensor_parallel=backend.mesh['tensor'].size(),data_parallel=backend.mesh['data'].size(),
                backend='mindspeed_mm',state_format='torch_distributed_checkpoint')


def save_full(backend, root, *, round_number, controller_state, run_identity, permanent=False,
              include_inference_model=False,tokenizer_path=None):
    started=time.monotonic();rank=dist.get_rank()
    identity=backend_identity(backend,run_identity);store=CheckpointStore(root,identity)
    step=backend.scheduler.completed_updates
    def validate_progress():
        if controller_state['optimizer_step']!=step or controller_state['sample_position']!=step*backend.scheduler.effective_batch:
            raise ValueError('Controller sample/optimizer progress disagrees with the MM backend')
    local_phase(backend.control_group,'validate_save_progress',validate_progress)
    def receipt(path,manifest):
        return {'path':str(path),'checkpoint_id':manifest['checkpoint_id'],'progress':manifest['progress'],
                 'files':len(manifest['files']),'bytes':sum(x['bytes'] for x in manifest['files'])}
    def existing():
        path=store.root/f'global_step_{round_number}'
        if not path.exists():return None
        path,manifest=store.recover_published(round_number,expected_progress=controller_state)
        if bool(manifest['permanent'])!=bool(permanent):raise ValueError('Checkpoint permanence changed during recovery')
        if include_inference_model and not (path/'model/config.json').is_file():raise ValueError('Final model payload missing')
        return receipt(path,manifest)
    recovered=controller_call(existing)
    if recovered is not None:return dict(recovered,save_seconds=time.monotonic()-started,recovered_publication=True)
    staging=Path(controller_call(lambda:str(store.begin(round_number))))
    saved_rng=local_phase(backend.control_group,'capture_rng',rng_state)
    options=StateDictOptions(cpu_offload=True)
    model_state,optimizer_state=get_state_dict(backend.model,backend.adam,options=options)
    dcp.save({'model':model_state,'optimizer':optimizer_state},checkpoint_id=staging/'actor')
    def write_local_state():
        atomic_text(staging/'actor'/f'rng-rank-{rank:02d}.json',json.dumps(saved_rng)+'\n')
        if rank==0:torch.save({'controller':controller_state,'scheduler':backend.scheduler.state_dict()},staging/'data.pt')
    local_phase(backend.control_group,'write_checkpoint_auxiliary_state',write_local_state)
    if include_inference_model:
        from .model_archive import write_model_payload
        if not permanent or tokenizer_path is None:raise ValueError('Final inference weights require a permanent complete checkpoint')
        write_model_payload(backend,staging/'model',tokenizer_path)
    def publish():
        path,manifest=store.publish(staging,round_number=round_number,progress=controller_state,
                                    permanent=permanent)
        return receipt(path,manifest)
    result=controller_call(publish);result['save_seconds']=time.monotonic()-started
    return result


def load_full(backend, root, path, *, run_identity, expected_id):
    started=time.monotonic();rank=dist.get_rank()
    store=CheckpointStore(root,backend_identity(backend,run_identity))
    manifest=controller_call(lambda:store.verify(path,expected_id=expected_id));path=Path(path)
    if manifest['kind']!='full':raise ValueError('Model-only archive cannot resume optimizer/data state')
    options=StateDictOptions(cpu_offload=True)
    model_state,optimizer_state=get_state_dict(backend.model,backend.adam,options=options)
    state={'model':model_state,'optimizer':optimizer_state}
    dcp.load(state,checkpoint_id=path/'actor')
    set_state_dict(backend.model,backend.adam,model_state_dict=state['model'],optim_state_dict=state['optimizer'],options=options)
    def restore_local_state():
        data=torch.load(path/'data.pt',map_location='cpu',weights_only=True)
        if data['controller']!=manifest['progress']:raise ValueError('Controller state and published progress differ')
        backend.scheduler.load_state_dict(data['scheduler'])
        for group,learning_rate in zip(backend.adam.param_groups,backend.scheduler.scheduler.get_last_lr(),strict=True):group['lr']=learning_rate
        expected_step=backend.scheduler.completed_updates
        if (data['controller']['optimizer_step']!=expected_step
                or any(float(s['step'])!=expected_step for s in backend.adam.state.values())):
            raise ValueError('Adam step, scheduler and data progress disagree after recovery')
        restore_rng(json.loads((path/'actor'/f'rng-rank-{rank:02d}.json').read_text()))
        return data
    data=local_phase(backend.control_group,'restore_checkpoint_auxiliary_state',restore_local_state)
    return {'controller':data['controller'],'load_seconds':time.monotonic()-started,
            'checkpoint_id':manifest['checkpoint_id'],'learning_rate':backend.adam.param_groups[0]['lr']}
