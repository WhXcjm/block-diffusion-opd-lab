"""Publish independently loadable HF weights from the actual MM DTensor model."""
from pathlib import Path
import copy
import time

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import get_model_state_dict,StateDictOptions
from transformers import AutoTokenizer

from opd.checkpoint import CheckpointStore,atomic_text
from opd.config import fingerprint
from .checkpoint import controller_call


def share_inference_weights(backend, *, identity):
    """One sealed RAM allocation, shared by all local TP=1 inference workers.

    The existing DCP gather reconstructs the FP32 TP/FSDP parameters. Only rank
    zero casts to BF16. No checkpoint or safetensors file is written.
    """
    import fcntl
    import mmap
    import os
    from opd.weights import qwen3_shapes
    started=time.monotonic()
    state=get_model_state_dict(backend.model.student,options=StateDictOptions(full_state_dict=True,cpu_offload=True))
    def publish():
        expected=qwen3_shapes(backend.model.student.config.to_dict())
        if backend.model.student.config.tie_word_embeddings:state.pop('lm_head.weight',None)
        if set(state)!=set(expected):raise ValueError('Shared inference tensor coverage changed')
        layout=[];offset=0
        for name in sorted(state):
            value=state[name]
            if list(value.shape)!=expected[name] or value.dtype!=torch.float32 or value.device.type!='cpu':
                raise ValueError('Shared inference tensor geometry or master precision changed: '+name)
            size=value.numel()*2
            layout.append({'name':name,'shape':list(value.shape),'offset':offset,'bytes':size})
            offset+=size
        # The pinned Conda Python 3.10 was built with older Linux headers and
        # omits memfd/seal names, although the running libc/kernel supports them.
        if hasattr(os,'memfd_create'):fd=os.memfd_create('opd-student',3)
        else:
            import ctypes
            libc=ctypes.CDLL(None,use_errno=True)
            libc.memfd_create.argtypes=[ctypes.c_char_p,ctypes.c_uint]
            libc.memfd_create.restype=ctypes.c_int
            fd=libc.memfd_create(b'opd-student',3)  # CLOEXEC | ALLOW_SEALING
            if fd<0:raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
        try:
            os.ftruncate(fd,offset)
            with mmap.mmap(fd,offset,access=mmap.ACCESS_WRITE) as memory:
                for row in layout:
                    raw=state[row['name']].to(torch.bfloat16).contiguous().view(torch.uint8).numpy()
                    memory[row['offset']:row['offset']+row['bytes']]=memoryview(raw).cast('B')
            fcntl.fcntl(fd,getattr(fcntl,'F_ADD_SEALS',1033),15)  # WRITE | SHRINK | GROW | SEAL
        except BaseException:
            os.close(fd);raise
        old=getattr(backend,'inference_shared_fd',None)
        backend.inference_shared_fd=fd
        if old is not None:os.close(old)
        return {'path':f'/proc/{os.getpid()}/fd/{fd}','inode':os.fstat(fd).st_ino,'bytes':offset,
                'dtype':'bfloat16','tensors':layout,'identity':identity,
                'optimizer_step':backend.scheduler.completed_updates,'sealed':True}
    result=controller_call(publish)
    return dict(result,seconds=time.monotonic()-started)


def write_model_payload(backend,staging,tokenizer_path):
    """All ranks gather; rank zero writes self-contained HF master weights."""
    staging=Path(staging)
    state=get_model_state_dict(backend.model.student,options=StateDictOptions(full_state_dict=True,cpu_offload=True))
    def write():
        staging.mkdir(parents=True,exist_ok=True)
        if not state or any(value.device.type!='cpu' or value.dtype!=torch.float32 for value in state.values()):
            raise RuntimeError('Model archive must contain full CPU FP32 master weights')
        if any('_checkpoint_wrapped_module' in name for name in state):
            raise RuntimeError('Checkpoint wrapper names leaked into HF model keys')
        model=backend.model.student
        if model.config.tie_word_embeddings:
            if not torch.equal(state['model.embed_tokens.weight'],state['lm_head.weight']):
                raise RuntimeError('Tied embedding and output head disagree')
            state['lm_head.weight']=state['model.embed_tokens.weight']
        if getattr(model.config,'quantization_config',None) is not None or getattr(model.config,'compression_config',None) is not None:
            raise RuntimeError('Quantized model metadata is forbidden')
        export_config=copy.deepcopy(model.config)
        if export_config.model_type!='qwen3':raise RuntimeError('Only the frozen Qwen3 model is supported')
        export_config.architectures=['Qwen3ForCausalLM'];export_config.torch_dtype=torch.float32
        model.save_pretrained(staging,state_dict=state,safe_serialization=True,max_shard_size='4GB')
        # FSDP2 composes a dynamic FSDPQwen3ForCausalLM class. Persist the actual
        # HF architecture rather than that process-local wrapper class name.
        export_config.save_pretrained(staging)
        AutoTokenizer.from_pretrained(tokenizer_path,local_files_only=True).save_pretrained(staging)
        import yaml
        atomic_text(staging/'experiment.yaml',yaml.safe_dump(backend.experiment,sort_keys=False))
        return {'model_payload_written':True}
    return controller_call(write)


def save_model_archive(backend, root, *, round_number, run_identity, source_checkpoint_id, tokenizer_path):
    started=time.monotonic()
    identity=dict(run_identity,configuration_sha256=fingerprint(backend.experiment),
                  backend='mindspeed_mm',state_format='hf_safetensors_fp32',source_checkpoint_id=source_checkpoint_id)
    store=CheckpointStore(root,identity)
    def receipt(path,manifest):
        return {'path':str(path),'checkpoint_id':manifest['checkpoint_id'],'identity':identity,
                'progress':manifest['progress'],'weight_files':[r for r in manifest['files'] if r['path'].endswith('.safetensors')],
                'bytes':sum(r['bytes'] for r in manifest['files'])}
    def existing():
        path=store.root/f'model_round_{round_number:04d}'
        if not path.exists():return None
        manifest=store.verify(path)
        if manifest['progress']!={'round':round_number,'optimizer_step':backend.scheduler.completed_updates,
                                  'source_checkpoint_id':source_checkpoint_id}:raise ValueError('Model publication progress changed')
        return receipt(path,manifest)
    recovered=controller_call(existing)
    if recovered is not None:return dict(recovered,export_seconds=time.monotonic()-started,recovered_publication=True)
    staging=Path(controller_call(lambda:str(store.begin(round_number,kind='model'))))
    write_model_payload(backend,staging,tokenizer_path)
    def publish():
        progress={'round':round_number,'optimizer_step':backend.scheduler.completed_updates,
                  'source_checkpoint_id':source_checkpoint_id}
        path,manifest=store.publish(staging,round_number=round_number,progress=progress,kind='model',
                                    permanent=True,update_latest=False)
        return receipt(path,manifest)
    result=controller_call(publish);result['export_seconds']=time.monotonic()-started
    return result
