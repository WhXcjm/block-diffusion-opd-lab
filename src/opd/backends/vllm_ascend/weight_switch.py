"""Drained, synchronous weight replacement using the pinned native loader."""
import copy
import json
from pathlib import Path
import time


def compatible_configs(current, target):
    def canonical(config):
        value = copy.deepcopy(config)
        if value.get('model_type') != 'qwen3':
            raise ValueError('Weight replacement is restricted to the frozen text Qwen3 model')
        if value.get('quantization_config') is not None or value.get('compression_config') is not None:
            raise ValueError('Quantized replacement metadata is forbidden')
        for key in ['_name_or_path', 'transformers_version', 'torch_dtype', 'dtype']:
            value.pop(key, None)
        # Transformers 4.53 writes this equivalent explicit default; the
        # archived 4.51 checkpoint omitted it. No sliding layout is inferred.
        if not value.get('use_sliding_window') and value.get('layer_types') is None:
            value['layer_types'] = ['full_attention'] * value['num_hidden_layers']
        return value
    if canonical(current) != canonical(target):
        raise ValueError('Replacement changes the frozen model structure or token semantics')


def _configs(current_root, target_root):
    compatible_configs(json.loads((Path(current_root)/'config.json').read_text()),
                       json.loads((Path(target_root)/'config.json').read_text()))


def reload_engine(wrapper, model_path, identity):
    from .engine import weight_identity
    engine = wrapper.llm.llm_engine
    if wrapper.poisoned:
        raise RuntimeError('A poisoned engine cannot accept a new weight version')
    if engine.has_unfinished_requests():
        raise RuntimeError('Drain unfinished requests before replacing weights')
    if weight_identity(model_path) != identity:
        raise ValueError('Replacement files differ from the declared immutable weights')
    _configs(wrapper.identity['root'], identity['root'])
    scheduler = engine.engine_core.engine_core.scheduler
    if scheduler.cache_config.enable_prefix_caching:
        raise RuntimeError('The frozen diffusion engine requires prefix caching disabled')
    started = time.monotonic(); previous = wrapper.identity
    wrapper.poisoned = True  # Every failure after lifecycle cleanup requires a new engine.
    # Native vLLM keeps finished IDs until a final empty execution removes
    # their runner state. Let its scheduler/executor perform that cleanup.
    for _ in range(2):
        if not scheduler.has_requests(): break
        if engine.has_unfinished_requests():
            raise RuntimeError('New work appeared during synchronous weight replacement')
        engine.step()
    if scheduler.has_requests() or engine.has_unfinished_requests():
        raise RuntimeError('Native scheduler did not drain its completed request state')
    free_before = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    if engine.reset_prefix_cache() is not True:
        raise RuntimeError('Native prefix-cache reset rejected weight replacement')
    result = wrapper.llm.collective_rpc('opd_reload_weights', args=(str(model_path), identity, previous['sha256']))
    if len(result) != 1 or result[0]['attestation']['weight_version'] != identity['sha256']:
        raise RuntimeError('Worker did not acknowledge the replacement weight version')
    if weight_identity(model_path) != identity:
        raise RuntimeError('Replacement files changed while the native loader was executing')
    if engine.reset_prefix_cache() is not True or scheduler.kv_cache_manager.block_pool.get_num_free_blocks() != free_before:
        raise RuntimeError('Weight replacement leaked native KV pages')
    wrapper.identity = identity
    wrapper.attestation = [result[0]['attestation']]
    wrapper.poisoned = False
    return dict(result[0], previous_weight_version=previous['sha256'], weight_version=identity['sha256'],
                wall_seconds=time.monotonic()-started, free_kv_blocks_before=free_before,
                free_kv_blocks_after=free_before, prefix_cache_enabled=False, prefix_cache_reset=True,
                unfinished_requests=0)


def reload_worker(worker, model_path, identity, previous_version):
    import torch
    from .engine import weight_identity
    from .worker import _tensors
    runner = worker.model_runner
    if (getattr(worker, '_opd_weight_version', None) != previous_version or
            getattr(runner, '_opd_weight_version', None) != previous_version):
        raise RuntimeError('Stale previous weight version in the replacement request')
    if (getattr(runner, 'opd_states', None) or getattr(runner, 'opd_audits', None) or
            runner.execute_model_state is not None):
        raise RuntimeError('Consume diffusion audits and drain execution before replacing weights')
    if weight_identity(model_path) != identity:
        raise ValueError('Worker sees different replacement files')
    _configs(runner.model_config.model, identity['root'])
    worker._opd_weight_version = runner._opd_weight_version = None
    started = time.monotonic()
    torch.npu.synchronize()
    caches = list(_tensors(runner.kv_caches))
    if not caches or any(t.dtype != torch.bfloat16 for t in caches):
        raise RuntimeError('Replacement requires observed BF16 KV tensors')
    with torch.no_grad():
        for tensor in caches: tensor.zero_()
        replacement = copy.copy(runner.model_config); replacement.model = identity['root']
        runner.model_config = replacement
        runner.reload_weights()  # Native NPUModelRunner inherits the pinned vLLM loader.
    torch.npu.synchronize()
    if weight_identity(model_path) != identity:
        raise RuntimeError('Worker weight files changed during loading')
    worker.model_config = replacement
    worker.vllm_config.model_config = replacement
    observation = worker.opd_attest_precision('weight_sync', identity['sha256'])
    return {'attestation':observation, 'worker_seconds':time.monotonic()-started,
            'cleared_kv_tensors':len(caches), 'cleared_kv_bytes':sum(t.numel()*t.element_size() for t in caches),
            'loader':'NPUModelRunner.reload_weights', 'inplace_model_object_id':id(runner.model)}


def sync_shared_engine(wrapper,descriptor,*,verify=False):
    engine=wrapper.llm.llm_engine
    if wrapper.poisoned or engine.has_unfinished_requests():raise RuntimeError('Weight sync needs a drained healthy engine')
    scheduler=engine.engine_core.engine_core.scheduler
    if scheduler.cache_config.enable_prefix_caching:raise RuntimeError('Resident OPD requires prefix caching disabled')
    previous=wrapper.identity['sha256'];started=time.monotonic();wrapper.poisoned=True
    for _ in range(2):
        if not scheduler.has_requests():break
        engine.step()
    if scheduler.has_requests() or engine.has_unfinished_requests():raise RuntimeError('Pending native execution during weight sync')
    before=scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    if engine.reset_prefix_cache() is not True:raise RuntimeError('KV reset rejected weight sync')
    result=wrapper.llm.collective_rpc('opd_sync_shared_weights',args=(descriptor,previous,verify))
    if (len(result)!=1 or result[0]['weight_version']!=descriptor['identity']['sha256']
            or scheduler.kv_cache_manager.block_pool.get_num_free_blocks()!=before):
        raise RuntimeError('Native memory weight sync did not acknowledge the version or leaked pages')
    wrapper.identity=descriptor['identity'];wrapper.poisoned=False
    return dict(result[0],previous_weight_version=previous,seconds=time.monotonic()-started)


def sync_shared_worker(worker,descriptor,previous_version,*,verify):
    import fcntl
    import mmap
    import os
    import torch
    from opd.weights import validate_shared_layout
    from .worker import _tensors
    runner=worker.model_runner
    if (getattr(worker,'_opd_weight_version',None)!=previous_version
            or getattr(runner,'_opd_weight_version',None)!=previous_version
            or getattr(runner,'opd_states',None) or getattr(runner,'opd_audits',None)
            or runner.execute_model_state is not None):raise RuntimeError('Stale weights or unfinished requests during memory sync')
    validate_shared_layout(descriptor,runner.model_config.hf_config.to_dict())
    caches=list(_tensors(runner.kv_caches))
    if not caches or any(t.dtype!=torch.bfloat16 for t in caches):raise RuntimeError('Expected BF16 KV cache')
    worker._opd_weight_version=runner._opd_weight_version=None
    torch.npu.synchronize();started=time.monotonic();probes=[];expected=[]
    fd=os.open(descriptor['path'],os.O_RDONLY)
    try:
        stat=os.fstat(fd);seals=fcntl.fcntl(fd,getattr(fcntl,'F_GET_SEALS',1034))
        required=14  # Linux F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK.
        if stat.st_ino!=descriptor['inode'] or stat.st_size!=descriptor['bytes'] or seals&required!=required:
            raise ValueError('Memory weight allocation was replaced or is mutable')
        with mmap.mmap(fd,descriptor['bytes'],access=mmap.ACCESS_COPY) as memory:
            def tensors():
                for row in descriptor['tensors']:
                    tensor=torch.frombuffer(memory,dtype=torch.bfloat16,count=row['bytes']//2,
                                            offset=row['offset']).view(row['shape'])
                    if verify:expected.extend([float(tensor.reshape(-1)[0]),float(tensor.reshape(-1)[-1])])
                    yield row['name'],tensor
            with torch.no_grad():
                for tensor in caches:tensor.zero_()
                loaded=runner.model.load_weights(tensors())
            if set(dict(runner.model.named_parameters()))-set(loaded):raise RuntimeError('Native fused model has unloaded parameters')
        if verify:
            parameters=dict(runner.model.named_parameters());cfg=runner.model_config.hf_config
            for row in descriptor['tensors']:
                name=row['name'];value=parameters.get(name)
                if value is None:
                    for part,start,size,target in [
                        ('q_proj',0,cfg.num_attention_heads*cfg.head_dim,'qkv_proj'),
                        ('k_proj',cfg.num_attention_heads*cfg.head_dim,cfg.num_key_value_heads*cfg.head_dim,'qkv_proj'),
                        ('v_proj',(cfg.num_attention_heads+cfg.num_key_value_heads)*cfg.head_dim,cfg.num_key_value_heads*cfg.head_dim,'qkv_proj'),
                        ('gate_proj',0,cfg.intermediate_size,'gate_up_proj'),
                        ('up_proj',cfg.intermediate_size,cfg.intermediate_size,'gate_up_proj')]:
                        if '.'+part+'.' in name:
                            value=parameters[name.replace('.'+part+'.','.'+target+'.')][start:start+size];break
                if value is None or list(value.shape)!=row['shape']:raise RuntimeError('Unexpected fused tensor mapping: '+name)
                probes.extend([value.reshape(-1)[0],value.reshape(-1)[-1]])
            actual=torch.stack(probes).float().cpu()
            if not torch.equal(actual,torch.tensor(expected,dtype=torch.float32)):raise RuntimeError('Actual inference weights differ from MM memory')
        torch.npu.synchronize()
        observation=worker.opd_attest_precision('weight_sync',descriptor['identity']['sha256'],False)
        return {'weight_version':observation['weight_version'],'optimizer_step':descriptor['optimizer_step'],
                'tensor_count':len(descriptor['tensors']),'bytes':descriptor['bytes'],
                'memory_probe_verified':verify,'worker_seconds':time.monotonic()-started,
                'model_object_id':id(runner.model),'pid':os.getpid(),'kv_dtype':'bfloat16','quantization':None}
    finally:os.close(fd)
