"""MindSpeed-MM's native train_step with OPD-specific model/loss interfaces."""
from collections import Counter
from datetime import timedelta
import hashlib
import inspect
import json
import os
import sys
import time

import torch
import torch.distributed as dist
import torch_npu

from opd.config import fingerprint
from opd.training_metrics import aggregate_training_samples


def initialize_native(experiment, tensor_parallel):
    # MindSpeed registers its native NPU and FSDP adapters from these arguments.
    sys.argv=[sys.argv[0],'--use-torch-fsdp2','--tensor-model-parallel-size',str(tensor_parallel),
        '--num-layers','28','--hidden-size','2048','--num-attention-heads','16',
        '--micro-batch-size','1','--global-batch-size',str(experiment['training']['effective_batch']),
        '--seq-length','128','--max-position-embeddings','8192','--train-iters','7728',
        '--lr','1e-5','--min-lr','1e-6','--log-interval','1','--timing-log-level','2',
        '--seed',str(experiment['training']['seed'])]
    import mindspeed.megatron_adaptor
    from megatron.training.arguments import parse_args
    from megatron.training.global_vars import set_global_variables
    from megatron.core import parallel_state
    args = parse_args(ignore_unknown_args=False)
    torch.npu.set_device(int(os.environ.get('LOCAL_RANK','0')))
    from mindspeed_mm.utils.random import seed_all
    seed_all(args.seed)
    timeout=experiment['resources']['distributed_timeout_seconds']
    dist.init_process_group('hccl',timeout=timedelta(seconds=timeout))
    args.rank,args.world_size = dist.get_rank(),dist.get_world_size()
    if args.world_size % tensor_parallel:raise ValueError('Invalid TP layout')
    args.data_parallel_size = args.world_size//tensor_parallel
    args.params_dtype = torch.float32
    args.hetero_parallel = False
    args.op_cal_tflops = False
    args.profile_npu = False
    args.decoder_seq_length = None
    args.barrier_with_L1_time = False
    set_global_variables(args,build_tokenizer=False)
    parallel_state.initialize_model_parallel(tensor_model_parallel_size=tensor_parallel,
        pipeline_model_parallel_size=1,distributed_timeout_minutes=max(1,timeout//60))
    from mindspeed_mm.training import train_step
    return args


class MMTrainingBackend:
    def __init__(self, model_path, experiment, tensor_parallel):
        began=time.monotonic()
        self.args = initialize_native(experiment,tensor_parallel)
        self.control_group=dist.new_group(backend='gloo',
            timeout=timedelta(seconds=experiment['resources']['distributed_timeout_seconds']))
        from torch.distributed.device_mesh import init_device_mesh
        from transformers import AutoConfig
        from megatron.core.distributed import TorchFullyShardedDataParallel,DistributedDataParallelConfig
        from megatron.core.transformer.transformer_config import TransformerConfig
        from megatron.core.optimizer.optimizer_config import OptimizerConfig
        from megatron.training import get_timers
        from .model import OPDModel
        from .optimizer import OPDOptimizer,UpdateScheduler
        hf=AutoConfig.from_pretrained(model_path,local_files_only=True)
        self.config=TransformerConfig(num_layers=hf.num_hidden_layers,hidden_size=hf.hidden_size,
            num_attention_heads=hf.num_attention_heads,num_query_groups=hf.num_key_value_heads,
            tensor_model_parallel_size=tensor_parallel,pipeline_model_parallel_size=1,
            params_dtype=torch.float32,calculate_per_token_loss=False,timers=get_timers())
        self.mesh=init_device_mesh('npu',(self.args.data_parallel_size,tensor_parallel),mesh_dim_names=('data','tensor'))
        self.model=OPDModel(model_path,self.config,experiment,self.mesh)
        ddp=DistributedDataParallelConfig(grad_reduce_in_fp32=False)
        ddp.fsdp2_config_path=None
        self.wrapped=TorchFullyShardedDataParallel(config=self.config,ddp_config=ddp,module=self.model)
        optim=experiment['training']['optimizer']
        self.adam=torch.optim.AdamW(self.model.parameters(),lr=optim['learning_rate'],betas=tuple(optim['betas']),
            eps=optim['epsilon'],weight_decay=optim['weight_decay'],foreach=False,fused=False)
        norm_parameters=[p for n,p in self.model.named_parameters() if n.endswith(('.self_attn.q_norm.weight','.self_attn.k_norm.weight'))]
        if len(norm_parameters)!=2*hf.num_hidden_layers:raise RuntimeError('Q/K normalization coverage mismatch')
        self.optimizer=OPDOptimizer(self.adam,OptimizerConfig(clip_grad=optim['gradient_clip_norm'],
            params_dtype=torch.float32,timers=get_timers()),self.mesh,norm_parameters)
        self.scheduler=UpdateScheduler(self.adam,experiment)
        self.model.train()
        self.config.no_sync_func=self.wrapped.no_sync
        self.experiment=experiment
        self.call_stack=[]
        self.collectives=Counter()
        self.load_seconds=time.monotonic()-began

    def precision(self, *, require_gradients=False):
        student=self.model.student
        parameters=Counter(str(p.dtype) for p in student.parameters())
        gradients=Counter(str(p.grad.dtype) for p in student.parameters() if p.grad is not None)
        moments=Counter(str(v.dtype) for s in self.adam.state.values() for k,v in s.items() if k in ['exp_avg','exp_avg_sq'])
        if set(parameters)!={'torch.float32'}:raise RuntimeError('Original/master parameters must remain FP32')
        if require_gradients and (set(gradients)!={'torch.float32'} or set(moments)!={'torch.float32'}):
            raise RuntimeError('Gradient or Adam moment storage differs from FP32')
        policies=[]
        for module in [student,*student.model.layers]:
            state=module._get_fsdp_state();policy=state._mp_policy
            if policy.param_dtype!=torch.bfloat16 or policy.reduce_dtype!=torch.bfloat16:
                raise RuntimeError('Live MM/FSDP mixed precision differs from the contract')
            policies.append({'compute':str(policy.param_dtype),'reduce':str(policy.reduce_dtype)})
        recomputed=sum(hasattr(layer,'_checkpoint_wrapped_module') for layer in student.model.layers)
        if recomputed!=len(student.model.layers) or student.is_gradient_checkpointing:
            raise RuntimeError('Expected one native MM checkpoint wrapper per decoder layer')
        if require_gradients and (self.model.compute_dtypes!={'torch.bfloat16'} or self.model.backward_dtypes!={'torch.bfloat16'}):
            raise RuntimeError('Observed forward/backward tensors differ from BF16')
        return {'parameter_dtypes':dict(parameters),'gradient_dtypes':dict(gradients),'moment_dtypes':dict(moments),
            'seed':self.args.seed,'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
            'fsdp_policies':policies,'recomputed_layers':recomputed,'forward_dtypes':sorted(self.model.compute_dtypes),
            'backward_dtypes':sorted(self.model.backward_dtypes),'qk_norm_tp_reductions':self.optimizer.qk_norm_reductions,
            'collectives':dict(self.collectives)}

    def step(self, samples):
        from megatron.core.num_microbatches_calculator import get_num_microbatches
        from megatron.core import parallel_state
        from mindspeed_mm.training import train_step
        if len(samples)!=get_num_microbatches():raise ValueError('Microbatch count changed effective batch')
        sample_metrics=[]
        def forward_step(iterator,model):
            if not self.call_stack:
                self.call_stack=[{'function':f.function,'file':f.filename} for f in inspect.stack()]
            sample=next(iterator)
            output=model(sample)
            sample_metrics.append(dict(self.model.last_metrics,sample_loss=float(output.detach()),
                                       sample_index=sample['sample_index']))
            def loss_func(loss):
                reported=loss.detach().clone()
                dist.all_reduce(reported,group=parallel_state.get_data_parallel_group())
                reported /= self.args.data_parallel_size
                return loss,{'loss':reported}
            return output,loss_func
        originals={}
        for name in ['reduce_scatter_tensor','all_reduce']:
            originals[name]=getattr(dist,name)
            def observe(*args,_name=name,**kwargs):
                position=1 if _name=='reduce_scatter_tensor' else 0
                keyword='input' if _name=='reduce_scatter_tensor' else 'tensor'
                value=args[position] if len(args)>position else kwargs[keyword]
                self.collectives[_name+'/'+str(value.dtype)] += 1
                return originals[_name](*args,**kwargs)
            setattr(dist,name,observe)
        before_forward=(self.model.model_forward_calls,self.model.input_token_positions,self.model.projection_forward_calls)
        started=time.monotonic();lr=self.adam.param_groups[0]['lr']
        try:
            loss,skipped,norm,zeros=train_step(forward_step,iter(samples),[self.wrapped],self.optimizer,
                self.scheduler,self.config,call_backs=None)
            torch.npu.synchronize()
        finally:
            for name,value in originals.items():setattr(dist,name,value)
        if skipped:raise RuntimeError('Training update was skipped')
        from megatron.training import get_timers
        timers=get_timers()
        phase_seconds={name:timers._timers[name].elapsed(reset=True) for name in
            ['forward-compute','backward-compute','forward-backward','optimizer','optimizer-inner-step','optimizer-clip-main-grad']
            if name in timers._timers}
        groups=[None]*self.args.data_parallel_size
        dist.all_gather_object(groups,sample_metrics,group=parallel_state.get_data_parallel_group_gloo())
        aggregate,all_samples=aggregate_training_samples([row for rows in groups for row in rows],
            self.experiment['training']['effective_batch'])
        return {'optimizer_step':self.scheduler.completed_updates,'loss':float(loss['loss']),
            'gradient_norm':float(norm),'learning_rate_used':lr,'next_learning_rate':self.adam.param_groups[0]['lr'],
            'seconds':time.monotonic()-started,'precision':self.precision(require_gradients=True),
            'phase_seconds':phase_seconds,
            'model_forward_calls':self.model.model_forward_calls-before_forward[0],
            'input_token_positions':self.model.input_token_positions-before_forward[1],
            'q_projection_calls_including_recompute':self.model.projection_forward_calls-before_forward[2],
            'call_stack':self.call_stack,'model_metrics':aggregate,'sample_metrics':all_samples,
            'mm_train_step_source':inspect.getsourcefile(inspect.unwrap(train_step)),'configuration_sha256':fingerprint(self.experiment)}

    def local_parameter_sha256(self):
        digest=hashlib.sha256()
        for name,param in sorted(self.model.named_parameters()):
            local=param.to_local() if hasattr(param,'to_local') else param
            digest.update(name.encode());digest.update(local.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
        return digest.hexdigest()
