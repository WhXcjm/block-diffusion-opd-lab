"""Qwen3 OPD model provider using MindSpeed-MM attention and FSDP2 setup."""
import torch
from torch.distributed.tensor import Replicate
from torch.distributed.tensor.parallel import ColwiseParallel,RowwiseParallel,parallelize_module
from transformers import AutoModelForCausalLM, AttentionInterface
from megatron.core.enums import ModelType
from megatron.core.transformer.module import MegatronModule
from mindspeed_mm.models.common.attention import do_npu_fusion_attention
from mindspeed_mm.models.transformers.base_model import (Fsdp2Config,
    set_recompute_modules_to_wrap,set_fullyshard_modules_to_wrap,set_modules_to_prefetch)
from opd.methods.common import training_layout
from opd.methods import sft,opdlm_top16,eopdlm


def register_attention():
    def attend(module,query,key,value,attention_mask,*,dropout,scaling,**kwargs):
        if attention_mask is None or attention_mask.ndim != 4:
            raise ValueError('OPD training requires its explicit block visibility mask')
        if query.dtype != torch.bfloat16 or key.dtype != torch.bfloat16 or value.dtype != torch.bfloat16:
            raise RuntimeError('OPD forward attention must compute in BF16')
        blocked = attention_mask[...,:key.shape[-2]].lt(0).contiguous()
        output = do_npu_fusion_attention(query.contiguous(),key.contiguous(),value.contiguous(),
            query.shape[1],scaling,layout='BNSD',attn_mask=blocked,dropout_p=dropout,sparse_mode=0)
        return output.transpose(1,2).contiguous(),None
    AttentionInterface.register('opd_mindspeed_mm',attend)
    return 'opd_mindspeed_mm'


class OPDModel(MegatronModule):
    model_type = ModelType.encoder_or_decoder

    def __init__(self, model_path, config, experiment, mesh):
        super().__init__(config=config)
        self.experiment,self.mesh = experiment,mesh
        self.student = AutoModelForCausalLM.from_pretrained(model_path,torch_dtype=torch.float32,
            local_files_only=True,attn_implementation=register_attention()).to('npu')
        self.student.gradient_checkpointing_disable()
        self.compute_dtypes = set()
        self.backward_dtypes = set()
        self.model_forward_calls = 0
        self.input_token_positions = 0
        self.projection_forward_calls = 0
        def model_done(module,args,kwargs,output):
            self.model_forward_calls += 1
            self.input_token_positions += kwargs['input_ids'].numel()
        self.student.register_forward_hook(model_done,with_kwargs=True)
        def observe(module,inputs,output):
            if torch.is_tensor(output) and output.is_floating_point():
                self.projection_forward_calls += 1
                self.compute_dtypes.add(str(output.dtype))
                if output.requires_grad:
                    output.register_hook(lambda grad:self.backward_dtypes.add(str(grad.dtype)))
        for layer in self.student.model.layers:
            layer.self_attn.q_proj.register_forward_hook(observe)
        self.last_metrics = {}

    def set_input_tensor(self, input_tensor):
        if input_tensor is not None and not (isinstance(input_tensor,list) and len(input_tensor)==1 and input_tensor[0] is None):
            raise ValueError('The OPD adapter currently requires PP=1')

    def fully_shard(self, process_group, fsdp2_config_path=None, **kwargs):
        if self.mesh['data'].size() != torch.distributed.get_world_size(process_group):
            raise RuntimeError('MindSpeed data group and OPD mesh disagree')
        if self.mesh['tensor'].size()>1:
            tensor_mesh = self.mesh['tensor']
            tied = self.student.lm_head.weight is self.student.model.embed_tokens.weight
            parallelize_module(self.student.model.embed_tokens,tensor_mesh,
                RowwiseParallel(input_layouts=Replicate(),output_layouts=Replicate()))
            for layer in self.student.model.layers:
                parallelize_module(layer,tensor_mesh,{
                    'self_attn.q_proj':ColwiseParallel(),'self_attn.k_proj':ColwiseParallel(),
                    'self_attn.v_proj':ColwiseParallel(),'self_attn.o_proj':RowwiseParallel(),
                    'mlp.gate_proj':ColwiseParallel(),'mlp.up_proj':ColwiseParallel(),'mlp.down_proj':RowwiseParallel()})
            parallelize_module(self.student.lm_head,tensor_mesh,ColwiseParallel(output_layouts=Replicate()))
            if tied:self.student.lm_head.weight=self.student.model.embed_tokens.weight
        policy = Fsdp2Config(param_dtype='bf16',reduce_dtype='bf16',reshard_after_forward=True,
            sub_modules_to_wrap=['model.layers.{*}'],recompute_modules=['model.layers.{*}'],use_reentrant=False)
        shard_kwargs = dict(policy.to_dict(),mesh=self.mesh['data'])
        set_recompute_modules_to_wrap(self.student,policy.recompute_modules,policy.use_reentrant)
        set_fullyshard_modules_to_wrap(self.student,policy.sub_modules_to_wrap,**shard_kwargs)
        set_modules_to_prefetch(self.student,policy.sub_modules_to_wrap,0,0)
        self.fsdp_policy = policy
        return True

    def forward(self, sample):
        reconstruction = sample['reconstruction']
        prompt = torch.as_tensor(sample['prompt_ids'],dtype=torch.long,device='npu')
        response = torch.as_tensor(reconstruction.response,dtype=torch.long,device='npu')
        noisy = torch.as_tensor(reconstruction.noisy,dtype=torch.long,device='npu')
        positions = torch.as_tensor(reconstruction.supervised,dtype=torch.long,device='npu')
        inputs = torch.cat((prompt,response,noisy))
        mask,rope = training_layout(prompt.numel(),response.numel(),dtype=torch.bfloat16,device=prompt.device)
        keep = prompt.numel()+response.numel()+positions
        if not keep.numel():keep=torch.tensor([inputs.numel()-1],device=prompt.device)
        student = self.student(input_ids=inputs[None],attention_mask=mask,position_ids=rope,
            use_cache=False,logits_to_keep=keep).logits[0]
        count = positions.numel()
        metrics = {'supervised_tokens':count}
        if not count:loss=student.float().sum()*0
        elif sample['method']=='sft':loss=sft.loss(student,response[positions]).mean()
        elif sample['method'] == 'visopd':
            from opd.methods import visopd
            loss, stats = visopd.loss(self.teacher_scorer, sample, student,
                                       self.experiment['method_configs']['visopd'])
            metrics.update(stats)
        else:
            if 'teacher_logits' in sample:
                teacher = sample['teacher_logits'].to(device=student.device)
            else:
                teacher = self.teacher_scorer.score(sample,student.detach())
                metrics['teacher_request']=self.teacher_scorer.last_request
                if self.teacher_scorer.last_components:metrics['components']=self.teacher_scorer.last_components
            if student.shape != teacher.shape:raise ValueError('Teacher/student supervision geometry mismatch')
            if sample['method']=='eopdlm':
                method = self.experiment['method_configs']['eopdlm']
                diffusion = self.experiment['diffusion']
                mask_id, block_size = diffusion['mask_token_id'], diffusion['block_size']
                left_complete = torch.tensor([
                    all(reconstruction.noisy[j] != mask_id
                        for j in range((pos // block_size) * block_size, pos))
                    for pos in reconstruction.supervised
                ], dtype=torch.bool, device=student.device)
                values,details=eopdlm.loss(student,teacher,left_complete=left_complete,
                    entropy_threshold=method['entropy_threshold_nats'],reverse_skew_alpha=method['reverse_skew_alpha'],
                    reverse_weight=method['reverse_weight'],forward_weight=method['forward_weight'],top_k=method['top_k'])
                metrics['components']={key:{'sum':value.detach().to(device='cpu',dtype=torch.float64).sum().item(),
                                            'count':value.numel()} for key,value in details.items()}
                loss=values.mean()
            elif sample['method'] in ['opdlm-top16','dopd-top16']:
                if sample['method']=='dopd-top16' and not (sample.get('future_targets_verified') is True
                        or metrics.get('teacher_request',{}).get('future_targets_checked') is True):
                    raise ValueError('d-OPD requires completed future-aware teacher correction')
                loss=opdlm_top16.loss(student,teacher).mean()
            else:raise ValueError('Unknown method')
        self.last_metrics = metrics
        return loss
