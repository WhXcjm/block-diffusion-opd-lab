"""Frozen causal teacher; owned by a verl MM worker and excluded from its optimizer."""
from collections import Counter
import time

import torch
from transformers import AutoModelForCausalLM

from opd.backends.vllm_ascend.engine import weight_identity
from opd.config import fingerprint
from opd.training_data import teacher_predictor_offsets
from .future import cache_pairs


class FrozenTeacher:
    # A plain owner, deliberately not nn.Module: checkpoints/optimizers contain
    # only the student. Teacher logits are detached BF16; losses normalize FP32.
    def __init__(self, identity, *, mesh=None, future_cache_budget=2147483648, verified_source=False):
        started=time.monotonic()
        if not verified_source and weight_identity(identity['root'])!=identity:raise ValueError('Teacher weight content changed')
        self.identity=identity;self.mesh=mesh;self.future_cache_budget=future_cache_budget
        self.model=AutoModelForCausalLM.from_pretrained(identity['root'],torch_dtype=torch.bfloat16,
            local_files_only=True,attn_implementation='eager').to('npu').eval().requires_grad_(False)
        self.forward_calls=0;self.input_token_positions=0;self.projected_rows=0;self.seconds=0.
        self.observed_logits=set();self.cache_dtypes=set();self.cache_forward_calls=0
        self.branch_counts={key:0 for key in ['forward_calls','input_token_positions','projected_rows','cache_forward_calls']}
        def count_backbone(module,args,kwargs,output):
            self.forward_calls+=1;self.input_token_positions+=kwargs['input_ids'].numel()
            if kwargs.get('use_cache'):self.cache_forward_calls+=1
            if kwargs.get('past_key_values') is not None:
                self.branch_counts['forward_calls']+=1
                self.branch_counts['input_token_positions']+=kwargs['input_ids'].numel()
                self.branch_counts['cache_forward_calls']+=int(bool(kwargs.get('use_cache')))
        def count_head(module,args,kwargs,output):
            self.projected_rows+=output.logits.shape[0]*output.logits.shape[1]
            self.observed_logits.add(str(output.logits.dtype))
            if kwargs.get('use_cache') and not self.cache_dtypes:
                self.cache_dtypes.update(str(t.dtype) for pair in cache_pairs(output.past_key_values) for t in pair)
            if kwargs.get('past_key_values') is not None:
                self.branch_counts['projected_rows']+=output.logits.shape[0]*output.logits.shape[1]
        self.model.model.register_forward_hook(count_backbone,with_kwargs=True)
        self.model.register_forward_hook(count_head,with_kwargs=True)
        if not verified_source and weight_identity(identity['root'])!=identity:raise ValueError('Teacher weight changed during loading')
        self.load_seconds=time.monotonic()-started

    def attest(self):
        dtypes=Counter(str(p.dtype) for p in self.model.parameters())
        if set(dtypes)!={'torch.bfloat16'} or any(p.requires_grad for p in self.model.parameters()):
            raise RuntimeError('Teacher must remain frozen, unquantized BF16')
        if self.observed_logits and self.observed_logits!={'torch.bfloat16'}:
            raise RuntimeError('Teacher head did not compute BF16 logits')
        if self.cache_dtypes and self.cache_dtypes!={'torch.bfloat16'}:
            raise RuntimeError('Teacher KV cache must remain unquantized BF16')
        return {'backend':'transformers_causal_eager','weight_version':self.identity['sha256'],
            'parameter_dtypes':dict(dtypes),'observed_logit_dtypes':sorted(self.observed_logits),
            'requires_grad':False,'load_seconds':self.load_seconds,'kv_cache_used':bool(self.cache_dtypes),
            'actual_kv_dtypes':sorted(self.cache_dtypes)}

    def counters(self):
        return {'forward_calls':self.forward_calls,'input_token_positions':self.input_token_positions,
                'projected_rows':self.projected_rows,'cache_forward_calls':self.cache_forward_calls,'seconds':self.seconds,
                **{'branch_'+key:value for key,value in self.branch_counts.items()}}

    @torch.no_grad()
    def score(self, sample, student_logits):
        if sample['teacher_weight_version']!=self.identity['sha256']:
            raise ValueError('Supervision request belongs to another teacher')
        if sample['method'] not in ['opdlm-top16','eopdlm','dopd-top16']:raise ValueError('Unknown teacher objective')
        response=sample['reconstruction'].response;positions=sample['reconstruction'].supervised
        prompt=sample['prompt_ids'];clean=torch.tensor([*prompt,*response],device='npu',dtype=torch.long)
        predictor_positions=teacher_predictor_offsets(len(prompt),len(response),positions)
        offsets=torch.tensor(predictor_positions,device='npu',dtype=torch.long)
        torch.npu.synchronize();started=time.monotonic()
        logits=self.model(input_ids=clean[None],use_cache=False,logits_to_keep=offsets).logits[0]
        if logits.shape!=student_logits.shape or not torch.isfinite(logits).all():
            raise RuntimeError('Teacher supervision geometry or finite-logit check failed')
        self.last_request={'weight_version':self.identity['sha256'],
            'clean_ids_sha256':fingerprint([*prompt,*response]),'predictor_positions':predictor_positions,
            'logits_shape':list(logits.shape),'logits_dtype':str(logits.dtype)}
        self.last_components={}
        if sample['method']=='dopd-top16':
            from .future import correct_targets
            logits,audit=correct_targets(self.model,self.mesh,clean,len(prompt),sample['reconstruction'],
                logits,student_logits,verified=sample['verification']['correct'],cache_budget=self.future_cache_budget)
            self.cache_dtypes.update(audit['cache_dtypes'])
            self.last_request.update(future_targets_checked=True,future=audit,target_dtype=str(logits.dtype))
            self.last_components={name:{'sum':value,'count':len(positions)} for name,value in {
                'future_eligible_positions':audit['eligible_positions'],
                'future_candidate_evaluations':audit['candidate_evaluations'],
                'verifier_correct_positions':len(positions)*int(audit['verified_correct'])}.items()}
        torch.npu.synchronize();self.seconds+=time.monotonic()-started
        self.attest()
        return logits
