"""Native vLLM loading/generation plus worker-side precision evidence."""
import time
import uuid

from opd.metrics import counter_delta
from opd.weights import weight_identity


class VllmEngine:
    dynamic_thresholds = (0.9,)

    def __init__(self, model_path, identity, *, max_model_len=8192, max_num_seqs=8, tokenizer_path=None,
                 verified_source=False, kv_cache_blocks=None):
        from .compiler_cache import install_launcher_cache_guard
        self.compiler_cache_guard=install_launcher_cache_guard()
        from vllm import LLM
        began = time.monotonic()
        actual_identity = identity if verified_source else weight_identity(model_path)
        if actual_identity != identity:
            raise RuntimeError('Declared weight identity does not match the model files at loading')
        self.identity = actual_identity
        self.poisoned = False
        self.llm = LLM(
            model=actual_identity['root'],tokenizer=tokenizer_path or actual_identity['root'],dtype="bfloat16", quantization=None, kv_cache_dtype="auto",
            tensor_parallel_size=1, distributed_executor_backend="uni", max_model_len=max_model_len,
            max_num_seqs=max_num_seqs, max_num_batched_tokens=1024,
            enable_prefix_caching=False, enforce_eager=True, enable_chunked_prefill=True,
            gpu_memory_utilization=0.35, generation_config="vllm", seed=10086,
            num_gpu_blocks_override=kv_cache_blocks,
            scheduler_cls="opd.backends.vllm_ascend.scheduler.OPDScheduler",
            worker_cls="opd.backends.vllm_ascend.runner.OPDNPUWorker",
            worker_extension_cls="opd.backends.vllm_ascend.worker.OPDWorkerExtension",
        )
        self.load_seconds = time.monotonic() - began
        if not verified_source and weight_identity(actual_identity['root']) != actual_identity:
            self.llm.llm_engine.engine_core.shutdown()
            raise RuntimeError('Weight files changed while the engine was loading')
        self.attestation = self.llm.collective_rpc("opd_attest_precision", args=("startup", identity["sha256"], not verified_source))
        if len(self.attestation) != 1:
            raise RuntimeError("The TP=1 inference worker returned an unexpected number of attestations")

    def generate_ar(self, prompts, *, max_new_tokens):
        if self.poisoned:
            raise RuntimeError('This engine must be destroyed after a device synchronization failure')
        from vllm import SamplingParams
        for ids in prompts:
            if len(ids) + max_new_tokens > self.llm.llm_engine.model_config.max_model_len:
                raise ValueError("Full prompt and generation budget do not fit the model context")
        params = SamplingParams(temperature=0.0, top_p=1.0, top_k=-1, n=1,
                                max_tokens=max_new_tokens, ignore_eos=False, stop=[])
        before_counts = self.llm.collective_rpc('opd_forward_snapshot')[0]
        started = time.monotonic()
        outputs = self.llm.generate([{"prompt_token_ids": list(ids)} for ids in prompts], params, use_tqdm=False)
        self.llm.collective_rpc('opd_synchronize')
        seconds = time.monotonic() - started
        rows = []
        for ids, request in zip(prompts, outputs, strict=True):
            output = request.outputs[0]
            rows.append({"prompt_ids": list(ids), "token_ids": list(output.token_ids), "text": output.text,
                         "finish_reason": output.finish_reason, "stop_reason": output.stop_reason,
                         "generated_tokens": len(output.token_ids), "weight_version": self.identity["sha256"],
                         "actual_request": {"do_sample": False, "temperature": params.temperature,
                             "top_p": params.top_p, "top_k": params.top_k, "max_tokens": params.max_tokens,
                             "ignore_eos": params.ignore_eos, "stop": params.stop, "n": params.n,
                             "decoding_mode":"ar_greedy","remasking_strategy":None,"dynamic_threshold":None}})
        compute = self.llm.collective_rpc('opd_observe_compute')
        return {"rows": rows, "batch_seconds": seconds, "compute_observation": compute,
                'forward_counts':counter_delta(before_counts,self.llm.collective_rpc('opd_forward_snapshot')[0])}

    def close(self):
        self.llm.llm_engine.engine_core.shutdown()

    def reload_weights(self, model_path, identity):
        from .weight_switch import reload_engine
        return reload_engine(self, model_path, identity)

    def sync_shared_weights(self, descriptor, *, verify=False):
        from .weight_switch import sync_shared_engine
        return sync_shared_engine(self,descriptor,verify=verify)

    def generate_labels(self, prompts, protocol):
        """Sample real AR teacher labels using the frozen SFT request contract."""
        if self.poisoned or self.llm.llm_engine.has_unfinished_requests():
            raise RuntimeError('Teacher engine is not ready for a new label batch')
        from vllm import SamplingParams
        expected={'temperature':1.0,'top_p':1.0,'top_k':-1,'seed':10086,
                  'max_tokens':4000,'ignore_eos':True,'stop_token_ids':[151645]}
        if protocol!=expected:raise ValueError('SFT teacher label protocol changed')
        if not prompts or any(not p or len(p)+protocol['max_tokens']>self.llm.llm_engine.model_config.max_model_len for p in prompts):
            raise ValueError('Teacher prompt and full label budget must fit context')
        params=SamplingParams(**protocol,n=1,stop=None)
        before=self.llm.collective_rpc('opd_forward_snapshot')[0];started=time.monotonic()
        outputs=self.llm.generate([{'prompt_token_ids':list(p)} for p in prompts],params,use_tqdm=False)
        self.llm.collective_rpc('opd_synchronize')
        rows=[]
        for prompt,request in zip(prompts,outputs,strict=True):
            result=request.outputs[0]
            rows.append({'prompt_ids':list(prompt),'token_ids':list(result.token_ids),'text':result.text,
                'finish_reason':result.finish_reason,'stop_reason':result.stop_reason,
                'weight_version':self.identity['sha256'],'requested_parameters':dict(protocol),
                'actual_request':{'temperature':params.temperature,'top_p':params.top_p,'top_k':params.top_k,
                    'seed':params.seed,'max_tokens':params.max_tokens,'ignore_eos':params.ignore_eos,
                    'stop_token_ids':list(params.stop_token_ids),'n':params.n,'stop':params.stop,'do_sample':True}})
        return {'rows':rows,'batch_seconds':time.monotonic()-started,
                'forward_counts':counter_delta(before,self.llm.collective_rpc('opd_forward_snapshot')[0]),
                'compute_observation':self.llm.collective_rpc('opd_observe_compute')}

    def generate_diffusion(self, prompts, *, max_new_tokens, greedy, seeds=None,
                           remasking_strategy="low_confidence_dynamic", dynamic_threshold=0.9):
        """Submit real native requests; only the scheduler allocates/frees KV."""
        if remasking_strategy not in ['low_confidence_static','low_confidence_dynamic']: raise ValueError('Unknown remasking strategy')
        if remasking_strategy=='low_confidence_static': dynamic_threshold=None
        elif dynamic_threshold not in self.dynamic_thresholds: raise ValueError('Frozen dynamic threshold must be 0.9')
        if self.poisoned:
            raise RuntimeError('This engine must be destroyed after a device failure')
        if not prompts or any(not p for p in prompts) or max_new_tokens < 1:
            raise ValueError('Empty prompts or generation budget')
        if not greedy and (seeds is None or len(seeds) != len(prompts)):
            raise ValueError('Stochastic rollout requires one explicit seed per request')
        engine = self.llm.llm_engine
        if engine.has_unfinished_requests():
            raise RuntimeError('Drain pending requests before submitting a new OPD generation task')
        if any(len(p)+max_new_tokens > engine.model_config.max_model_len for p in prompts):
            raise ValueError('Prompt and response budget exceed context capacity')
        from vllm import SamplingParams
        audit_ids = [uuid.uuid4().hex for _ in prompts]
        seeds = seeds or [10086]*len(prompts)
        if len(seeds) != len(prompts):
            raise ValueError('Seed count differs from request count')
        params = [SamplingParams(temperature=0.0 if greedy else 1.0, top_p=1.0, top_k=-1,
            n=1, max_tokens=max_new_tokens, seed=seed, ignore_eos=False, stop=[],
            extra_args={'opd': {'audit_id': audit_id, 'weight_version': self.identity['sha256'],
                                'remasking_strategy':remasking_strategy,'dynamic_threshold':dynamic_threshold}})
            for seed, audit_id in zip(seeds, audit_ids, strict=True)]
        pool = engine.engine_core.engine_core.scheduler.kv_cache_manager.block_pool
        before_counts = self.llm.collective_rpc('opd_forward_snapshot')[0]
        before, started = pool.get_num_free_blocks(), time.monotonic()
        try:
            outputs = self.llm.generate([{'prompt_token_ids': list(p)} for p in prompts], params, use_tqdm=False)
            self.llm.collective_rpc('opd_synchronize')
            audits = self.llm.collective_rpc('opd_fetch_audits', args=(audit_ids,))[0]
            if pool.get_num_free_blocks() != before:
                raise RuntimeError('Native scheduler did not release all completed request pages')
            for request, audit, param in zip(outputs, audits, params, strict=True):
                raw = audit['raw_tokens']
                expected = raw[:raw.index(151645)+1] if 151645 in raw else raw
                actual = list(request.outputs[0].token_ids)
                if expected != actual:
                    raise RuntimeError('Native output processing disagrees with the raw diffusion audit')
                audit.update(token_ids=actual, text=request.outputs[0].text,
                    native_finish_reason=request.outputs[0].finish_reason,native_stop_reason=request.outputs[0].stop_reason,
                    actual_request={'max_tokens':param.max_tokens,'temperature':param.temperature,
                        'top_p':param.top_p,'top_k':param.top_k,'n':param.n,'seed':param.seed,
                        'do_sample':not greedy,'ignore_eos':param.ignore_eos,'stop':param.stop,
                        'remasking_strategy':remasking_strategy,'dynamic_threshold':dynamic_threshold,
                        'decoding_mode':('static' if remasking_strategy=='low_confidence_static' else 'dynamic')+('_greedy' if greedy else '_sampling'),
                        'block_size':4,'denoising_steps_per_block':4,'mask_token_id':151669,'eos_token_id':151645})
            return {'rows': audits, 'batch_seconds': time.monotonic()-started,
                    'forward_counts':counter_delta(before_counts,self.llm.collective_rpc('opd_forward_snapshot')[0]),
                    'compute_observation': self.llm.collective_rpc('opd_observe_compute'),
                    'native_kv_pages_released': True}
        except BaseException:
            self.poisoned = True
            raise
