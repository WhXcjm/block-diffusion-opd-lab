"""Methods injected into the actual vLLM Ascend worker through its public extension API."""
from collections import Counter
import hashlib
import inspect
import json
from pathlib import Path

import torch

from .precision import validate_compute_observation, validate_observation


def _tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _tensors(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _tensors(item)


def _source_identity(value):
    file = Path(inspect.getfile(type(value)))
    return {"class": type(value).__module__ + "." + type(value).__name__,
            "source_path": str(file), "source_sha256": hashlib.sha256(file.read_bytes()).hexdigest()}


class OPDWorkerExtension:
    def opd_reload_weights(self, model_path, identity, previous_version):
        from .weight_switch import reload_worker
        return reload_worker(self, model_path, identity, previous_version)

    def opd_sync_shared_weights(self, descriptor, previous_version, verify):
        from .weight_switch import sync_shared_worker
        return sync_shared_worker(self,descriptor,previous_version,verify=verify)

    def opd_forward_snapshot(self):
        return {phase:dict(values) for phase,values in self._opd_forward_counts.items()}

    def opd_fetch_audits(self, audit_ids):
        runner = self.model_runner
        result = []
        for audit_id in audit_ids:
            audit = runner.opd_audits[audit_id]
            if not audit['finished'] or audit['weight_version'] != self._opd_weight_version:
                raise RuntimeError('Cannot publish an unfinished or stale-weight generation audit')
            result.append(runner.opd_audits.pop(audit_id))
            runner.opd_states.pop(audit['request_id'], None)
        return result

    def opd_observe_compute(self):
        from .compiler_cache import observation as compiler_cache_observation
        observation = {'input_dtypes': dict(self._opd_activation_inputs),
                       'output_dtypes': dict(self._opd_activation_outputs),
                       'weight_version': self._opd_weight_version,
                       'scope': 'first_execution_per_module_per_weight_version',
                       'modules_observed': self._opd_activation_observed,
                       'compiler_cache':compiler_cache_observation()}
        runner = getattr(self.model_runner, 'opd_runner', None)
        if runner is not None:observation['native_graph'] = dict(runner.graph_counts)
        return validate_compute_observation(observation)

    def _arm_compute_observation(self, model):
        # Rearm after each accepted weight version, then remove each layer's
        # hook after its first real execution instead of counting it forever.
        for handle in getattr(self, '_opd_activation_handles', {}).values():handle.remove()
        self._opd_activation_handles = {}
        self._opd_activation_inputs, self._opd_activation_outputs = Counter(), Counter()
        self._opd_activation_observed = 0
        def observe(module, inputs, output):
            incoming = [t for t in _tensors(inputs) if t.is_floating_point()]
            outgoing = [t for t in _tensors(output) if t.is_floating_point()]
            if any(t.dtype != torch.bfloat16 for t in incoming+outgoing):
                raise RuntimeError('Actual linear/embedding activations must be BF16')
            if not outgoing:return
            self._opd_activation_inputs.update(str(t.dtype) for t in incoming)
            self._opd_activation_outputs.update(str(t.dtype) for t in outgoing)
            self._opd_activation_observed += 1
            self._opd_activation_handles.pop(module).remove()
        for module in model.modules():
            if hasattr(module, 'quant_method'):
                self._opd_activation_handles[module] = module.register_forward_hook(observe)

    def opd_synchronize(self):
        torch.npu.synchronize()
        return {'synchronized': True, 'current_npu': torch.npu.current_device()}

    def opd_attest_precision(self, phase, weight_version, fingerprint_parameters=True):
        runner = self.model_runner
        if phase != 'startup' and (getattr(runner, 'opd_states', None) or getattr(runner, 'opd_audits', None)
                                   or runner.execute_model_state is not None):
            raise RuntimeError('Drain requests and consume all rollout audits before accepting a weight version')
        model = runner.model
        if not hasattr(self, '_opd_forward_counts'):
            self._opd_forward_counts = {}
            self._opd_forward_stack = []
            def before_forward(module, args, kwargs):
                context = dict(getattr(module,'_opd_metric_context',None) or {'scope':'unclassified','phase':'forward'})
                if context.get('scope') == 'ar':
                    from vllm.forward_context import get_forward_context
                    metadata = get_forward_context().attn_metadata
                    if isinstance(metadata,dict):
                        metadata = next(iter(metadata.values()),None)
                    prefills,decodes = getattr(metadata,'num_prefills',0),getattr(metadata,'num_decodes',0)
                    context['phase'] = 'mixed' if prefills and decodes else 'prefill' if prefills else 'decode' if decodes else 'forward'
                key = context['scope']+'/'+context['phase']
                self._opd_forward_counts.setdefault(key,Counter())['forward_attempts'] += 1
                self._opd_forward_stack.append((key,context))
            def after_forward(module, args, kwargs, output):
                key,context = self._opd_forward_stack.pop()
                values = self._opd_forward_counts[key]
                if output is None:
                    values['forward_exceptions'] += 1
                    return
                values['model_forward_calls'] += 1
                values['request_forward_passes'] += context.get('requests',0)
                values['input_token_positions'] += context.get('input_positions',0)
                if 'kv_positions' in context:
                    values['kv_context_positions'] += context['kv_positions']
            self._opd_model_hooks = [model.register_forward_pre_hook(before_forward,with_kwargs=True),
                model.register_forward_hook(after_forward,with_kwargs=True,always_call=True)]
            model._opd_graph_hooks = (before_forward, after_forward)
        if not hasattr(self, '_opd_normalization'):
            self._opd_normalization = {'policy': 'native_vllm_ascend_fused',
                'reason': 'Use the native fused normalization at the configured precision'}
        self._arm_compute_observation(model)
        methods = Counter()
        scales = set()
        caches = list(_tensors(getattr(runner, "kv_caches", [])))
        collect_layer_caches = not caches
        for module in model.modules():
            method = getattr(module, "quant_method", None)
            if method is not None:
                methods[type(method).__module__ + "." + type(method).__name__] += 1
            if hasattr(module, "_k_scale_float"):
                scales.update([float(module._k_scale_float), float(module._v_scale_float)])
            if collect_layer_caches and hasattr(module, "kv_cache"):
                caches.extend(_tensors(module.kv_cache))
        hf = self.model_config.hf_config.to_dict()
        observation = {
            "phase": phase, "weight_version": weight_version,
            "normalization": self._opd_normalization,
            "model_quantization": self.model_config.quantization,
            "engine_quant_config": None if self.vllm_config.quant_config is None else repr(self.vllm_config.quant_config),
            "hf_quantization_config": hf.get("quantization_config"),
            "hf_compression_config": hf.get("compression_config"),
            "model_dtype": str(self.model_config.dtype), "resolved_cache_dtype": str(self.cache_dtype),
            "engine_cache_setting": self.cache_config.cache_dtype,
            "quant_methods": dict(methods), "kv_scales": sorted(scales),
            "quant_fusions": {name: bool(getattr(self.vllm_config.compilation_config.pass_config, name))
                              for name in ['fuse_norm_quant', 'fuse_act_quant', 'fuse_attn_quant']},
            "parameter_dtypes": dict(Counter(str(p.dtype) for p in model.parameters())),
            "kv_dtypes": dict(Counter(str(t.dtype) for t in caches)), "kv_tensor_count": len(caches),
            "kv_shapes": [list(t.shape) for t in caches[:4]],
            "runner": _source_identity(runner), "model": _source_identity(model),
            "worker": _source_identity(self), "current_npu": torch.npu.current_device(),
        }
        validate_observation(observation)
        # A content fingerprint of actual loaded parameters, independent of the
        # requested version label. All TP=1 replicas must agree on this value.
        if fingerprint_parameters:
            digest = hashlib.sha256()
            for name, tensor in sorted(model.named_parameters()):
                digest.update(json.dumps([name, list(tensor.shape), str(tensor.dtype)], separators=(",", ":")).encode())
                raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
                digest.update(memoryview(raw))
            observation["loaded_parameters_sha256"] = digest.hexdigest()
        self._opd_weight_version = weight_version
        self.model_runner._opd_weight_version = weight_version
        return observation
