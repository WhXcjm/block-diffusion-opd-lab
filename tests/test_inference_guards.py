"""Fault injection for inference safety guards; no device/runtime acceptance."""
import copy
from pathlib import Path
import unittest
from unittest.mock import Mock

from opd.backends.vllm_ascend.engine import VllmEngine
from opd.backends.vllm_ascend.precision import validate_compute_observation, validate_observation
from opd.config import ConfigurationError, load, validate


class InferenceGuardTests(unittest.TestCase):
    def test_quantized_metadata_methods_cache_and_compiler_paths_are_rejected(self):
        observation = {'model_quantization': None, 'engine_quant_config': None,
            'hf_quantization_config': None, 'hf_compression_config': None,
            'quant_methods': {'vllm_ascend.ops.linear.AscendUnquantizedLinearMethod': 1},
            'quant_fusions': {'fuse_norm_quant': False, 'fuse_act_quant': False, 'fuse_attn_quant': False},
            'parameter_dtypes': {'torch.bfloat16': 1}, 'model_dtype': 'torch.bfloat16',
            'resolved_cache_dtype': 'torch.bfloat16', 'kv_tensor_count': 2,
            'kv_dtypes': {'torch.bfloat16': 2}, 'engine_cache_setting': 'auto', 'kv_scales': [1.0]}
        validate_observation(observation)
        mutations = [(field, {'method': 'int8'}) for field in
                     ['model_quantization', 'engine_quant_config', 'hf_quantization_config', 'hf_compression_config']]
        mutations += [('quant_methods', {'some.QuantizedMethod': 1}), ('quant_methods', {}),
                      ('parameter_dtypes', {'torch.int8': 1}), ('kv_dtypes', {'torch.float8_e4m3fn': 2}),
                      ('kv_tensor_count', 0), ('engine_cache_setting', 'fp8'), ('kv_scales', [0.5]),
                      ('quant_fusions', {'fuse_act_quant': True})]
        for key, value in mutations:
            with self.subTest(key=key, value=value):
                mutated = copy.deepcopy(observation)
                mutated[key] = value
                with self.assertRaises(RuntimeError):
                    validate_observation(mutated)
        for dtype in ['torch.float16', 'torch.float32', 'torch.int8']:
            with self.assertRaises(RuntimeError):
                validate_compute_observation({'input_dtypes': {dtype: 1}, 'output_dtypes': {'torch.bfloat16': 1}})
        with self.assertRaises(RuntimeError):
            validate_compute_observation({'input_dtypes': {}, 'output_dtypes': {}})

    def test_sft_teacher_sampling_cannot_be_silently_changed_to_greedy(self):
        config = load(Path(__file__).resolve().parents[1] / 'configs/experiment.yaml')
        self.assertEqual(config['method_configs']['sft']['label_generation']['temperature'], 1.0)
        config['method_configs']['sft']['label_generation']['temperature'] = 0.0
        with self.assertRaises(ConfigurationError):
            validate(config)


    def test_stochastic_generation_requires_per_request_seed(self):
        engine = VllmEngine.__new__(VllmEngine)
        engine.poisoned = False
        engine.llm = Mock()
        for seeds in (None, [], [1, 2]):
            with self.subTest(seeds=seeds), self.assertRaisesRegex(ValueError, 'explicit'):
                engine.generate_diffusion([[1, 2]], max_new_tokens=4, greedy=False, seeds=seeds)
        engine.llm.generate.assert_not_called()

    def test_poisoned_engine_rejects_ar_and_diffusion(self):
        engine = VllmEngine.__new__(VllmEngine)
        engine.poisoned = True
        with self.assertRaisesRegex(RuntimeError, 'destroyed'):
            engine.generate_ar([[1]], max_new_tokens=4)
        with self.assertRaisesRegex(RuntimeError, 'destroyed'):
            engine.generate_diffusion([[1]], max_new_tokens=4, greedy=True)
