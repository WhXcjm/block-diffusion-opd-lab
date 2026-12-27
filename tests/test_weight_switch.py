import copy
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from opd.backends.vllm_ascend.weight_switch import compatible_configs, reload_engine


class WeightSwitchTests(unittest.TestCase):
    def setUp(self):
        self.old = {'root':'/weights/A','sha256':'A'}
        self.new = {'root':'/weights/B','sha256':'B'}
        self.scheduler = SimpleNamespace(cache_config=SimpleNamespace(enable_prefix_caching=False),
            has_requests=Mock(return_value=False),kv_cache_manager=SimpleNamespace(
                block_pool=SimpleNamespace(get_num_free_blocks=Mock(return_value=17))))
        self.engine = SimpleNamespace(has_unfinished_requests=Mock(return_value=False),
            engine_core=SimpleNamespace(engine_core=SimpleNamespace(scheduler=self.scheduler)),
            reset_prefix_cache=Mock(return_value=True), step=Mock())
        self.rpc = Mock(return_value=[{'attestation':{'weight_version':'B'}}])
        self.wrapper = SimpleNamespace(poisoned=False,identity=self.old,attestation=[],
            llm=SimpleNamespace(llm_engine=self.engine,collective_rpc=self.rpc))

    def invoke(self):
        with patch('opd.backends.vllm_ascend.engine.weight_identity', return_value=self.new), \
             patch('opd.backends.vllm_ascend.weight_switch._configs'):
            return reload_engine(self.wrapper,'/weights/B',self.new)

    def test_structure_and_quantization_changes_are_rejected(self):
        original={'model_type':'qwen3','num_hidden_layers':28,'hidden_size':2048,'eos_token_id':151645}
        explicit=dict(original,layer_types=['full_attention']*28,transformers_version='4.53.0',dtype='bfloat16')
        compatible_configs(original,explicit)
        for key,value in [('hidden_size',4096),('eos_token_id',2),('use_sliding_window',True),
                          ('quantization_config',{'quant_method':'fp8'})]:
            changed=copy.deepcopy(explicit);changed[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):compatible_configs(original,changed)

    def test_live_request_cannot_touch_weights_or_caches(self):
        self.engine.has_unfinished_requests.return_value=True
        with self.assertRaisesRegex(RuntimeError,'unfinished'):self.invoke()
        self.rpc.assert_not_called();self.engine.reset_prefix_cache.assert_not_called()
        self.assertIs(self.wrapper.identity,self.old);self.assertFalse(self.wrapper.poisoned)

    def test_completed_request_cleanup_precedes_native_loader(self):
        self.scheduler.has_requests.side_effect=[True,False,False]
        result=self.invoke()
        self.engine.step.assert_called_once();self.rpc.assert_called_once_with('opd_reload_weights',args=('/weights/B',self.new,'A'))
        self.assertEqual(self.wrapper.identity,self.new);self.assertFalse(self.wrapper.poisoned)
        self.assertEqual(result['free_kv_blocks_before'],result['free_kv_blocks_after'])
        self.assertEqual(self.engine.reset_prefix_cache.call_count,2)

    def test_failed_reset_or_partial_load_requires_new_engine(self):
        self.engine.reset_prefix_cache.return_value=False
        with self.assertRaisesRegex(RuntimeError,'reset rejected'):self.invoke()
        self.assertTrue(self.wrapper.poisoned);self.rpc.assert_not_called()
        self.wrapper.poisoned=False;self.engine.reset_prefix_cache.return_value=True
        self.rpc.side_effect=RuntimeError('partial native load')
        with self.assertRaisesRegex(RuntimeError,'partial native'):self.invoke()
        self.assertTrue(self.wrapper.poisoned);self.assertIs(self.wrapper.identity,self.old)
        with self.assertRaisesRegex(RuntimeError,'poisoned'):self.invoke()

    def test_wrong_ack_or_changed_files_never_publish_new_version(self):
        self.rpc.return_value=[{'attestation':{'weight_version':'wrong'}}]
        with self.assertRaisesRegex(RuntimeError,'acknowledge'):self.invoke()
        self.assertTrue(self.wrapper.poisoned);self.assertIs(self.wrapper.identity,self.old)
        self.wrapper.poisoned=False;self.rpc.return_value=[{'attestation':{'weight_version':'B'}}]
        with patch('opd.backends.vllm_ascend.engine.weight_identity',side_effect=[self.new,{'sha256':'changed'}]), \
             patch('opd.backends.vllm_ascend.weight_switch._configs'):
            with self.assertRaisesRegex(RuntimeError,'files changed'):reload_engine(self.wrapper,'/weights/B',self.new)
        self.assertTrue(self.wrapper.poisoned);self.assertIs(self.wrapper.identity,self.old)

    def test_prefix_caching_or_page_leak_fails_closed(self):
        self.scheduler.cache_config.enable_prefix_caching=True
        with self.assertRaisesRegex(RuntimeError,'prefix caching disabled'):self.invoke()
        self.rpc.assert_not_called()
        self.scheduler.cache_config.enable_prefix_caching=False
        self.scheduler.kv_cache_manager.block_pool.get_num_free_blocks.side_effect=[17,16]
        with self.assertRaisesRegex(RuntimeError,'leaked'):self.invoke()
        self.assertTrue(self.wrapper.poisoned);self.assertIs(self.wrapper.identity,self.old)


if __name__ == '__main__':unittest.main()
