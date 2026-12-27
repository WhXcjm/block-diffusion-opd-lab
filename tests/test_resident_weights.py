"""CPU checks of the actual RAM transfer and coalesced TP reduction functions."""
import ast
import copy
import math
import os
from pathlib import Path
import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from opd.weights import qwen3_shapes,validate_shared_layout
from opd.backends.vllm_ascend.weight_switch import sync_shared_worker

try:import torch
except ImportError:torch=None

CONFIG={'model_type':'qwen3','attention_bias':False,'vocab_size':16,'hidden_size':8,
    'intermediate_size':12,'num_hidden_layers':1,'num_attention_heads':2,
    'num_key_value_heads':1,'head_dim':4,'tie_word_embeddings':True}
SOURCE=Path(__file__).parents[1]/'src/opd/backends/mindspeed_mm'


def source_object(file,name,namespace):
    """Execute the production function without importing accelerator packages."""
    tree=ast.parse((SOURCE/file).read_text(encoding='utf8'))
    node=next(n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(SOURCE/file),'exec'),namespace)
    return namespace[name]


class SharedLayoutTests(unittest.TestCase):
    def test_missing_fused_inputs_wrong_dtype_and_overlap_are_rejected(self):
        rows=[];offset=0
        for name,shape in qwen3_shapes(CONFIG).items():
            size=math.prod(shape)*2;rows.append(dict(name=name,shape=shape,offset=offset,bytes=size));offset+=size
        valid=dict(tensors=rows,bytes=offset,path='/proc/123/fd/4',dtype='bfloat16',sealed=True)
        validate_shared_layout(valid,CONFIG)
        for part in ['q_proj','k_proj','v_proj','gate_proj','up_proj']:
            changed=copy.deepcopy(valid);changed['tensors']=[r for r in rows if part not in r['name']]
            with self.subTest(part=part),self.assertRaises(ValueError):validate_shared_layout(changed,CONFIG)
        for key,value in [('dtype','float32'),('sealed',False),('path','/tmp/weights.bin')]:
            with self.subTest(key=key),self.assertRaises(ValueError):validate_shared_layout(dict(valid,**{key:value}),CONFIG)
        changed=copy.deepcopy(valid);changed['tensors'][1]['offset']=0
        with self.assertRaises(ValueError):validate_shared_layout(changed,CONFIG)


class ResidentKVCacheTests(unittest.TestCase):
    def initialize(self, resident):
        from opd.backends.vllm_ascend.engine import VllmEngine
        path=SOURCE.parents[1]/'workers.py'
        worker=next(n for n in ast.parse(path.read_text(encoding='utf8')).body
                    if isinstance(n,ast.ClassDef) and n.name=='InferenceWorker')
        method=next(n for n in worker.body if isinstance(n,ast.FunctionDef) and n.name=='initialize_engine')
        method.decorator_list=[]
        namespace={'os':os,'ray':SimpleNamespace(get_runtime_context=lambda:SimpleNamespace(
            get_accelerator_ids=lambda:{'NPU':['0']}))}
        exec(compile(ast.Module(body=[method],type_ignores=[]),str(path),'exec'),namespace)
        native=Mock();native.return_value.collective_rpc.return_value=[{'dtype':'bfloat16'}]
        identity={'root':'/weights','sha256':'fixed'}
        instance=SimpleNamespace(rank=0,resident=resident)
        with patch.dict(sys.modules,{'vllm':SimpleNamespace(LLM=native)}), \
             patch.dict(os.environ,{},clear=False), \
             patch('opd.backends.vllm_ascend.compiler_cache.install_launcher_cache_guard'), \
             patch('opd.backends.vllm_ascend.engine.weight_identity',return_value=identity):
            namespace['initialize_engine'](instance,'/weights',identity)
        self.assertIsInstance(instance.engine,VllmEngine)
        return native.call_args.kwargs

    def test_resident_budget_reaches_native_llm_without_changing_request_capacity(self):
        options=self.initialize(True)
        self.assertEqual(options['num_gpu_blocks_override'],585)
        self.assertEqual((options['max_num_seqs'],options['max_model_len']),(8,8192))
        self.assertEqual(options['dtype'],'bfloat16')
        self.assertIsNone(options['quantization'])

    def test_independent_inference_keeps_default_kv_sizing(self):
        self.assertIsNone(self.initialize(False)['num_gpu_blocks_override'])

    def test_frozen_qwen3_bf16_capacity_fits_eight_longest_requests(self):
        blocks=self.initialize(True)['num_gpu_blocks_override']
        self.assertGreaterEqual(blocks,8*math.ceil(8192/128)+1)
        kv_bytes=28*2*blocks*128*8*128*2
        self.assertLessEqual(kv_bytes,8*1024**3)
        self.assertGreater(kv_bytes,7.9*1024**3)


@unittest.skipUnless(torch is not None and sys.platform=='linux','Linux CPU Torch required')
class ResidentTorchTests(unittest.TestCase):
    def test_sealed_memory_native_loader_bridge_and_first_sync_probes(self):
        config=SimpleNamespace(**CONFIG,to_dict=lambda:dict(CONFIG))
        values={name:torch.arange(math.prod(shape),dtype=torch.float32).reshape(shape)/7+i
                for i,(name,shape) in enumerate(qwen3_shapes(CONFIG).items())}
        values['lm_head.weight']=values['model.embed_tokens.weight']
        backend=SimpleNamespace(model=SimpleNamespace(student=SimpleNamespace(config=config)),
                                scheduler=SimpleNamespace(completed_updates=800))
        share=source_object('model_archive.py','share_inference_weights',dict(torch=torch,time=time,
            get_model_state_dict=lambda *a,**k:dict(values),StateDictOptions=lambda **k:k,controller_call=lambda fn:fn()))
        descriptor=share(backend,identity={'sha256':'restored-800'})
        parameters={};mapping={}
        for name,shape in qwen3_shapes(CONFIG).items():
            target=name;start=0;target_shape=shape
            if '.q_proj.' in name or '.k_proj.' in name or '.v_proj.' in name:
                part=next(p for p in ['q_proj','k_proj','v_proj'] if '.'+p+'.' in name)
                target=name.replace(part,'qkv_proj');start={'q_proj':0,'k_proj':8,'v_proj':12}[part];target_shape=[16,8]
            elif '.gate_proj.' in name or '.up_proj.' in name:
                part='gate_proj' if '.gate_proj.' in name else 'up_proj'
                target=name.replace(part,'gate_up_proj');start=0 if part=='gate_proj' else 12;target_shape=[24,8]
            parameters.setdefault(target,torch.zeros(target_shape,dtype=torch.bfloat16))
            mapping[name]=(target,start,shape[0])
        def load_weights(items):
            loaded=set()
            for name,value in items:
                target,start,size=mapping[name]
                parameters[target][start:start+size].copy_(value);loaded.add(target)
            return loaded
        cache=torch.ones(2,4,dtype=torch.bfloat16)
        runner=SimpleNamespace(model=SimpleNamespace(load_weights=load_weights,named_parameters=lambda:parameters.items()),
            model_config=SimpleNamespace(hf_config=config),kv_caches=[cache],execute_model_state=None,
            _opd_weight_version='initial',opd_states={},opd_audits={})
        def attest(stage,version,*args):
            runner._opd_weight_version=worker._opd_weight_version=version
            return {'weight_version':version}
        worker=SimpleNamespace(model_runner=runner,_opd_weight_version='initial',opd_attest_precision=attest)
        try:
            with patch.object(torch,'npu',SimpleNamespace(synchronize=lambda:None),create=True),patch.dict(sys.modules,
                    {'opd.backends.vllm_ascend.worker':SimpleNamespace(_tensors=lambda x:iter(x))}):
                receipt=sync_shared_worker(worker,descriptor,'initial',verify=True)
                self.assertTrue(receipt['memory_probe_verified']);self.assertEqual(receipt['optimizer_step'],800)
                self.assertEqual(cache.sum().item(),0)
                for name,value in values.items():
                    if name=='lm_head.weight':continue
                    target,start,size=mapping[name]
                    self.assertTrue(torch.equal(parameters[target][start:start+size],value.to(torch.bfloat16)),name)
                with self.assertRaisesRegex(RuntimeError,'Stale'):
                    sync_shared_worker(worker,descriptor,'initial',verify=False)
            with open(descriptor['path'],'r+b',buffering=0) as stream:
                with self.assertRaises(PermissionError):stream.write(b'\0')
        finally:os.close(backend.inference_shared_fd)

    def test_batched_qk_sum_preserves_each_gradient_and_calls_collective_once(self):
        class Base:
            def __init__(self,*args,**kwargs):pass
            def prepare_grads(self):return 'ready'
        group=object();data=object()
        mesh={'tensor':SimpleNamespace(size=lambda:2,get_group=lambda:group),'data':data}
        gradients=[torch.tensor([0.13,1.25,-3.7]),torch.tensor([5.1,-0.9])]
        peer=[torch.tensor([0.37,0.75,3.2]),torch.tensor([2.2,0.2])]
        expected=[(a.to(torch.bfloat16)+b.to(torch.bfloat16)).float() for a,b in zip(gradients,peer)]
        calls=[]
        def reduce(buffer,*,group):
            calls.append(group);self.assertEqual(buffer.dtype,torch.bfloat16)
            buffer.add_(torch.cat(peer).to(torch.bfloat16))
        cls=source_object('optimizer.py','OPDOptimizer',dict(torch=torch,dist=SimpleNamespace(all_reduce=reduce),
                                                           FP32Optimizer=Base))
        parameters=[SimpleNamespace(grad=SimpleNamespace(device_mesh=data,placements=[],to_local=lambda a=a:a))
                    for a in gradients]
        optimizer=cls(None,None,mesh,parameters);self.assertEqual(optimizer.prepare_grads(),'ready')
        self.assertEqual(calls,[group]);self.assertEqual(optimizer.qk_norm_reductions,2)
        for actual,wanted in zip(gradients,expected):self.assertTrue(torch.equal(actual,wanted))


if __name__=='__main__':unittest.main()
