"""Small CPU checks for batched reveal decisions and native block bookkeeping."""
import ast
from collections import Counter
from contextlib import contextmanager, nullcontext
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:import torch
except ImportError:torch=None


@unittest.skipUnless(torch is not None,'CPU Torch required')
class RevealBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from opd.backends.vllm_ascend.sampling import reveal,reveal_batch
        cls.reveal=staticmethod(reveal);cls.batch=staticmethod(reveal_batch)
        torch.set_num_threads(1)

    def compare(self,scores,canvases,step,greedy,masked=False):
        left=[torch.Generator().manual_seed(7+i) for i in range(len(scores))]
        right=[torch.Generator().manual_seed(7+i) for i in range(len(scores))]
        expected=[]
        for score,canvas,g,rng in zip(scores,canvases,greedy,left,strict=True):
            p,t=self.reveal(score,torch.tensor(canvas),step,greedy=g,generator=rng,mask_id=31)
            expected.append((p.tolist(),t.tolist()))
        supplied=[s[[i for i,t in enumerate(c) if t==31]] for s,c in zip(scores,canvases,strict=True)] if masked else scores
        result=self.batch(supplied,canvases,step,greedy=greedy,generators=right,mask_id=31,
                          scores_are_masked=masked)
        self.assertEqual(result,expected)
        for a,b in zip(left,right,strict=True):self.assertTrue(torch.equal(a.get_state(),b.get_state()))

    def test_seeds_partial_canvases_steps_and_ties_match_individual_policy(self):
        generator=torch.Generator().manual_seed(867)
        canvases=[[31]*4,[1,31,31,2],[31],[31,31,31]]
        for step in range(1,5):
            for greedy in [[True]*4,[False]*4,[True,False,True,False]]:
                scores=[torch.randn(len(c),32,generator=generator) for c in canvases]
                with self.subTest(step=step,greedy=greedy):self.compare(scores,canvases,step,greedy)
                self.compare(scores,canvases,step,greedy,masked=True)
                self.compare([torch.zeros_like(s) for s in scores],canvases,step,greedy)
                self.compare([torch.zeros_like(s) for s in scores],canvases,step,greedy,masked=True)

    def test_confident_union_and_mask_exclusion(self):
        scores=torch.full((4,32),-100.)
        scores[:,5]=0.;scores[:,6]=torch.tensor([-4.,-3.,0.,0.]);scores[:,31]=80.
        for step in range(1,5):
            self.compare([scores,scores],[[31]*4,[31,7,31,31]],step,[True,False])
        self.compare([scores,scores],[[31]*4,[31,7,31,31]],2,[True,False],masked=True)

    def test_nonfinite_masked_logits_fail_before_rng_advances(self):
        for value in [float('nan'),float('inf'),-float('inf')]:
            scores=torch.zeros(4,32);scores[2,7]=value;rng=torch.Generator().manual_seed(9)
            before=rng.get_state()
            with self.assertRaisesRegex(RuntimeError,'Non-finite'):
                self.batch([scores],[[31]*4],1,greedy=[False],generators=[rng],mask_id=31)
            self.assertTrue(torch.equal(before,rng.get_state()))

    def test_bf16_partial_rows_preserve_decisions_and_each_rng(self):
        generator=torch.Generator().manual_seed(229)
        canvases=[[31,31,31,31],[31],[4,31,31],[31,7,31,31],[31,31]]
        scores=[torch.randn(len(c),32,generator=generator).bfloat16() for c in canvases]
        for step in range(1,5):
            for masked in [False,True]:
                with self.subTest(step=step,masked=masked):
                    self.compare(scores,canvases,step,[False,True,False,True,False],masked=masked)

    def test_forced_reveal_avoids_confidence_selection(self):
        for canvases,step in [([[31]*4,[31,31]],4),([[31],[7,31]],1)]:
            scores=[torch.arange(len(c)*32,dtype=torch.float32).view(len(c),32) for c in canvases]
            with patch.object(torch.Tensor,'topk',side_effect=AssertionError('Forced reveal needs no ranking')):
                result=self.batch(scores,canvases,step,greedy=[True]*2,
                                  generators=[None]*2,mask_id=31)
            self.assertEqual(result,[([i for i,t in enumerate(c) if t==31],[30]*c.count(31)) for c in canvases])

    def test_native_block_audit_eos_budget_and_committed_kv(self):
        source=Path(__file__).parents[1]/'src/opd/backends/vllm_ascend/runner.py'
        tree=ast.parse(source.read_text(encoding='utf8'))
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='OPDNPUModelRunner')
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_denoise_actions')
        namespace={'reveal_batch':self.batch}
        exec(compile(ast.Module(body=[method],type_ignores=[]),str(source),'exec'),namespace)
        calls=[]
        def forward(canvases,starts,pages,*,logits=True,**kwargs):
            calls.append((canvases,starts,logits))
            if not logits:return None
            scores=[]
            for index,(canvas,start) in enumerate(zip(canvases,starts,strict=True)):
                values=torch.full((len(canvas),151672),-100.)
                values[:,151645 if start==10 else 12]=0.
                if start==20:values[:,13]=0.  # Four denoising steps required.
                selected=kwargs.get('logit_positions')
                scores.append(values[selected[index]] if selected is not None else values)
            return scores
        states={};actions=[]
        for request,start,count,budget in [('eos',10,4,8),('commit',20,4,8),('budget',30,2,2)]:
            states[request]={'generator':torch.Generator().manual_seed(1),'audit':{
                'raw_tokens':[],'first_reveal':[],'first_block_trace':[]}}
            actions.append(dict(request_id=request,start=start,count=count,max_new_tokens=budget,
                                pages=[1],greedy=True,seed=1,options={}))
        runner=SimpleNamespace(opd_runner=SimpleNamespace(_forward=forward),opd_states=states)
        generated=namespace['_denoise_actions'](runner,actions)
        self.assertEqual(generated,[[151645]*4,[12]*4,[12]*2])
        self.assertEqual(states['eos']['audit']['finish_reason'],'eos')
        self.assertEqual(states['budget']['audit']['finish_reason'],'length')
        self.assertFalse(states['commit']['audit']['finished'])
        self.assertEqual(sorted(states['commit']['audit']['first_reveal']),[1,2,3,4])
        self.assertEqual(states['commit']['pending_commit'], {'tokens':[12]*4,'start':20,'pages':[1]})
        self.assertEqual([len(c[0]) for c in calls],[3,1,1,1])

    def test_deferred_commit_fuses_next_block_and_preserves_audit_rng_and_final_tail(self):
        method=GenerationInputTests.method('runner.py','OPDNPUModelRunner','_denoise_actions',
                                          {'reveal_batch':self.batch})
        def make(separate_commit):
            calls=[]
            def forward(canvases,starts,pages,*,logits=True,logit_positions=None,**kwargs):
                calls.append((canvases,starts,pages,logits,logit_positions))
                if not logits:return None
                result=[]
                for j,canvas in enumerate(canvases):
                    # Nontrivial sampling needs all four reveal steps. The
                    # source logits depend only on that request's input row.
                    values=torch.full((len(canvas),151672),-100.)
                    values[:,12]=0.;values[:,13]=0.
                    result.append(values[logit_positions[j]] if logit_positions is not None else values)
                return result
            states={'r':{'generator':torch.Generator().manual_seed(23),'audit':{
                'raw_tokens':[],'first_reveal':[],'first_block_trace':[]}}}
            runner=SimpleNamespace(opd_runner=SimpleNamespace(_forward=forward,graph_counts={'fused_commit_blocks':0}),
                                   opd_states=states)
            generated=[]
            for start,count in [(5,4),(9,4),(13,2)]:
                action=dict(request_id='r',start=start,count=count,max_new_tokens=10,pages=[7,2,8,9],
                            greedy=False,seed=23,options={})
                generated+=method(runner,[action])[0]
                if separate_commit and 'pending_commit' in states['r']:
                    previous = states['r'].pop('pending_commit')
                    forward([previous['tokens']], [previous['start']], [previous['pages']], logits=False)
            return generated,runner,calls
        expected,reference,original=make(True);actual,runner,packed=make(False)
        self.assertEqual(actual,expected)
        for name in ['raw_tokens','first_reveal','first_block_trace','finish_reason','finished']:
            self.assertEqual(runner.opd_states['r']['audit'][name],reference.opd_states['r']['audit'][name])
        self.assertTrue(torch.equal(runner.opd_states['r']['generator'].get_state(),
                                    reference.opd_states['r']['generator'].get_state()))
        self.assertNotIn('pending_commit',runner.opd_states['r'])
        self.assertEqual(runner.opd_runner.graph_counts['fused_commit_blocks'],2)
        self.assertEqual(len(original)-len(packed),2)
        fused=[c for c in packed if len(c[0])==2]
        self.assertEqual([c[1] for c in fused],[[5,9],[9,13]])
        self.assertTrue(all(c[4][0]==[] for c in fused))
        self.assertTrue(all(c[2][0]==c[2][1] for c in fused))

    def test_deferred_commit_rejects_changed_position_or_pages_before_forward(self):
        method=GenerationInputTests.method('runner.py','OPDNPUModelRunner','_denoise_actions',
                                          {'reveal_batch':self.batch})
        for start,pages in [(10,[7,2]),(9,[7,3])]:
            state={'pending_commit':{'tokens':[12]*4,'start':5,'pages':[7,2]}}
            runner=SimpleNamespace(opd_states={'r':state})  # No forward endpoint is needed on rejection.
            action=dict(request_id='r',start=start,count=4,pages=pages,options={})
            with self.assertRaisesRegex(RuntimeError,'position/pages'):method(runner,[action])


@unittest.skipUnless(torch is not None,'CPU Torch required')
class GenerationInputTests(unittest.TestCase):
    @staticmethod
    def method(file,cls,name,namespace):
        source=Path(__file__).parents[1]/'src/opd/backends/vllm_ascend'/file
        tree=ast.parse(source.read_text(encoding='utf8'))
        owner=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls)
        node=next(n for n in owner.body if isinstance(n,ast.FunctionDef) and n.name==name)
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),namespace)
        return namespace[name]

    def make_runner(self):
        seen={}
        @contextmanager
        def forward_context(metadata,*args,**kwargs):
            seen['metadata']=metadata;yield
        class Model(torch.nn.Module):
            def forward(self,input_ids,positions):
                seen['ids']=input_ids.clone();seen['rope']=positions.clone()
                return torch.stack([input_ids.float(),positions.float()],dim=1)
            def compute_logits(self,hidden):seen['projected_rows']=len(hidden);return hidden
        forward=self.method('diffusion.py','BlockDiffusionRunner','_forward',dict(torch=torch,math=math,
            AscendMetadata=SimpleNamespace,AscendAttentionState=SimpleNamespace(ChunkedPrefill='prefill'),
            set_current_vllm_config=lambda *a:nullcontext(),
            set_ascend_forward_context=forward_context))
        runner=SimpleNamespace(device='cpu',paged_block_size=4,attention={'layer0':None,'layer1':None},
                               model=Model(),config=None)
        return forward,runner,seen

    def test_packed_inputs_keep_distinct_pages_positions_tail_and_padding(self):
        forward,runner,seen=self.make_runner()
        with patch.object(torch,'tensor',wraps=torch.tensor) as copies:
            result=forward(runner,[[11,12,13,14],[21,22]],[3,9],[[7,3,9],[4,8,2,5]])
        self.assertEqual(copies.call_count,2)
        metadata=seen['metadata']['layer0'];self.assertIs(metadata,seen['metadata']['layer1'])
        self.assertEqual(seen['ids'].tolist(),[11,12,13,14,21,22])
        self.assertEqual(seen['rope'].tolist(),[3,4,5,6,9,10])
        self.assertEqual(metadata.seq_lens.tolist(),[7,11])
        self.assertEqual(metadata.query_start_loc.tolist(),[0,4,6])
        self.assertEqual(metadata.slot_mapping.tolist(),[31,12,13,14,9,10])
        self.assertEqual(metadata.block_tables.tolist(),[[7,3,9,0],[4,8,2,5]])
        self.assertEqual([len(x) for x in result],[4,2])
        for name in ['seq_lens','query_start_loc','slot_mapping','block_tables']:
            tensor=getattr(metadata,name);self.assertEqual(tensor.dtype,torch.int32);self.assertTrue(tensor.is_contiguous())
        self.assertEqual(seen['ids'].dtype,torch.int64);self.assertEqual(seen['rope'].dtype,torch.int64)
        # Reassigned physical pages must take effect even when positions match.
        self.assertIsNone(forward(runner,[[31,32]],[9],[[1,6,8]],logits=False))
        self.assertEqual(seen['metadata']['layer0'].slot_mapping.tolist(),[33,34])
        self.assertEqual(metadata.slot_mapping.tolist(),[31,12,13,14,9,10])

    def test_prefill_visibility_respects_unaligned_response_boundary(self):
        forward,runner,seen=self.make_runner()
        forward(runner,[[1]*7],[0],[[4,7]],prefill=True,logits=False,recompute_prompt_length=5)
        metadata=seen['metadata']['layer0'];mask=metadata.attn_mask
        self.assertEqual(tuple(mask.shape),(7,7));self.assertEqual(mask.dtype,torch.bool)
        self.assertTrue(mask[0,4]);self.assertTrue(mask[4,5]);self.assertFalse(mask[4,3])
        self.assertFalse(mask[5,6]);self.assertFalse(mask[6,5]);self.assertFalse(mask[6,0])
        with self.assertRaisesRegex(ValueError,'same block-aligned'):
            forward(runner,[[1],[2]],[0,4],[[4],[4,7]],prefill=True)

    def test_selected_logits_keep_full_attention_and_only_project_requested_rows(self):
        forward,runner,seen=self.make_runner()
        args=([[11,12,13,14],[21,22]],[3,9],[[7,3,9],[4,8,2,5]])
        full=forward(runner,*args)
        self.assertEqual(seen['projected_rows'],6)
        selected=forward(runner,*args,logit_positions=[[1,3],[0]])
        self.assertEqual(seen['projected_rows'],3)
        self.assertEqual(seen['ids'].tolist(),[11,12,13,14,21,22])
        self.assertEqual(seen['metadata']['layer0'].actual_seq_lengths_q,[4,6])
        torch.testing.assert_close(selected[0],full[0][[1,3]])
        torch.testing.assert_close(selected[1],full[1][[0]])
        selected=forward(runner,*args,logit_positions=[[],[0]])
        self.assertEqual([len(x) for x in selected],[0,1]);self.assertEqual(seen['projected_rows'],1)
        for invalid in [[[1,1],[0]],[[4],[0]],[[],[]],[[1]]]:
            with self.assertRaisesRegex(ValueError,'logit positions'):forward(runner,*args,logit_positions=invalid)

    def test_fused_adjacent_blocks_match_sequential_multilayer_paged_kv(self):
        def make():
            forward,runner,seen=self.make_runner()
            class PagedModel(torch.nn.Module):
                def __init__(self):
                    super().__init__();rng=torch.Generator().manual_seed(91)
                    self.embedding=torch.randn(32,6,generator=rng,dtype=torch.float64)
                    self.weights=[torch.randn(3,6,6,generator=rng,dtype=torch.float64)/3 for _ in range(3)]
                    self.caches=[(torch.zeros(48,6,dtype=torch.float64),torch.zeros(48,6,dtype=torch.float64)) for _ in self.weights]
                def forward(self,input_ids,positions):
                    meta=seen['metadata']['layer0'];hidden=self.embedding[input_ids]+positions[:,None]*0.01
                    for weight,(keys,values) in zip(self.weights,self.caches,strict=True):
                        q,k,v=[hidden@matrix for matrix in weight]
                        # Mirrors the native ordering: write every disjoint
                        # slot for this layer, then read each row's own prefix.
                        keys[meta.slot_mapping.long()]=k;values[meta.slot_mapping.long()]=v
                        outputs=[];begin=0
                        for i,(end,length) in enumerate(zip(meta.actual_seq_lengths_q,meta.seq_lens_list,strict=True)):
                            logical=torch.arange(length);physical=meta.block_tables[i,logical//4].long()*4+logical%4
                            scores=q[begin:end]@keys[physical].T/math.sqrt(6)
                            if meta.attn_mask is not None:scores.masked_fill_(meta.attn_mask[:end-begin,:length],-torch.inf)
                            outputs.append(scores.softmax(-1)@values[physical]);begin=end
                        hidden=hidden+torch.cat(outputs).tanh()
                    return hidden
                def compute_logits(self,hidden):return hidden@self.embedding.T
            runner.model=PagedModel();return forward,runner
        for tail in [2,4]:
            forward,sequential=make();fused_forward,fused=make()
            pages=[3,8,1,5];other=[6,0,9,2]
            for call,runner in [(forward,sequential),(fused_forward,fused)]:
                call(runner,[[1,2,3,4,5],[6,7,8,9,10]],[0,0],[pages,other],prefill=True,logits=False)
            previous=[[11,12,13,14],[15,16,17,18]];current=[[31]*tail,[31]*4]
            forward(sequential,previous,[5,5],[pages,other],logits=False)
            expected=forward(sequential,current,[9,9],[pages,other])
            actual=fused_forward(fused,previous+current,[5,5,9,9],[pages,other,pages,other],
                           logit_positions=[[],[],list(range(tail)),list(range(4))])[2:]
            for a,b in zip(actual,expected,strict=True):torch.testing.assert_close(a,b,rtol=1e-12,atol=1e-12)
            for a,b in zip(fused.model.caches,sequential.model.caches,strict=True):
                for x,y in zip(a,b,strict=True):torch.testing.assert_close(x,y,rtol=1e-12,atol=1e-12)

    def test_dtype_hooks_remove_after_first_execution_and_rearm_without_duplicates(self):
        def tensors(value):
            if isinstance(value,torch.Tensor):yield value
            elif isinstance(value,(tuple,list)):
                for item in value:yield from tensors(item)
        arm=self.method('worker.py','OPDWorkerExtension','_arm_compute_observation',
                        dict(torch=torch,Counter=Counter,_tensors=tensors))
        model=torch.nn.Sequential(torch.nn.Identity(),torch.nn.Identity())
        for module in model:module.quant_method=object()
        worker=SimpleNamespace();arm(worker,model);arm(worker,model)
        self.assertTrue(all(len(module._forward_hooks)==1 for module in model))
        value=torch.ones(3,dtype=torch.bfloat16);model(value)
        self.assertEqual(worker._opd_activation_observed,2);self.assertEqual(worker._opd_activation_handles,{})
        first=dict(worker._opd_activation_inputs);model(value)
        self.assertEqual(dict(worker._opd_activation_inputs),first)
        arm(worker,model);self.assertEqual(worker._opd_activation_observed,0)
        with self.assertRaisesRegex(RuntimeError,'BF16'):model(value.float())
        arm(worker,model);model(value)
        self.assertEqual(worker._opd_activation_observed,2)
        self.assertEqual(dict(worker._opd_activation_outputs),{'torch.bfloat16':2})


@unittest.skipUnless(torch is not None,'CPU Torch required')
class GenerationGraphTests(unittest.TestCase):
    def make_runner(self):
        seen={};npu=SimpleNamespace(capturing=None,synchronize=lambda:None,records=2,sparse_mode=0)
        class Event:
            def __init__(self):self.ready=False
            def record(self,stream):self.ready=True
        class Graph:
            def __init__(self):
                self.graph_dispatch_mode=SimpleNamespace(graph_dispatch_records=[],update_stream=object())
                self.reset_called=False;self.update_calls=0
            def update(self,values):
                if len(values)!=1:raise AssertionError('Expected all-layer metadata broadcast')
                self.lengths=list(values[0]['actual_seq_lengths_kv'])
                self.query_ends=list(values[0]['actual_seq_lengths'])
                self.update_calls+=1
                for r in self.graph_dispatch_mode.graph_dispatch_records:r.event.record(self.graph_dispatch_mode.update_stream)
            def replay(self):
                for r in self.graph_dispatch_mode.graph_dispatch_records:
                    if not r.event.ready:raise AssertionError('Replay would wait forever after its prior event reset')
                    r.event.ready=False
                self.output.copy_(self.kernel(self.lengths))
            def reset(self):self.reset_called=True
        @contextmanager
        def capture(graph,*,auto_dispatch_capture):
            self.assertTrue(auto_dispatch_capture);npu.capturing=graph
            try:yield
            finally:npu.capturing=None
        @contextmanager
        def forward_context(metadata,*args,**kwargs):
            seen['metadata']=metadata;yield
        npu.NPUGraph=Graph;npu.graph=capture;npu.stream=lambda stream:nullcontext()
        attention={name:SimpleNamespace(use_direct_call=False,kv_cache=[[torch.zeros(512),torch.zeros(512)]])
                   for name in ['layer0','layer1']}
        class Model(torch.nn.Module):
            def __init__(self):super().__init__();self.weight=torch.nn.Parameter(torch.tensor(1.))
            def forward(self,input_ids,positions):
                metadata=seen['metadata']['layer0']
                # The fake graph retains tensor storage like a device graph;
                # only update() supplies new host-side FIA lengths on replay.
                def kernel(lengths):
                    lens=torch.repeat_interleave(torch.tensor(lengths),4)
                    pages=metadata.block_tables.sum(1).repeat_interleave(4)
                    value=(input_ids+positions*2+metadata.slot_mapping*3+pages*5+lens*7)*self.weight
                    attention['layer0'].kv_cache[0][0].index_copy_(0,metadata.slot_mapping.long(),value)
                    return value[:,None]
                output=kernel(metadata.seq_lens_list)
                if npu.capturing:
                    if not all(x.use_direct_call for x in attention.values()):raise AssertionError('Opaque FIA capture')
                    graph=npu.capturing;graph.output=output;graph.kernel=kernel
                    graph.graph_dispatch_mode.graph_dispatch_records=[
                        SimpleNamespace(kwargs={'sparse_mode':npu.sparse_mode,'atten_mask':None},event=Event())
                        for _ in range(npu.records)]
                return output
            def compute_logits(self,hidden):return hidden
        model=Model()
        source=Path(__file__).parents[1]/'src/opd/backends/vllm_ascend/diffusion.py'
        cls=next(n for n in ast.parse(source.read_text(encoding='utf8')).body
                 if isinstance(n,ast.ClassDef) and n.name=='BlockDiffusionRunner')
        namespace=dict(torch=torch,math=math,AscendMetadata=SimpleNamespace,
                       AscendAttentionState=SimpleNamespace(ChunkedPrefill='prefill'),
                       set_current_vllm_config=lambda *a:nullcontext(),
                       set_ascend_forward_context=forward_context)
        exec(compile(ast.Module(body=[cls],type_ignores=[]),str(source),'exec'),namespace)
        runner=namespace['BlockDiffusionRunner'].__new__(namespace['BlockDiffusionRunner'])
        runner.runner=SimpleNamespace(_opd_weight_version='A')
        runner.model=model;runner.device='cpu';runner.paged_block_size=4;runner.attention=attention
        runner.config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=32),
                                      scheduler_config=SimpleNamespace(max_num_seqs=8))
        runner.graphs={};runner.graph_version=None;runner.graph_addresses=None;runner.graph_observed=False
        runner.graph_counts={'captures':0,'replays':0,'invalidations':0,'metadata_updates':0,'metadata_reuses':0,'fused_commit_blocks':0}
        worker=SimpleNamespace(_opd_forward_counts={},_opd_forward_stack=[])
        source=source.with_name('worker.py');tree=ast.parse(source.read_text(encoding='utf8'))
        hooks=[next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name)
               for name in ['before_forward','after_forward']]
        ns={'self':worker,'Counter':Counter}
        exec(compile(ast.Module(body=hooks,type_ignores=[]),str(source),'exec'),ns)
        model.register_forward_pre_hook(ns['before_forward'],with_kwargs=True)
        model.register_forward_hook(ns['after_forward'],with_kwargs=True,always_call=True)
        model._opd_graph_hooks=(ns['before_forward'],ns['after_forward'])
        return runner,npu,seen,worker

    def test_replay_updates_tokens_positions_pages_lengths_and_preserves_logical_counts(self):
        r,npu,_,worker=self.make_runner();reference,_,_,_=self.make_runner()
        with patch.object(torch,'npu',npu,create=True):
            cases=[([[11]*4,[21]*4],[3,8],[[7,3,9],[4,8,2]]),
                   ([[12]*4,[22]*4],[7,12],[[7,3,9,2],[4,8,2,5]]),
                   ([[13]*4,[23]*4],[11,16],[[7,3,9,2],[4,8,2,5,6]]),
                   ([[14]*4],[5],[[6,2,1]]),([[15]*4],[9],[[6,2,1,8]])]
            for tokens,starts,pages in cases:
                actual=r._forward(tokens,starts,pages,metric_scope='native_diffusion')
                expected=reference._forward(tokens,starts,pages)
                for a,b in zip(actual,expected,strict=True):torch.testing.assert_close(a,b)
                torch.testing.assert_close(r.attention['layer0'].kv_cache[0][0],reference.attention['layer0'].kv_cache[0][0])
            self.assertEqual(r.graph_counts,{'captures':2,'replays':4,'invalidations':0,'metadata_updates':4,'metadata_reuses':0,'fused_commit_blocks':0})
            self.assertEqual(r.graphs[2]['graph'].lengths,[15,20])
            self.assertEqual(r.graphs[2]['graph'].query_ends,[4,8])
            self.assertEqual(r.graphs[1]['graph'].lengths,[13])
            counts=worker._opd_forward_counts
            self.assertEqual(counts['native_diffusion/denoise']['model_forward_calls'],5)
            self.assertEqual(counts['native_diffusion/denoise']['request_forward_passes'],8)
            self.assertEqual(counts['native_diffusion/graph_capture']['model_forward_calls'],2)
            self.assertTrue(all(not x.use_direct_call for x in r.attention.values()))

    def test_unchanged_lengths_reuse_tasks_but_resignal_events_and_observe_new_inputs(self):
        r,npu,_,_=self.make_runner();reference,_,_,_=self.make_runner()
        with patch.object(torch,'npu',npu,create=True):
            cases=[([[11]*4],[3],[[7,3,9]]),([[12]*4],[3],[[7,3,9]]),
                   ([[13]*4],[3],[[7,5,9]]),([[14]*4],[3],[[7,5,9]]),
                   ([[15]*4],[7],[[7,5,9]])]
            for tokens,starts,pages in cases:
                actual=r._forward(tokens,starts,pages,metric_scope='native_diffusion',logit_positions=[[1,3]])
                expected=reference._forward(tokens,starts,pages)
                torch.testing.assert_close(actual[0],expected[0][[1,3]])
                torch.testing.assert_close(r.attention['layer0'].kv_cache[0][0],reference.attention['layer0'].kv_cache[0][0])
            self.assertEqual(r.graphs[1]['graph'].update_calls,2)
            self.assertEqual(r.graph_counts['metadata_updates'],2)
            self.assertEqual(r.graph_counts['metadata_reuses'],2)
            self.assertEqual(r.graph_counts['replays'],4)

    def test_fused_query_rows_share_pages_but_keep_lengths_slots_and_graph_replay_separate(self):
        r,npu,_,_=self.make_runner();reference,_,_,_=self.make_runner()
        r.config.scheduler_config.max_num_seqs=1
        pages=[7,3,9,2,5]
        with patch.object(torch,'npu',npu,create=True):
            r._forward([[11]*4],[5],[pages],metric_scope='native_diffusion')
            for offset in [5,9]:
                args=([[12]*4,[31]*4],[offset,offset+4],[pages,pages])
                actual=r._forward(*args,metric_scope='native_diffusion',logit_positions=[[],[0,1,2,3]])
                expected=reference._forward(*args,logit_positions=[[],[0,1,2,3]])
                self.assertEqual([len(x) for x in actual],[0,4])
                torch.testing.assert_close(actual[1],expected[1])
                slots=r.graphs[2]['metadata'].slot_mapping
                self.assertEqual(len(set(slots.tolist())),8)
            self.assertEqual(r.graph_counts['captures'],1);self.assertEqual(r.graph_counts['replays'],2)
            self.assertEqual(r.graphs[2]['graph'].lengths,[13,17])
            self.assertEqual(r.graphs[2]['graph'].query_ends,[4,8])

    def test_inplace_weight_change_reuses_graph_but_reallocated_parameter_invalidates_it(self):
        r,npu,_,worker=self.make_runner();args=([[11]*4],[3],[[7,3,9]])
        with patch.object(torch,'npu',npu,create=True):
            before=r._forward(*args,metric_scope='native_diffusion')[0].clone()
            r._forward(*args,metric_scope='native_diffusion');graph=r.graphs[1]['graph']
            with torch.no_grad():r.model.weight.fill_(2.)
            r.runner._opd_weight_version='B'
            r._forward(*args,metric_scope='native_diffusion')  # Eager dtype observation for new weights.
            after=r._forward(*args,metric_scope='native_diffusion')[0]
            torch.testing.assert_close(after,before*2)
            self.assertIs(r.graphs[1]['graph'],graph);self.assertEqual(r.graph_counts['captures'],1)
            r.model.weight=torch.nn.Parameter(torch.tensor(3.));r.runner._opd_weight_version='C'
            r._forward(*args,metric_scope='native_diffusion')
            self.assertTrue(graph.reset_called);self.assertEqual(r.graph_counts['invalidations'],1)
            self.assertNotIn('graph',r.graphs[1])
            torch.testing.assert_close(r._forward(*args,metric_scope='native_diffusion')[0],before*3)
            self.assertEqual(worker._opd_forward_counts['native_diffusion/denoise']['model_forward_calls'],6)

    def test_missing_attention_or_causal_capture_fails_and_restores_layer_dispatch(self):
        for records,sparse in [(1,0),(2,3)]:
            r,npu,_,_=self.make_runner();npu.records=records;npu.sparse_mode=sparse
            with patch.object(torch,'npu',npu,create=True):
                r._forward([[1]*4],[3],[[1,2]],metric_scope='native_diffusion')
                with self.assertRaisesRegex(RuntimeError,'every noncausal'):
                    r._forward([[1]*4],[3],[[1,2]],metric_scope='native_diffusion')
            self.assertTrue(all(not x.use_direct_call for x in r.attention.values()))


if __name__=='__main__':unittest.main()
