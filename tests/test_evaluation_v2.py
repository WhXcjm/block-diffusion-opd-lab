"""Protocol, split completion, and metric checks without model execution."""
import ast
import copy
import importlib.util
import json
import os
from pathlib import Path
import re
import tempfile
import unittest

from opd.evaluation.identity import decoding_options
from opd.evaluation.records import EvaluationRecords, performance_fields
from opd.evaluation.tasks import question_text, choice_result, math_result


def fixture(mode='dynamic_greedy'):
    identity={'weights':'weights','data':'data','tokenizer':'tokenizer','code':'code','backend':'backend',
              'prompt':{'prompt_version':'opdlm_v2','max_new_tokens':4096},'decoding':decoding_options(mode),
              'scorer':{'scorer_version':'opdlm_official_v1','implementation':'test'}}
    requests=[{'doc_id':i,'prompt_ids':[i+1],'generation':{'max_gen_toks':4096}} for i in range(2)]
    rows=[]
    for i in range(2):
        ar=mode=='ar_greedy';tokens=[2,151645];raw=tokens if ar else [2,151645,4,5]
        row={'doc_id':i,'identity':identity,'prompt_ids':[i+1],'token_ids':tokens,'raw_token_ids':raw,
             'output_text':'answer','generated_tokens':2,'weight_version':'weights',
             'actual_request':dict(decoding_options(mode),max_tokens=4096,top_k=0),
             'finish_reason':'eos','elapsed_seconds':i+1.,
             'forward_counts':{'ar/decode' if ar else 'native_diffusion/denoise':{
                 'model_forward_calls':1 if ar else 4,'input_token_positions':2 if ar else 16}},
             'generation_audit':{} if ar else {'first_reveal':[1,2,3,4] if mode=='static_greedy' else [1,1,2,2],
                                             'allocated_prefill_seconds':.1,'allocated_generation_seconds':.5}}
        row.update(performance_fields(row,mode));rows.append(row)
    return identity,requests,rows


class ReuseTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.identity,self.requests,self.rows=fixture()
        self.source=self.store('source',self.identity,self.requests)
        for row in self.rows:
            self.source.save_raw(row)
            self.source.save(dict(row,extracted_answer='2',valid_final_answer=True,correct=True,extraction_branch='math_verify'))
        self.source.summarize(generation_seconds=2,allocated_npu_seconds=32)

    def store(self,name,identity,requests):
        return EvaluationRecords(self.root/name,identity,requests,task='gsm8k',expected_count=2)

    def test_same_answers_and_scores_skip_after_unrelated_code_change(self):
        identity=copy.deepcopy(self.identity);identity['code']='new code'
        target=self.store('target',identity,self.requests);progress=target.import_source(self.source.root)
        self.assertEqual((progress['generation_completed'],progress['scoring_completed']),(2,2))
        before=(target.root/'raw-doc-00000.json').read_bytes();target.import_source(self.source.root)
        self.assertEqual(before,(target.root/'raw-doc-00000.json').read_bytes())
        self.assertEqual(target.summarize(generation_seconds=2,allocated_npu_seconds=32)['correct'],2)

    def test_changed_scorer_preserves_answers_only(self):
        identity=copy.deepcopy(self.identity);identity['scorer']['scorer_version']='changed'
        target=self.store('target',identity,self.requests);progress=target.import_source(self.source.root)
        self.assertEqual((progress['generation_completed'],progress['scoring_completed']),(2,0))
        self.assertEqual(target.load_raw(0)['raw_token_ids'],self.rows[0]['raw_token_ids'])
        self.assertEqual(json.loads((target.root/'generation-accounting.json').read_text())['generation_seconds'],2)

    def test_changed_prompt_weight_decode_or_budget_regenerates(self):
        for key in ['prompt','weights','decoding','budget']:
            identity=copy.deepcopy(self.identity);requests=copy.deepcopy(self.requests)
            if key=='prompt':
                for request in requests:request['prompt_ids'].append(9)
            if key=='weights':identity['weights']='different'
            if key=='decoding':identity['decoding']=decoding_options('static_greedy')
            if key=='budget':identity['decoding']['max_new_tokens']=1024;identity['prompt']['max_new_tokens']=1024
            target=self.store(key,identity,requests)
            self.assertEqual(target.import_source(self.source.root)['generation_completed'],0)

    def test_different_generation_cannot_receive_saved_score(self):
        path=self.source.root/'doc-00000.json';row=json.loads(path.read_text());row['token_ids']=[7,151645]
        path.write_text(json.dumps(row));target=self.store('target',self.identity,self.requests)
        with self.assertRaisesRegex(ValueError,'Saved score'):target.import_source(self.source.root)

    def test_partial_score_resume(self):
        target=self.store('target',self.identity,self.requests);target.save_raw(self.rows[0])
        self.assertEqual(target.progress()['generation_completed'],1)
        self.assertEqual(target.import_source(self.source.root)['scoring_completed'],2)

    def test_different_existing_generation_does_not_inherit_source_timing(self):
        target=self.store('target',self.identity,self.requests)
        raw=copy.deepcopy(self.rows[0]);raw['token_ids'][0]=9;raw['raw_token_ids'][0]=9;raw['output_text']='different'
        target.save_raw(raw);target.import_source(self.source.root)
        accounting=json.loads((target.root/'generation-accounting.json').read_text())
        self.assertIsNone(accounting['generation_seconds']);self.assertIsNone(accounting['allocated_npu_seconds'])

    def test_performance_closed_loop_two_documents_per_mode(self):
        for mode in ['ar_greedy','static_greedy','dynamic_greedy']:
            identity,requests,rows=fixture(mode);store=self.store(mode,identity,requests)
            for row in rows:
                store.save_raw(row);store.save(dict(row,extracted_answer='2',valid_final_answer=True,correct=True,
                                                   extraction_branch='math_verify'))
            summary=store.summarize(generation_seconds=2,allocated_npu_seconds=32)
            self.assertEqual(store.verify_summary(),summary)
            self.assertEqual(summary['total_generated_tokens'],4)
            self.assertEqual(summary['system_tokens_per_second'],2)
            self.assertEqual(summary['per_npu_tokens_per_second'],.125)
            self.assertEqual(summary['avg_tokens_per_step_micro'],None if mode=='ar_greedy' else 1 if mode=='static_greedy' else 2)
            self.assertEqual(summary['total_forward_calls']['total'],2 if mode=='ar_greedy' else 8)

    def test_final_comparison_requires_all_tasks_both_modes_and_same_protocol(self):
        from opd.evaluation.results import publish_comparison
        names=['mmlu','mmlu_pro','gpqa_diamond','gsm8k','math500','aime25']
        experiment={'evaluation':{'tasks':names},'task_configs':{n:{'doc_count':2,'max_new_tokens':4096} for n in names}}
        modes={}
        for mode in ['ar_greedy','static_greedy','dynamic_greedy']:
            modes[mode]={}
            for name in names:
                identity,requests,rows=fixture(mode)
                if mode=='ar_greedy':
                    identity['weights']='ar_weights'
                    for row in rows:row['weight_version']='ar_weights'
                store=EvaluationRecords(self.root/(mode+'-'+name),identity,requests,task=name,expected_count=2)
                for row in rows:
                    store.save_raw(row);store.save(dict(row,extracted_answer='2',valid_final_answer=True,correct=True,
                                                       extraction_branch='math_verify'))
                store.summarize(generation_seconds=2,allocated_npu_seconds=32);modes[mode][name]=store.root
        path=self.root/'final_summary.json'
        result=publish_comparison(path,modes,experiment,method='opdlm-top16',round_number=483)
        self.assertEqual(result['modes']['ar_greedy']['equal_weight_accuracy'],1)
        self.assertEqual(result['tasks']['gsm8k']['nfe_ratio_stat_over_dyn'],2)
        self.assertEqual(result['tasks']['gsm8k']['delta_acc_dyn_vs_stat'],0)
        self.assertEqual(result['tasks']['gsm8k']['tps_ratio_dyn_vs_ar'],1)
        incomplete=copy.deepcopy(modes);incomplete['dynamic_greedy'].pop('aime25')
        with self.assertRaises(ValueError):publish_comparison(path,incomplete,experiment,method='opdlm-top16',round_number=483)


class ProtocolTests(unittest.TestCase):
    def test_six_prompt_bodies(self):
        suffix='Please show your choice in the answer field with only the choice letter, e.g., "answer": "C".'
        for name in ['mmlu','mmlu_pro','gpqa_diamond']:
            doc={'question':'Q','choices':['one','two','three','four']}
            prefix='Question: Q\n\nChoices:\n' if name=='gpqa_diamond' else 'Q\n'
            self.assertEqual(question_text(name,doc),prefix+'A. one\nB. two\nC. three\nD. four\n'+suffix)
        for name in ['gsm8k','math500','aime25']:
            self.assertEqual(question_text(name,{'question':'Q'}),'Q\nPlease reason step by step, and put your final answer within \\boxed{}.')

    def test_extraction_branch_priority(self):
        cases=[(r'\boxed{B} "answer": "C"','B','boxed'),('"answer": "A"; "answer": "C"','C','answer_kv'),
               ('The answer is option D','D','answer_is'),('A then C','C','bare_letter'),('', '[invalid]','invalid'),
               ('answer: completely unrelated','C','answer_kv'),(r'\boxed{\textbf{b}}','B','boxed')]
        for text,answer,branch in cases:
            actual=choice_result(text,{'choices':list('ABCD'),'gold':answer})
            self.assertEqual((actual['extracted_answer'],actual['extraction_branch']),(answer,branch))

    def test_exact_pinned_official_extractors(self):
        if not os.environ.get('OPD_OFFICIAL_REWARD'):
            self.skipTest('Set OPD_OFFICIAL_REWARD to the pinned extractor source')
        path = Path(os.environ['OPD_OFFICIAL_REWARD'])
        names={'extract_mc','check_mc','extract_math','check_math'}
        functions=[n for n in ast.parse(path.read_text('utf8')).body if isinstance(n,ast.FunctionDef) and n.name in names]
        namespace={'re':re};has_math=importlib.util.find_spec('math_verify') is not None
        if has_math:
            from math_verify import parse,verify,LatexExtractionConfig,ExprExtractionConfig
            namespace.update(mv_parse=parse,mv_verify=verify,LatexExtractionConfig=LatexExtractionConfig,ExprExtractionConfig=ExprExtractionConfig)
        exec(compile(ast.Module(body=functions,type_ignores=[]),str(path),'exec'),namespace)
        samples=['',r'\boxed{A} then \boxed{\text{b}}','"answer": "J"',r'\boxed{cat}',
                 'Answer: completely unsure','answer is choice C','A B c','word only','answer: A; answer = D',
                 r'\boxed{I} "answer": "D"','Final answer is: **(C)**','answer = "b"']
        for letters in ['ABCD','ABCDEFGHIJ']:
            for sample in samples:
                for gold in ['B','(D)']:
                    out=choice_result(sample,{'choices':list(letters),'gold':gold})
                    answer=namespace['extract_mc'](sample,letters=letters)
                    self.assertEqual(out['extracted_answer'],answer)
                    self.assertEqual(out['correct'],namespace['check_mc'](answer,{'ground_truth_answer':gold}))
        if has_math:
            for sample,gold in [('',0),(r'\boxed{2}',2),('The answer is 3.',3),
                                (r'\boxed{\frac{1}{2}}','0.5'),(r'\boxed{1} and \boxed{3}',3),('never answered',7)]:
                out=math_result(sample,gold);answer=namespace['extract_math'](sample)
                self.assertEqual(out['extracted_answer'],answer)
                self.assertEqual(out['correct'],namespace['check_math'](answer,{'ground_truth_answer':gold}))

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'torch required')
    def test_static_dynamic_reveal_identical_confident_logits(self):
        import torch
        from opd.backends.vllm_ascend.sampling import reveal_batch
        scores=torch.full((4,32),-20.);scores[:,2]=20.
        def run(strategy,canvases,step=1):
            return reveal_batch([scores[:len(c)] for c in canvases],canvases,step,
                greedy=[True]*len(canvases),generators=[None]*len(canvases),mask_id=31,remasking_strategy=strategy)
        self.assertEqual(len(run('low_confidence_static',[[31]*4])[0][0]),1)
        self.assertEqual(len(run('low_confidence_dynamic',[[31]*4])[0][0]),4)
        self.assertEqual(len(run('low_confidence_static',[[31]*3],4)[0][0]),3)

    @unittest.skipUnless(os.environ.get('OPD_TEST_FROZEN_ASSETS') == '1', 'Frozen task assets required')
    def test_all_frozen_prompts_fit_and_six_decoded_examples(self):
        from transformers import AutoTokenizer
        from opd.config import load
        from opd.evaluation.tasks import benchmark_task
        config=load(Path(__file__).parents[1]/'configs/experiment.yaml');root=Path(config['project_root'])
        tokenizer=AutoTokenizer.from_pretrained(root/config['training']['initialization'],local_files_only=True)
        result={}
        for name in config['evaluation']['tasks']:
            _,requests,_=benchmark_task(name,root/'code/lm-eval-harness',root/'assets/data',tokenizer,config)
            decoded=tokenizer.decode(requests[0]['prompt_ids'],skip_special_tokens=False)
            self.assertTrue(decoded.endswith('<think>\n\n</think>\n\n'),repr(decoded[-80:]))
            if name in ['mmlu','mmlu_pro','gpqa_diamond']:
                self.assertIn('"answer": "C"',decoded);self.assertNotIn('\\boxed{}',decoded)
            else:self.assertIn('\\boxed{}',decoded)
            maximum=max(len(x['prompt_ids']) for x in requests)
            self.assertLessEqual(maximum+4096,8192)
            result[name]={'count':len(requests),'max_prompt_tokens':maximum,'decoded_first_prompt':decoded}
        self.assertEqual(sum(x['count'] for x in result.values()),28121)


class BatchContinuationTests(unittest.TestCase):
    def test_existing_queue_skips_completed_opdlm_and_runs_remaining_methods(self):
        from opd.config import load
        from opd.queue import experiment_queue_plan
        from opd.experiment_queue import ExperimentQueue
        config=load(Path(__file__).parents[1]/'configs/experiment.yaml')
        plan=experiment_queue_plan(config)
        self.assertEqual(len(plan['tasks']), 56)
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'queue.json';queue=ExperimentQueue(path,plan,{'run':'formal'})
            for _ in range(11):
                task=queue.next_task();queue.begin(task['task_id'])
                queue.finish(task['task_id'],{'task_id':task['task_id'],'passed':True})
            queue=ExperimentQueue(path,plan,{'run':'formal'},resume=True)
            self.assertEqual(queue.next_task()['task_id'],'dopd-top16-through-r0050')
            remaining=[row['spec'] for row in queue.state['tasks'] if row['state']=='pending']
            for method in config['methods'][1:]:
                rows=[row for row in remaining if row.get('method')==method]
                self.assertEqual([row['through_round'] for row in rows],list(range(50,451,50))+[483])
                self.assertTrue(all(row['evaluation_tasks']==['gsm8k'] for row in rows[:-1]))
                self.assertEqual(rows[-1]['evaluation_tasks'],config['evaluation']['tasks'])
            self.assertFalse(any(row.get('method')=='opdlm-top16' for row in remaining))

    def test_batch_handoff_reuses_formal_entry_and_rejects_other_root(self):
        source=Path(__file__).parents[1]/'scripts/run_experiment.py'
        functions=[node for node in ast.parse(source.read_text()).body
                   if isinstance(node,ast.FunctionDef) and node.name in ['owned_run','continuation_arguments']]
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);(root/'runs').mkdir()
            namespace={'Path':Path,'ROOT':root,'re':re}
            exec(compile(ast.Module(body=functions,type_ignores=[]),str(source),'exec'),namespace)
            options={key:str(root/key) for key in ['continue_from','previous_acceptance_file','acceptance_file',
                                                  'acceptance_root','reuse_ar_gsm8k']}
            batch={'source_run':str(root/'runs/formal'),'continue_training':options}
            args=namespace['continuation_arguments'](batch,root/'release')
            self.assertEqual(args[:4],['train','--resume','--run-id','formal'])
            self.assertIn('--continue-from',args);self.assertNotIn('--acceptance-probe',args)
            self.assertIsNone(namespace['continuation_arguments']({},root/'release'))
            batch['source_run']=str(root/'other/formal')
            with self.assertRaises(ValueError):namespace['continuation_arguments'](batch,root/'release')

    def test_completed_binding_rejects_partial_or_mismatched_modes(self):
        from opd.application import reevaluation_results
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);formal=root/'runs/formal';batch=root/'runs/batch'
            formal.mkdir(parents=True);batch.mkdir()
            (formal/'reevaluation.json').write_text(json.dumps({'result_root':str(batch)}))
            rows=[]
            for mode in ['ar_greedy','static_greedy','dynamic_greedy']:
                selection = {'method':'original-ar','round':0} if mode == 'ar_greedy' else {'method':'visopd','round':483}
                task={'task_id':mode,'decoding_mode':mode,'weight_selection':selection}
                rows.append({'state':'completed','spec':task,'result':{'value':dict(task,passed=True)}})
            state={'state':'completed','tasks':rows};path=batch/'submission.json'
            path.write_text(json.dumps(state));config={'project_root':str(root), 'methods':['visopd'], 'training':{'final_round':483}}
            self.assertEqual(set(reevaluation_results(formal,config)),set(row['spec']['decoding_mode'] for row in rows))
            state['tasks'][1]['state']='paused';path.write_text(json.dumps(state))
            with self.assertRaisesRegex(ValueError,'incomplete'):reevaluation_results(formal,config)
            state['tasks'][1]['state']='completed';state['tasks'][1]['result']['value']['weight_selection']={'id':'wrong'}
            path.write_text(json.dumps(state))
            with self.assertRaisesRegex(ValueError,'differs'):reevaluation_results(formal,config)


if __name__=='__main__':unittest.main()
