"""CPU replay of the actual trainer's completed-evaluation return path."""
import ast
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest

from opd.checkpoint import atomic_text
from opd.config import fingerprint
from opd.data import file_sha256
from opd.evaluation.records import EvaluationRecords, IDENTITY_KEYS
from opd.metrics import append_event, export_metrics


def trainer_methods():
    source=Path(__file__).parents[1]/'src/opd/trainer.py'
    tree=ast.parse(source.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='OPDTrainer')
    methods=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in ['evaluate_published','_publish_evaluation_metric']]
    namespace={'Path':Path,'json':json,'fingerprint':fingerprint,'file_sha256':file_sha256,
               'EvaluationRecords':EvaluationRecords,'time':time,'datetime':datetime,'timezone':timezone,
               'atomic_text':atomic_text,'write_json':lambda p,v:atomic_text(p,json.dumps(v)+'\n'),
               'InferenceWorker':object,'may_retry':lambda *args:False}
    exec(compile(ast.Module(body=methods,type_ignores=[]),str(source),'exec'),namespace)
    return namespace


def interrupted_fixture(directory, interruption=None):
    from test_evaluation_v2 import fixture
    from opd.evaluation.identity import result_directory
    root=Path(directory);(root/'env').mkdir(exist_ok=True)
    (root/'env/versions.lock.json').write_text(json.dumps({'repositories':{},'runtime_processes':{}}))
    identity,requests,rows=fixture();result=result_directory(root,'gsm8k','checkpoint','dynamic_greedy')
    store=EvaluationRecords(result,identity,requests,task='gsm8k',expected_count=1319,diagnostic=True,
                            resume=(result/'manifest.json').exists())
    methods=trainer_methods();generated=[]
    driver=SimpleNamespace(root=root,run_id='timing-fixture',method='opdlm-top16',completed_updates=0,
        initial={'root':'fixture'},runtime_manifest={'source_files':{},'image':'fixture'},
        experiment={'project_root':str(root),'task_configs':{'gsm8k':{'doc_count':1319,'max_new_tokens':4096}},
                    'evaluation':{'retries':0},'training':{'initialization':'fixture'}},
        report={'phases':[]},phase_group=None,phase_pool=None,resource_release_failed=False)
    def evaluate(*args):
        for row in rows:
            if store.load_raw(row['doc_id']) is not None:continue
            store.save_raw(row);generated.append(row['doc_id'])
            if interruption=='hard_exit':os._exit(31)
            if interruption=='rpc':raise RuntimeError('RPC failed after saving a partial answer')
        return [{'questions':[{'doc_id':r['doc_id']} for r in rows]}]
    group=SimpleNamespace(initialize_engine=lambda *args:[{'assigned_npu':i} for i in range(16)],evaluate_questions=evaluate)
    def acquire(*args,**kwargs):driver.phase_group=group;return group
    def release(*args,**kwargs):
        driver.phase_group=None;driver.report['phases'].append({'allocated_npu_seconds':32.0})
    def harness(operation,request):
        if operation=='prepare':return {'identity':identity,'requests':requests,'response_file':'fixture.json'}
        if interruption=='scoring':raise RuntimeError('Scoring failed after committed generation timing')
        for r in requests:
            raw=store.load_raw(r['doc_id'])
            store.save(dict(raw,extracted_answer='2',valid_final_answer=True,correct=True,extraction_branch='math_verify'))
        return {'summary':store.summarize(generation_seconds=request['generation_seconds'],
                                         allocated_npu_seconds=request['allocated_npu_seconds']),'scoring_seconds':.1}
    driver._acquire=acquire;driver._release=release;driver._harness=harness;driver._state=lambda *args:None
    driver._emit_metric=lambda event:append_event(root/'metrics.jsonl',event)
    driver._publish_evaluation_metric=lambda task:methods['_publish_evaluation_metric'](driver,task)
    def run():return methods['evaluate_published'](driver,{'root':'fixture','sha256':identity['weights']},
        checkpoint_id='checkpoint',doc_ids=[0,1],resume=True,max_retries=0)
    return run,store,generated


class EvaluationCommitTests(unittest.TestCase):
    def test_partial_rpc_failure_preserves_answers_but_invalidates_total_time(self):
        with tempfile.TemporaryDirectory() as directory:
            run,store,_=interrupted_fixture(directory,'rpc')
            with self.assertRaisesRegex(RuntimeError,'RPC failed'):run()
            first=store.load_raw(0);self.assertIsNone(store.load_raw(1))
            resumed,store,generated=interrupted_fixture(directory);task=resumed();summary=task['summary']['summary']
            self.assertEqual(generated,[1]);self.assertEqual(store.load_raw(0),first)
            for key in ['generation_seconds','allocated_npu_seconds','card_hours','system_tokens_per_second','per_npu_tokens_per_second']:
                self.assertIsNone(summary[key])
            self.assertEqual(summary['doc_count'],2)

    def test_hard_exit_after_partial_answer_resumes_with_unknown_total_time(self):
        with tempfile.TemporaryDirectory() as directory:
            process=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--crash-fixture',directory],timeout=30)
            self.assertEqual(process.returncode,31)
            resumed,store,generated=interrupted_fixture(directory)
            state=json.loads((store.root/'task.json').read_text());self.assertEqual(state['state'],'running')
            self.assertIsNone(state['accounting']['generation_seconds'])
            summary=resumed()['summary']['summary'];self.assertEqual(generated,[1])
            self.assertIsNone(summary['generation_seconds']);self.assertIsNone(summary['per_npu_tokens_per_second'])

    def test_scoring_failure_preserves_committed_generation_time(self):
        with tempfile.TemporaryDirectory() as directory:
            run,store,_=interrupted_fixture(directory,'scoring')
            with self.assertRaisesRegex(RuntimeError,'Scoring failed'):run()
            accounting=json.loads((store.root/'task.json').read_text())['accounting']
            resumed,_,generated=interrupted_fixture(directory);summary=resumed()['summary']['summary']
            self.assertEqual(generated,[]);self.assertEqual(summary['generation_seconds'],accounting['generation_seconds'])
            self.assertGreater(summary['generation_seconds'],0);self.assertEqual(summary['allocated_npu_seconds'],32)

    def test_restart_after_completed_task_replays_identical_metric_without_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'logs').mkdir();(root/'env').mkdir();(root/'eval').mkdir()
            (root/'env/versions.lock.json').write_text(json.dumps({'repositories':{},'runtime_processes':{}}))
            identity={k:k+'_fixture' for k in IDENTITY_KEYS}
            requests=[{'doc_id':i,'prompt_ids':[i+1],'generation':{'max_gen_toks':4096}} for i in range(2)]
            result=root/'eval/gsm8k-dynamic_greedy-checkpoint-opdlm_v2'
            store=EvaluationRecords(result,identity,requests,task='gsm8k',expected_count=1319,diagnostic=True)
            for i in range(2):
                store.save({'doc_id':i,'identity':identity,'prompt_ids':[i+1],'token_ids':[1,151645],
                    'raw_token_ids':[1,151645],'output_text':'fixture','extracted_answer':'1','correct':bool(i),
                    'valid_final_answer':True,'generated_tokens':2,'weight_version':identity['weights'],
                    'actual_request':{'max_tokens':4096,'do_sample':False,'temperature':0.,'top_p':1.,'top_k':0,
                                      'n':1,'ignore_eos':False,'stop':None},'finish_reason':'eos','elapsed_seconds':1.})
            summary=store.summarize(generation_seconds=2,allocated_npu_seconds=32)
            event_identity={'data':identity['data'],'protocol':identity['prompt'],'scorer':identity['scorer']}
            atomic_text(result/'question-manifest.json',json.dumps({'task':'gsm8k','data':identity['data'],'doc_ids':[0,1]}))
            atomic_text(result/'score-records.jsonl',''.join(json.dumps({'doc_id':i,'correct':bool(i),
                'weight_version':identity['weights'],'identity':event_identity})+'\n' for i in range(2)))
            task_id=fingerprint({'checkpoint_id':'checkpoint','identity':identity})
            event={'event_id':'evaluation-'+task_id,'run_id':'replay','kind':'evaluation','status':'completed',
                'method':'sft','round':0,'optimizer_step':2,'task':'gsm8k','phase':'independent_evaluation',
                'diagnostic':True,'weight_version':identity['weights'],'identity':event_identity,
                'recorded_at_utc':'2026-12-05T00:00:00+00:00','metrics':{'eval/doc_count':2,'eval/expected_docs':2,
                    'eval/correct':1,'eval/accuracy':.5},'evidence':{key:{'path':str((result/name).relative_to(root)),
                    'sha256':file_sha256(result/name)} for key,name in [('question_manifest','question-manifest.json'),
                                                                        ('score_records','score-records.jsonl')]}}
            weight={'root':'fixture','sha256':identity['weights']}
            task={'task_id':task_id,'checkpoint_id':'checkpoint','weights':weight,'identity':identity,'doc_ids':[0,1],
                'state':'completed','summary':{'summary':summary},'summary_sha256':file_sha256(result/'summary.json'),
                'metric_event':event,'metric_event_sha256':fingerprint(event)}
            atomic_text(result/'task.json',json.dumps(task))
            methods=trainer_methods()
            driver=SimpleNamespace(root=root,run_id='replay',initial={'root':'fixture'},
                experiment={'project_root':str(root),'task_configs':{'gsm8k':{'doc_count':1319,'max_new_tokens':4096}},
                            'evaluation':{'retries':2},'diffusion':{},'training':{'initialization':'fixture'}},runtime_manifest={'source_files':{},'image':'fixture'})
            driver._harness=lambda *a,**k:{'identity':identity,'requests':requests}
            driver._emit_metric=lambda value:append_event(root/'metrics.jsonl',value)
            driver._publish_evaluation_metric=lambda value:methods['_publish_evaluation_metric'](driver,value)
            for _ in range(2):
                returned=methods['evaluate_published'](driver,weight,checkpoint_id='checkpoint',doc_ids=[0,1],resume=True)
                self.assertEqual(returned,task)
            exported=export_metrics([root/'metrics.jsonl'],root/'analysis',include_diagnostics=True)
            self.assertEqual(exported['unique_events'],1);self.assertEqual(exported['warnings'],[])


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--crash-fixture':interrupted_fixture(sys.argv[2],'hard_exit')[0]()
    else:unittest.main()
