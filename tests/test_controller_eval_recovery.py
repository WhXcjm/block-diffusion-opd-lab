"""Crash the real controller after a sealed evaluation on its last attempt."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from opd.checkpoint import atomic_text
from opd.config import fingerprint
from opd.controller import RoundController
from opd.data import file_sha256
from opd.evaluation.records import EvaluationRecords, IDENTITY_KEYS
from opd.metrics import append_event, export_metrics
from test_evaluation_commit import trainer_methods
from test_round_controller import SimulatedRuntime


class InterruptedAfterOutput(BaseException):
    pass


class CompletedRuntime(SimulatedRuntime):
    def __init__(self, root):
        super().__init__(root)
        self.experiment['task_configs']['gsm8k']['doc_count']=2  # Small CPU records, no model accuracy claim.
        self.methods=trainer_methods();self.publish_before_crash=True
        (self.root/'env').mkdir(exist_ok=True)
        (self.root/'env/versions.lock.json').write_text(json.dumps({'repositories':{},'runtime_processes':{}}))

    def prepared(self, spec):
        identity={k:k+'_fixture' for k in IDENTITY_KEYS};identity['weights']=spec['weights']['sha256']
        requests=[{'doc_id':i,'prompt_ids':[i+1],'generation':{'max_gen_toks':4096}} for i in range(2)]
        return identity,requests

    def write_completed_control(self, spec):
        identity,requests=self.prepared(spec);checkpoint=spec['weight_checkpoint_id']
        result=self.root/'eval'/('gsm8k-dynamic_greedy-'+checkpoint[:12]+'-opdlm_v2')
        store=EvaluationRecords(result,identity,requests,task='gsm8k',expected_count=2,diagnostic=False)
        for i in range(2):
            store.save({'doc_id':i,'identity':identity,'prompt_ids':[i+1],'token_ids':[1,151645],
                'raw_token_ids':[1,151645],'output_text':'CPU fixture','extracted_answer':'1','correct':bool(i),
                'valid_final_answer':True,'generated_tokens':2,'weight_version':identity['weights'],
                'actual_request':{'max_tokens':4096,'do_sample':False,'temperature':0.,'top_p':1.,'top_k':0,
                                  'n':1,'ignore_eos':False,'stop':None},'finish_reason':'eos','elapsed_seconds':1.})
        summary=store.summarize(generation_seconds=2,allocated_npu_seconds=32)
        event_identity={k:identity[k] for k in ['data','scorer']};event_identity['protocol']=identity['prompt']
        atomic_text(result/'question-manifest.json',json.dumps({'task':'gsm8k','data':identity['data'],'doc_ids':[0,1]}))
        atomic_text(result/'score-records.jsonl',''.join(json.dumps({'doc_id':i,'correct':bool(i),
            'weight_version':identity['weights'],'identity':event_identity})+'\n' for i in range(2)))
        task_id=fingerprint({'checkpoint_id':checkpoint,'identity':identity})
        event={'event_id':'evaluation-'+task_id,'run_id':self.run_identity['run_id'],'kind':'evaluation',
            'status':'completed','method':'opdlm-top16','round':50,'optimizer_step':800,'task':'gsm8k',
            'phase':'independent_evaluation','diagnostic':True,'weight_version':identity['weights'],
            'identity':event_identity,'recorded_at_utc':'2026-12-05T00:00:00+00:00',
            'metrics':{'eval/doc_count':2,'eval/expected_docs':2,'eval/correct':1,'eval/accuracy':.5},
            'evidence':{key:{'path':str((result/name).relative_to(self.root)),
                'sha256':file_sha256(result/name)} for key,name in [('question_manifest','question-manifest.json'),
                                                                  ('score_records','score-records.jsonl')]}}
        task={'task_id':task_id,'checkpoint_id':checkpoint,'weights':spec['weights'],'identity':identity,
            'doc_ids':[0,1],'state':'completed','summary':{'summary':summary},
            'summary_sha256':file_sha256(result/'summary.json'),'metric_event':event,'metric_event_sha256':fingerprint(event)}
        atomic_text(result/'task.json',json.dumps(task))
        append_event(self.root/'metrics.jsonl',event)

    def evaluate_task(self,spec,*,completed_only=False):
        if not completed_only:
            self.evaluated.append(spec)
            if self.evaluation_failures:raise self.evaluation_failures.pop(0)
            if self.publish_before_crash:self.write_completed_control(spec)
            raise InterruptedAfterOutput('last attempt stopped before controller finish')
        identity,requests=self.prepared(spec)
        driver=SimpleNamespace(root=self.root,run_id=self.run_identity['run_id'],initial={'root':'fixture'},
            experiment={'project_root':str(self.root),'task_configs':{'gsm8k':{'doc_count':2,'max_new_tokens':4096}},
                        'evaluation':{'retries':2},'diffusion':{},'training':{'initialization':'fixture'}},runtime_manifest={'source_files':{},'image':'fixture'})
        driver._harness=lambda *a,**k:{'identity':identity,'requests':requests}
        driver._emit_metric=lambda value:append_event(self.root/'metrics.jsonl',value)
        driver._publish_evaluation_metric=lambda value:self.methods['_publish_evaluation_metric'](driver,value)
        task=self.methods['evaluate_published'](driver,spec['weights'],checkpoint_id=spec['weight_checkpoint_id'],
            doc_ids=[0,1],resume=True,max_retries=0,completed_only=True)
        if task is None:return None
        return dict(task['summary']['summary'],weight_version=spec['weights']['sha256']),task['summary_sha256']


class ControllerEvaluationRecoveryTests(unittest.TestCase):
    def fixture(self,root,*,resume=False):
        runtime=CompletedRuntime(Path(root)/'run')
        return runtime,RoundController(runtime,Path(root)/'handoff',resume=resume)

    def interrupted(self,root,*,publish=True):
        runtime,controller=self.fixture(root);controller.run(stop_round=49)
        runtime.evaluation_failures=[TimeoutError('first'),TimeoutError('second')]
        runtime.publish_before_crash=publish
        with self.assertRaises(InterruptedAfterOutput):controller.run(stop_round=50)
        self.assertEqual(controller.journal.state['evaluations'][0]['attempts'],3)
        return runtime,controller

    def test_last_attempt_complete_output_recovers_even_if_already_marked_paused(self):
        for previously_paused in [False,True]:
            with self.subTest(previously_paused=previously_paused),tempfile.TemporaryDirectory() as root:
                runtime,controller=self.interrupted(root)
                if previously_paused:controller.journal.recover_running_evaluation()
                original=json.loads((runtime.root/'metrics.jsonl').read_text().splitlines()[0])
                recovered,again=self.fixture(root,resume=True);again.run(stop_round=50)
                task=again.journal.state['evaluations'][0]
                self.assertEqual((task['state'],task['attempts']),('completed',3))
                self.assertEqual(recovered.evaluated,[]);self.assertEqual(recovered.updated,[])
                events=[json.loads(line) for line in (runtime.root/'metrics.jsonl').read_text().splitlines()]
                self.assertTrue(all(row==original for row in events))
                result=export_metrics([runtime.root/'metrics.jsonl'],runtime.root/'analysis',include_diagnostics=True)
                self.assertEqual(result['unique_events'],1);self.assertEqual(result['warnings'],[])

    def test_no_complete_output_keeps_finite_retry_exhaustion(self):
        with tempfile.TemporaryDirectory() as root:
            self.interrupted(root,publish=False);runtime,again=self.fixture(root,resume=True)
            with self.assertRaisesRegex(RuntimeError,'repair'):again.run(stop_round=51)
            task=again.journal.state['evaluations'][0]
            self.assertEqual((task['state'],task['attempts']),('paused',3))
            self.assertEqual(runtime.evaluated,[]);self.assertEqual(runtime.updated,[])

    def test_completed_output_with_different_identity_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            runtime,_=self.interrupted(root)
            path=next((runtime.root/'eval').glob('*/task.json'));value=json.loads(path.read_text())
            value['weights']['sha256']='wrong';atomic_text(path,json.dumps(value))
            recovered,again=self.fixture(root,resume=True)
            with self.assertRaisesRegex(ValueError,'identity'):again.run(stop_round=50)
            self.assertNotEqual(again.journal.state['evaluations'][0]['state'],'completed')
            self.assertEqual(recovered.evaluated,[])


if __name__=='__main__':unittest.main()
