import copy
import csv
import json
import hashlib
from pathlib import Path
import tempfile
import unittest
from opd.metrics import append_event, counter_delta, export_metrics, generation_request_identity, validate_event


class MetricTests(unittest.TestCase):
    def fixture(self):
        return {'schema_version':1,'kind':'evaluation','status':'completed','event_id':'eval-50',
            'run_id':'synthetic-unit-test','method':'opdlm-top16','round':50,'optimizer_step':800,
            'task':'synthetic','phase':'evaluation','weight_version':'test-weight','recorded_at_utc':'test-only',
            'diagnostic':True,'identity':{'data':'test-data','protocol':'test-protocol','scorer':'test-scorer'},
            'metrics':{'eval/doc_count':10,'eval/expected_docs':10,'eval/correct':7,'eval/accuracy':0.7}}

    def evidence(self,root,event):
        manifest=root/'questions.json'
        manifest.write_text(json.dumps({'task':event['task'],'data':event['identity']['data'],'doc_ids':list(map(str,range(10)))}))
        scores=root/'scores.jsonl'
        scores.write_text(''.join(json.dumps({'doc_id':str(i),'correct':i<7,'identity':event['identity'],
                                           'weight_version':event['weight_version']})+'\n' for i in range(10)))
        event['evidence']={key:{'path':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
                           for key,path in [('question_manifest',manifest),('score_records',scores)]}

    def test_incomplete_count_and_inconsistent_accuracy_are_rejected(self):
        for key,value in [('eval/doc_count',9),('eval/accuracy',0.8)]:
            event=self.fixture();event['metrics'][key]=value
            with self.assertRaises(ValueError):validate_event(event)

    def test_duplicate_receipts_do_not_double_count_and_partial_accuracy_stays_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);journal=root/'metrics.jsonl';event=self.fixture()
            self.evidence(root,event)
            append_event(journal,event);append_event(journal,event)
            partial=copy.deepcopy(event);partial.update(event_id='eval-progress',status='partial')
            partial['metrics']={'eval/doc_count':3};append_event(journal,partial)
            manifest=export_metrics([journal],root/'out')
            self.assertEqual(manifest['unique_events'],2)
            self.assertEqual(manifest['tables']['evaluation'],0)
            manifest=export_metrics([journal],root/'out',include_diagnostics=True)
            self.assertEqual(manifest['tables']['evaluation'],1)
            with (root/'out/evaluation.csv').open(encoding='utf-8-sig') as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual(rows[0]['round'],'50');self.assertEqual(rows[0]['eval/accuracy'],'0.7')

    def test_conflicting_duplicate_and_nonfinite_values_are_rejected(self):
        event=self.fixture();event['metrics']['eval/accuracy']=float('nan')
        with self.assertRaises(ValueError):validate_event(event)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'metrics.jsonl';a=self.fixture();self.evidence(Path(directory),a);append_event(path,a)
            a['method']='sft';append_event(path,a)
            with self.assertRaises(ValueError):export_metrics([path],Path(directory)/'out')

    def test_declared_counts_cannot_hide_missing_or_changed_question_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);event=self.fixture();self.evidence(root,event)
            score_path=root/'scores.jsonl'
            score_path.write_text('\n'.join(score_path.read_text().splitlines()[:-1])+'\n')
            event['evidence']['score_records']['sha256']=hashlib.sha256(score_path.read_bytes()).hexdigest()
            with self.assertRaises(ValueError):append_event(root/'metrics.jsonl',event)

    def test_counter_delta_counts_requests_separately_from_batched_calls(self):
        delta=counter_delta({'denoise':{'model_forward_calls':10,'request_forward_passes':30}},
                            {'denoise':{'model_forward_calls':11,'request_forward_passes':33}})
        self.assertEqual(delta['denoise'],{'model_forward_calls':1,'request_forward_passes':3})
        with self.assertRaises(ValueError):counter_delta({'x':{'calls':2}},{'x':{'calls':1}})

    def test_generation_identity_preserves_prompt_order_seeds_budget_and_weights(self):
        rows=[{'prompt_ids':[1,2],'seed':7,'weight_version':'test-weight','actual_request':{'max_tokens':16}},
              {'prompt_ids':[1,2,3],'seed':8,'weight_version':'test-weight','actual_request':{'max_tokens':16}}]
        identity=generation_request_identity(rows)
        self.assertNotEqual(identity['request_manifest_sha256'],generation_request_identity(list(reversed(rows)))['request_manifest_sha256'])
        event=self.fixture();event.update(kind='generation',identity=identity,metrics={'generation/requests':2,'generation/max_new_tokens':16})
        validate_event(event)
        event['identity']['request_manifest'][1]['seed']=9
        with self.assertRaises(ValueError):validate_event(event)

    def test_formal_generation_cannot_omit_request_or_protocol_identity(self):
        event=self.fixture();event.update(kind='generation',diagnostic=False,identity={'weights':'test-weight'},
                                        metrics={'generation/requests':1,'generation/max_new_tokens':16})
        with self.assertRaises(ValueError):validate_event(event)
        rows=[{'prompt_ids':[1,2],'seed':None,'weight_version':'test-weight','actual_request':
               {'max_tokens':16,'do_sample':False,'temperature':0.0,'top_p':1.0,'top_k':0,'n':1,'ignore_eos':False,'stop':[]}}]
        event['identity']=generation_request_identity(rows)
        event['identity'].update({key:'fixture' for key in ['protocol','tokenizer','data','code','backend']})
        validate_event(event)
        for field in ['request_manifest','protocol','tokenizer','backend']:
            changed=copy.deepcopy(event);changed['identity'].pop(field)
            with self.subTest(field=field),self.assertRaises(ValueError):validate_event(changed)
        rows[0]['actual_request'].pop('top_k')
        event['identity'].update(generation_request_identity(rows))
        with self.assertRaises(ValueError):validate_event(event)

    def test_diagnostic_timing_is_excluded_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);event=self.fixture();event.update(kind='generation',task=None)
            event['metrics']={'timing_s/generation':2.0,'generation/tokens':20}
            append_event(root/'metrics.jsonl',event)
            self.assertEqual(export_metrics([root/'metrics.jsonl'],root/'out')['tables']['performance'],0)
            self.assertEqual(export_metrics([root/'metrics.jsonl'],root/'with-diagnostic',include_diagnostics=True)['tables']['performance'],1)
