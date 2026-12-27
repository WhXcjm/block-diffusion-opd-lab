import copy
import json
from pathlib import Path
import tempfile
import unittest

from opd.evaluation.records import EvaluationRecords,IDENTITY_KEYS
from opd.evaluation.retry import may_retry


class EvaluationRecordTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)/'result'
        self.identity={k:k+'_version' for k in IDENTITY_KEYS}
        self.requests=[{'doc_id':i,'prompt_ids':[i+10],'generation':{'max_gen_toks':4096}} for i in range(2)]
        self.store=EvaluationRecords(self.root,self.identity,self.requests,task='gsm8k',expected_count=1319,diagnostic=True)

    def row(self,index):
        return {'doc_id':index,'identity':self.identity,'prompt_ids':[index+10],'token_ids':[2,151645],
            'raw_token_ids':[2,151645,151645,151645],'output_text':'answer','extracted_answer':'2',
            'correct':bool(index),'valid_final_answer':True,'generated_tokens':2,'weight_version':self.identity['weights'],
            'actual_request':{'max_tokens':4096,'do_sample':False,'temperature':0.0,'ignore_eos':False,'stop':None,
                              'top_p':1.0,'top_k':-1,'n':1},
            'finish_reason':'eos','elapsed_seconds':.5}

    def test_formal_records_reject_fixed_length_outputs(self):
        row = self.row(0)
        row['actual_request']['ignore_eos'] = True
        with self.assertRaisesRegex(ValueError, 'natural-EOS'):
            self.store.save(row)

    def test_partial_cannot_publish_and_full_result_recomputes(self):
        self.store.save(self.row(0))
        with self.assertRaises(ValueError):self.store.summarize(generation_seconds=1,allocated_npu_seconds=16)
        self.assertFalse((self.root/'summary.json').exists())
        self.store.save(self.row(1));self.store.save(self.row(1))
        summary=self.store.summarize(generation_seconds=1,allocated_npu_seconds=16)
        self.assertEqual(summary['accuracy'],.5);self.assertEqual(summary['doc_ids'],[0,1])
        self.assertEqual(self.store.verify_summary(),summary)
        summary['correct']=2;summary['accuracy']=1.0
        (self.root/'summary.json').write_text(json.dumps(summary))
        with self.assertRaises(ValueError):self.store.verify_summary()

    def test_explicit_resume_rejects_other_identity_or_prompt(self):
        with self.assertRaises(FileExistsError):EvaluationRecords(self.root,self.identity,self.requests,task='gsm8k',expected_count=1319,diagnostic=True)
        for key in IDENTITY_KEYS:
            changed=dict(self.identity,**{key:'different'})
            with self.subTest(key=key),self.assertRaises(ValueError):
                EvaluationRecords(self.root,changed,self.requests,task='gsm8k',expected_count=1319,diagnostic=True,resume=True)
        resumed=EvaluationRecords(self.root,self.identity,self.requests,task='gsm8k',expected_count=1319,diagnostic=True,resume=True)
        self.assertIsNone(resumed.load(0))

    def test_modified_record_or_early_stop_is_rejected(self):
        row=self.row(0);row['finish_reason']='length'
        with self.assertRaises(ValueError):self.store.save(row)
        self.store.save(self.row(0));path=self.root/'doc-00000.json';bad=json.loads(path.read_text())
        bad['correct']=True;path.write_text(json.dumps(bad))
        with self.assertRaises(ValueError):self.store.load(0)

    def test_raw_generation_survives_scoring_restart(self):
        raw=self.row(0)
        for key in ['correct','valid_final_answer','extracted_answer']:raw.pop(key)
        self.store.save_raw(raw)
        resumed=EvaluationRecords(self.root,self.identity,self.requests,task='gsm8k',expected_count=1319,diagnostic=True,resume=True)
        self.assertEqual(resumed.load_raw(0),raw);self.assertIsNone(resumed.load(0))
        resumed.save(self.row(0));self.assertEqual(resumed.load(0)['token_ids'],raw['token_ids'])

    def test_request_sampling_drift_is_rejected(self):
        for key,value in [('top_p',.9),('top_k',16),('n',2)]:
            row=self.row(0);row['actual_request'][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):self.store.save(row)
        greedy=self.row(0);greedy['actual_request']['top_k']=0
        self.store.save(greedy);self.assertEqual(self.store.load(0)['actual_request']['top_k'],0)

    def test_only_bounded_transient_failures_retry(self):
        self.assertTrue(may_retry(TimeoutError('worker lost'),0,2))
        self.assertFalse(may_retry(TimeoutError('worker lost'),2,2))
        self.assertFalse(may_retry(ValueError('weight identity changed'),0,2))
        self.assertFalse(may_retry(RuntimeError('quantization enabled'),0,2))


if __name__=='__main__':unittest.main()
