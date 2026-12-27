from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

from opd.application import resolve_weight, verify_task_result
from opd.checkpoint import CheckpointStore
from weight_fixture import write_model


class ApplicationWeightTests(unittest.TestCase):
    def payload(self,path):
        write_model(path,shards=1)

    def test_published_model_keeps_saved_round_and_optimizer_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);public=root/'runs/run/checkpoints';public.mkdir(parents=True)
            store=CheckpointStore(public,{'method':'sft'});staging=store.begin(0,kind='model');self.payload(staging)
            path,_=store.publish(staging,round_number=0,kind='model',update_latest=False,
                progress={'round':0,'optimizer_step':2})
            selection=resolve_weight(str(path),{'project_root':str(root)})
            self.assertEqual(selection['round'],0);self.assertEqual(selection['optimizer_step'],2)
            self.assertEqual(selection['method'],'sft');self.assertEqual(selection['decoding'],'diffusion')

    def test_transient_export_cannot_be_queued_without_retention(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);handoff=root/'.runtime/handoffs/run';handoff.mkdir(parents=True)
            store=CheckpointStore(handoff,{'method':'sft'});staging=store.begin(1,kind='model');self.payload(staging)
            path,_=store.publish(staging,round_number=1,kind='model',update_latest=False,
                progress={'round':1,'optimizer_step':16})
            with self.assertRaisesRegex(ValueError,'retained publication'):
                resolve_weight(str(path),{'project_root':str(root)})

    def test_completed_subset_resume_keeps_its_explicit_diagnostic_scope(self):
        row={'path':'run/eval/gsm8k/summary.json','sha256':'fixture'}
        result={'task_id':'fixture','passed':True,'weight_selection':{'weights':{'sha256':'weight'}},
                'summaries':{'gsm8k':row}}
        for kind,ids,allowed in [('evaluation',list(range(16)),True),('evaluation',None,False),
                                 ('baseline_evaluation',None,False)]:
            with self.subTest(kind=kind,ids=ids),patch('opd.application.verified_result',return_value=row) as verify:
                verify_task_result({'task_id':'fixture','kind':kind,'doc_ids':ids},result,{})
                self.assertEqual(verify.call_args.kwargs['allow_diagnostic'],allowed)

    def test_historical_segment_requires_explicit_code_continuation(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source={'run_id':'same','code_sha256':'old'};target=dict(source,code_sha256='new')
            state={'identity':target,'completed_round':60,'continuations':[{'source_identity':source,
                'target_identity':target,'round':50}]}
            (root/'controller.json').write_text(json.dumps(state))
            task={'task_id':'round50','kind':'training_segment','through_round':50}
            row={'path':str(root/'summary.json'),'sha256':'summary'}
            result={'task_id':'round50','passed':True,'run_root':str(root),'run_identity':source,
                    'weight_version':'r50','summaries':{'gsm8k':row}}
            with patch('opd.application.verified_result',return_value=row):
                verify_task_result(task,result,{})
                with self.assertRaisesRegex(ValueError,'journal'):
                    verify_task_result(dict(task,through_round=60),result,{})
                with self.assertRaisesRegex(ValueError,'journal'):
                    verify_task_result(task,dict(result,run_identity=dict(source,run_id='another')),{} )
                newest=dict(target,code_sha256='optimized')
                state['continuations'].append({'source_identity':target,'target_identity':newest,'round':80})
                state.update(identity=newest,completed_round=80)
                (root/'controller.json').write_text(json.dumps(state))
                verify_task_result(task,result,{})
                with self.assertRaisesRegex(ValueError,'journal'):
                    verify_task_result(dict(task,through_round=60),result,{})
                state['continuations']=state['continuations'][1:]
                (root/'controller.json').write_text(json.dumps(state))
                with self.assertRaisesRegex(ValueError,'journal'):
                    verify_task_result(task,result,{})


if __name__=='__main__':unittest.main()
