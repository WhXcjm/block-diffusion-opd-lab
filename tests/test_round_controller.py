"""Small CPU payloads exercise the production state machine, not model accuracy."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from opd.checkpoint import CheckpointStore,atomic_text
from opd.config import fingerprint,load
from opd.controller import RoundController,checked_checkpoint
from opd.data import file_sha256
from opd.queue import experiment_queue_plan


class SimulatedRuntime:
    def __init__(self,root,*,final=483):
        self.root=Path(root);self.root.mkdir(exist_ok=True)
        for name in ['logs','checkpoints']:(self.root/name).mkdir(exist_ok=True)
        self.experiment=load(Path(__file__).parents[1]/'configs/experiment.yaml')
        self.experiment['training']['final_round']=final
        self.run_identity={'run_id':'cpu-state-machine','method':'opdlm-top16','kind':'simulated_no_model_computation'}
        self.initial={'root':str(self.root/'initial'),'sha256':'initial'}
        self.step=0;self.position=0;self.generated=[];self.updated=[];self.restored=[];self.evaluated=[]
        self.backend=False;self.crash=None;self.evaluation_failures=[]

    def begin_attempt(self,number,attempt):self.number=number;self.attempt=attempt
    def reset_to_committed(self,state):self.step=state['optimizer_step'];self.position=state['sample_position']
    def generate_round(self,weights):
        rows=list(range(self.position,self.position+128));self.generated.append(rows)
        if self.crash=='generation':self.crash=None;raise RuntimeError('injected generation interruption')
        self.position+=128;return rows
    def open_training(self,checkpoint):
        self.backend=True
        if checkpoint:
            full=checked_checkpoint(checkpoint['path'],expected_id=checkpoint['checkpoint_id'])
            self.step=full['progress']['optimizer_step'];self.restored.append(self.step)
    def update_round(self,records,weights):
        if records!=list(range(self.step*8,self.step*8+128)):raise ValueError('Data/update sequence mismatch')
        self.updated.extend(range(self.step+1,self.step+17));self.step+=16
    def prepare_round_commit(self):
        path=self.root/'logs'/f'r{self.number}-a{self.attempt}-events.json';atomic_text(path,'[]\n')
        return {'optimizer_step':self.step,'sample_position':self.position,'run_identity':self.run_identity,
                'dataloader':{'position':self.position}}, {'path':str(path),'sha256':file_sha256(path)}
    def save_round(self,pending):
        store=CheckpointStore(pending['save']['full_root'],self.run_identity)
        staging=store.begin(self.number);(staging/'actor').mkdir();(staging/'actor/state.bin').write_text(str(self.step))
        if self.crash=='before_publish':self.crash=None;raise RuntimeError('injected interrupted payload')
        if pending['actions']['permanent_full']:
            (staging/'model').mkdir();(staging/'model/weights.bin').write_text(str(self.step))
        update_latest=self.crash!='after_publish'
        store.publish(staging,round_number=self.number,progress=pending['save']['progress'],
            permanent=pending['actions']['permanent_full'],update_latest=update_latest)
        if not update_latest:self.crash=None;raise RuntimeError('injected publication/latest gap')
    def export_round_model(self,pending,source_id):
        identity=dict(self.run_identity,source_checkpoint_id=source_id)
        store=CheckpointStore(pending['save']['model_root'],identity);staging=store.begin(self.number,kind='model')
        (staging/'weights.bin').write_text(str(self.step))
        store.publish(staging,round_number=self.number,kind='model',update_latest=False,
            progress={'round':self.number,'optimizer_step':self.step,'source_checkpoint_id':source_id})
    def identify_weights(self,path):return {'root':str(path),'sha256':file_sha256(Path(path)/'weights.bin')}
    def publish_committed_metrics(self,record):
        if file_sha256(record['path'])!=record['sha256']:raise ValueError('Corrupted metric commit')
        if self.crash=='after_commit':self.crash=None;raise RuntimeError('injected metric publication interruption')
    def close_training(self,failed=False):self.backend=False
    def evaluate_task(self,spec,*,completed_only=False):
        if completed_only:return None
        self.evaluated.append(copy.deepcopy(spec))
        if self.evaluation_failures:raise self.evaluation_failures.pop(0)
        count=self.experiment['task_configs'][spec['task']]['doc_count']
        summary={'weight_version':spec['weights']['sha256'],'doc_count':count,'doc_ids':list(range(count)),
                 'correct':0,'accuracy':0.0,'diagnostic':True,'simulation':True,'task':spec['task'],
                 'max_new_tokens':[self.experiment['task_configs'][spec['task']]['max_new_tokens']]}
        return summary,fingerprint(summary)
    def retryable_evaluation_error(self,error):return isinstance(error,TimeoutError)


class RoundControllerTests(unittest.TestCase):
    def test_full_queue_has_one_ar_suite_nine_periodics_and_one_final_per_method(self):
        config=load(Path(__file__).parents[1]/'configs/experiment.yaml');plan=experiment_queue_plan(config)
        self.assertEqual(len(plan['tasks']), 56)
        self.assertEqual([t['task'] for t in plan['tasks'] if t['kind']=='baseline_evaluation'],
                         ['gsm8k','mmlu','mmlu_pro','gpqa_diamond','math500','aime25'])
        self.assertEqual(plan['tasks'][1]['method'],'opdlm-top16')
        for method in config['methods']:
            rows=[t for t in plan['tasks'] if t['method']==method]
            self.assertEqual([t['through_round'] for t in rows],[50,100,150,200,250,300,350,400,450,483])
            self.assertTrue(all(t['evaluation_tasks']==['gsm8k'] for t in rows[:-1]))
            self.assertEqual(set(rows[-1]['evaluation_tasks']),set(config['evaluation']['tasks']))
        ids=set()
        for row in plan['tasks']:
            self.assertTrue(set(row['depends_on'])<=ids);self.assertNotIn(row['task_id'],ids);ids.add(row['task_id'])

    def fixture(self,root,*,final=483,resume=False):
        runtime=SimulatedRuntime(Path(root)/'run',final=final)
        return runtime,RoundController(runtime,Path(root)/'handoff',resume=resume)

    def test_10_saves_without_eval_and_50_model_survives_60_rotation(self):
        with tempfile.TemporaryDirectory() as root:
            runtime,controller=self.fixture(root);controller.run(stop_round=60)
            public=runtime.root/'checkpoints'
            self.assertEqual(sorted(p.name for p in public.glob('global_step_*')),['global_step_60'])
            archive=checked_checkpoint(public/'model_round_0050')
            self.assertEqual(archive['progress']['optimizer_step'],800)
            self.assertEqual([(x['round'],x['task']) for x in runtime.evaluated],[(50,'gsm8k')])
            self.assertEqual(runtime.updated,list(range(1,961)))
            self.assertEqual([i for row in runtime.generated for i in row],list(range(60*128)))
            self.assertLessEqual(len(list((Path(root)/'handoff').glob('model_round_*'))),1)

    def test_final_50_is_one_full_with_both_modes_and_no_duplicate_gsm8k(self):
        with tempfile.TemporaryDirectory() as root:
            runtime,controller=self.fixture(root,final=50);controller.run()
            public=runtime.root/'checkpoints';final=checked_checkpoint(public/'global_step_50')
            self.assertTrue(final['permanent']);self.assertTrue((public/'global_step_50/model/weights.bin').exists())
            self.assertFalse((public/'model_round_0050').exists())
            self.assertEqual(len(runtime.evaluated),12)
            self.assertEqual({(x['task'],x['decoding_mode']) for x in runtime.evaluated},
                             {(name,mode) for name in runtime.experiment['evaluation']['tasks'] for mode in ['static_greedy','dynamic_greedy']})
            self.assertEqual({x['weight_checkpoint_id'] for x in runtime.evaluated},{final['checkpoint_id']})

    def test_publication_latest_gap_recovers_without_repeating_updates(self):
        with tempfile.TemporaryDirectory() as root:
            runtime,controller=self.fixture(root);controller.run(stop_round=9);runtime.crash='after_publish'
            with self.assertRaisesRegex(RuntimeError,'publication/latest'):controller.run(stop_round=10)
            self.assertIsNotNone(controller.journal.state['pending'])
            resumed,again=self.fixture(root,resume=True);again.run(stop_round=11)
            self.assertEqual(resumed.updated,list(range(161,177)))
            self.assertEqual(resumed.restored,[160,160])
            self.assertEqual(again.journal.state['sample_position'],11*128)
            self.assertEqual((runtime.root/'checkpoints/latest_checkpointed_iteration.txt').read_text().strip(),'10')

    def test_handoff_public_handoff_publication_gap_and_repeated_recovery(self):
        for boundary in [10,20,50]:
            with self.subTest(boundary=boundary),tempfile.TemporaryDirectory() as root:
                runtime,controller=self.fixture(root);controller.run(stop_round=boundary)
                handoff=Path(root)/'handoff'
                self.assertFalse((handoff/f'global_step_{boundary-1}').exists())
                self.assertFalse((handoff/'latest_checkpointed_iteration.txt').exists())
                runtime.crash='after_publish'
                with self.assertRaisesRegex(RuntimeError,'publication/latest'):
                    controller.run(stop_round=boundary+1)
                resumed,again=self.fixture(root,resume=True);again.run(stop_round=boundary+1)
                self.assertEqual(resumed.updated,[])
                self.assertEqual(again.journal.state['optimizer_step'],16*(boundary+1))
                self.assertEqual((handoff/'latest_checkpointed_iteration.txt').read_text().strip(),str(boundary+1))
                replay,repeated=self.fixture(root,resume=True);repeated.run(stop_round=boundary+1)
                self.assertEqual(replay.updated,[]);self.assertEqual(replay.restored,[])

    def test_unpublished_update_restarts_from_previous_complete_round(self):
        with tempfile.TemporaryDirectory() as root:
            runtime,controller=self.fixture(root);controller.run(stop_round=1);runtime.crash='before_publish'
            with self.assertRaisesRegex(RuntimeError,'payload'):controller.run(stop_round=2)
            resumed,again=self.fixture(root,resume=True);again.run(stop_round=2)
            self.assertEqual(resumed.updated,list(range(17,33)))
            self.assertEqual(resumed.generated,[list(range(128,256))])
            self.assertEqual(len(again.journal.state['abandoned_attempts']),1)
            self.assertEqual(again.journal.state['optimizer_step'],32)

    def test_committed_round_is_not_retrained_after_metrics_interruption(self):
        with tempfile.TemporaryDirectory() as root:
            runtime,controller=self.fixture(root);runtime.crash='after_commit'
            with self.assertRaisesRegex(RuntimeError,'metric publication'):controller.run(stop_round=1)
            resumed,again=self.fixture(root,resume=True);again.run(stop_round=1)
            self.assertEqual(resumed.updated,[]);self.assertNotIn('metrics_to_publish',again.journal.state)

    def test_eval_retries_pin_weights_and_failure_pauses_dependent_round(self):
        with tempfile.TemporaryDirectory() as root:
            runtime,controller=self.fixture(root);controller.run(stop_round=49)
            runtime.evaluation_failures=[TimeoutError('first'),TimeoutError('second')]
            controller.run(stop_round=51)
            self.assertEqual(len(runtime.evaluated),3)
            self.assertEqual(len({fingerprint(x) for x in runtime.evaluated}),1)
            self.assertEqual(controller.journal.state['completed_round'],51)
        with tempfile.TemporaryDirectory() as root:
            runtime,controller=self.fixture(root);controller.run(stop_round=49)
            runtime.evaluation_failures=[ValueError('wrong weights')]
            with self.assertRaisesRegex(ValueError,'wrong weights'):controller.run(stop_round=51)
            self.assertEqual(controller.journal.state['completed_round'],50)
            self.assertIn(controller.journal.state['evaluations'][0]['spec']['weight_checkpoint_id'],controller.journal.protected_checkpoint_ids())
            with self.assertRaises(RuntimeError):controller.run(stop_round=51)
            self.assertEqual(runtime.updated[-1],800)

    def test_changed_identity_and_untrusted_published_progress_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            runtime,controller=self.fixture(root);controller.run(stop_round=1)
            changed=SimulatedRuntime(runtime.root);changed.run_identity['run_id']='another'
            with self.assertRaises(ValueError):RoundController(changed,Path(root)/'handoff',resume=True)
            runtime.crash='after_publish'
            with self.assertRaises(RuntimeError):controller.run(stop_round=2)
            path=runtime.root/'controller.json';value=json.loads(path.read_text());value['pending']['save']['progress']['optimizer_step']+=1
            atomic_text(path,json.dumps(value))
            resumed,again=self.fixture(root,resume=True)
            with self.assertRaises(ValueError):again.run(stop_round=2)


class ResidentRuntime(SimulatedRuntime):
    resident_workers=True

    def generate_round(self,weights):
        if not self.backend:self.open_training(self.controller.journal.state['checkpoint'])
        return super().generate_round(weights)

    def open_training(self,checkpoint):
        if not self.backend:super().open_training(checkpoint)

    def sync_updated_weights(self):
        return {'root':self.initial['root'],'sha256':f'ram-step-{self.step}'}

    def finish_round(self):
        with (self.root/'metrics.jsonl').open('a') as stream:
            stream.write(json.dumps({'kind':'phase','round':self.number,'attempt':self.attempt})+'\n')

    def rewind_metrics(self,boundary):
        from opd.journal_metrics import rewind_events
        if self.crash=='rewind':self.crash=None;raise RuntimeError('injected rewind interruption')
        rewind_events(self.root,boundary)


class ResidentControllerTests(unittest.TestCase):
    def fixture(self,root,*,resume=False):
        runtime=ResidentRuntime(Path(root)/'run')
        controller=RoundController(runtime,Path(root)/'handoff',resume=resume)
        runtime.controller=controller
        return runtime,controller

    def test_ordinary_rounds_use_memory_and_restart_recomputes_only_unsaved_rounds(self):
        with tempfile.TemporaryDirectory() as root:
            runtime,controller=self.fixture(root);controller.run(stop_round=12)
            self.assertEqual(runtime.updated,list(range(1,193)))
            self.assertEqual(list((Path(root)/'handoff').glob('global_step_*')),[])
            self.assertEqual(list((Path(root)/'handoff').glob('model_round_*')),[])
            self.assertEqual([p.name for p in (runtime.root/'checkpoints').glob('*step*')],['global_step_10'])
            self.assertEqual(list((runtime.root/'checkpoints').glob('model_round_*')),[])
            resumed,again=self.fixture(root,resume=True);again.run(stop_round=13)
            self.assertEqual(resumed.restored,[160])
            self.assertEqual(resumed.updated,list(range(161,209)))
            self.assertEqual(resumed.generated,[list(range(n*128,(n+1)*128)) for n in range(10,13)])
            metrics=[json.loads(l) for l in (runtime.root/'metrics.jsonl').read_text().splitlines()]
            self.assertEqual([r['round'] for r in metrics],list(range(1,14)))
            self.assertEqual(again.journal.state['weights']['sha256'],'ram-step-208')

    def test_rewind_retries_log_repair_after_journal_was_durably_rewound(self):
        with tempfile.TemporaryDirectory() as root:
            runtime,controller=self.fixture(root);controller.run(stop_round=12)
            broken,again=self.fixture(root,resume=True);broken.crash='rewind'
            with self.assertRaisesRegex(RuntimeError,'rewind interruption'):again.run(stop_round=13)
            self.assertEqual(again.journal.state['completed_round'],10)
            resumed,final=self.fixture(root,resume=True);final.run(stop_round=13)
            rows=[json.loads(l) for l in (runtime.root/'metrics.jsonl').read_text().splitlines()]
            self.assertEqual([r['round'] for r in rows],list(range(1,14)))
            self.assertEqual(len(list((runtime.root/'logs').glob('recomputed-*'))),1)

    def test_public_save_gap_reuses_full_and_50_exports_once(self):
        with tempfile.TemporaryDirectory() as root:
            runtime,controller=self.fixture(root);controller.run(stop_round=40)
            resumed,again=self.fixture(root,resume=True);resumed.crash='after_publish'
            with self.assertRaisesRegex(RuntimeError,'publication/latest'):again.run(stop_round=50)
            self.assertEqual(again.journal.state['pending']['round'],50)
            recovered,final=self.fixture(root,resume=True);final.run(stop_round=51)
            self.assertEqual(recovered.updated,list(range(801,817)))
            self.assertEqual([(s['round'],s['task']) for s in recovered.evaluated],[(50,'gsm8k')])
            self.assertEqual(len(list((runtime.root/'checkpoints').glob('model_round_*'))),1)
            self.assertEqual(final.journal.state['checkpoint']['progress']['optimizer_step'],800)


if __name__=='__main__':unittest.main()
