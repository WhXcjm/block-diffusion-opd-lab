import json
from pathlib import Path
import tempfile
import unittest

from opd.checkpoint import atomic_text
from opd.data import file_sha256
from opd.journal_metrics import publish_committed_events
from opd.metrics import export_metrics
from opd.queue import RunJournal


class JournalMetricTests(unittest.TestCase):
    def test_append_repairs_an_interrupted_phase_before_replay(self):
        from opd.metrics import append_event
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path=root/'metrics.jsonl';path.write_bytes(b'{"torn":')
            event={'event_id':'phase-1','run_id':'fixture','kind':'phase','status':'completed','method':'sft',
                'round':1,'optimizer_step':0,'task':None,'phase':'generation','diagnostic':True,'weight_version':'A',
                'identity':{'fixture':True},'metrics':{'timing_s/phase':1.0},'recorded_at_utc':'2026-12-05T00:00:00+00:00'}
            append_event(path,event);append_event(path,event)
            result=export_metrics([path],root/'analysis',include_diagnostics=True)
            self.assertEqual(result['unique_events'],1);self.assertEqual(result['warnings'],[])
            self.assertEqual(next((root/'logs').glob('interrupted-metrics-tail-*.bin')).read_bytes(),b'{"torn":')

    def test_same_attempt_after_process_restart_uses_new_persisted_phase_ids(self):
        from opd.config import load
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'logs').mkdir()
            config=load(Path(__file__).parents[1]/'configs/experiment.yaml')
            identity={'run_id':'phase-restart','method':'opdlm-top16'};weights={'root':'fixture','sha256':'fixture'}
            path=root/'controller.json';first=RunJournal(path,identity,config,weights);attempt=first.begin_round()['attempt']
            one=first.reserve_phase('student_rollout',attempt)
            def event(number,phase):
                return {'schema_version':1,'event_id':f'a{attempt:04d}-phase-{number}','run_id':'phase-restart',
                    'kind':'phase','status':'completed','method':'opdlm-top16','round':1,'optimizer_step':16,
                    'task':None,'phase':phase,'diagnostic':True,'weight_version':'fixture',
                    'identity':{'attempt':attempt},'metrics':{'timing_s/phase':float(number)}}
            from opd.metrics import append_event
            append_event(root/'metrics.jsonl',event(one,'student_rollout'))
            # A new process recovers the already-published pending save using
            # the same attempt, but opens a fresh training group.
            second=RunJournal(path,identity,config,weights,resume=True);two=second.reserve_phase('training',attempt)
            append_event(root/'metrics.jsonl',event(two,'training'))
            second.reserve_phase('interrupted_before_actor_creation',attempt)
            third=RunJournal(path,identity,config,weights,resume=True);four=third.reserve_phase('training',attempt)
            append_event(root/'metrics.jsonl',event(four,'training'))
            self.assertEqual((one,two,four),(1,2,4))
            result=export_metrics([root/'metrics.jsonl'],root/'analysis',include_diagnostics=True)
            self.assertEqual(result['unique_events'],3);self.assertEqual(result['warnings'],[])

    def test_replay_deduplicates_committed_update_and_preserves_torn_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'logs').mkdir()
            event={'schema_version':1,'event_id':'update-1','run_id':'cpu-metrics','kind':'training','status':'completed',
                'method':'opdlm-top16','round':1,'optimizer_step':1,'task':None,'phase':'training_update',
                'diagnostic':True,'weight_version':'update-1','identity':{'fixture':'CPU only'},
                'metrics':{'train/loss':1.0},'recorded_at_utc':'2026-12-05T00:00:00+00:00'}
            source=root/'logs/committed.json';atomic_text(source,json.dumps([event]))
            record={'path':str(source),'sha256':file_sha256(source)}
            (root/'metrics.jsonl').write_bytes(b'{"interrupted":')
            publish_committed_events(root,record);publish_committed_events(root,record)
            result=export_metrics([root/'metrics.jsonl'],root/'analysis',include_diagnostics=True)
            self.assertEqual(result['unique_events'],1);self.assertEqual(result['warnings'],[])
            self.assertEqual(next((root/'logs').glob('interrupted-metrics-tail-*.bin')).read_bytes(),b'{"interrupted":')
            source.write_text('[]')
            with self.assertRaises(ValueError):publish_committed_events(root,record)


if __name__=='__main__':unittest.main()
