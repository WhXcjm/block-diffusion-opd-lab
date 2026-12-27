import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec=importlib.util.spec_from_file_location('collect_status',Path(__file__).parents[1]/'scripts/collect_status.py')
collector=importlib.util.module_from_spec(spec);spec.loader.exec_module(collector)


class CollectionTests(unittest.TestCase):
    def test_visopd_round_is_collected(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / 'runs' / 'formal-test' / 'visopd'
            run.mkdir(parents=True)
            (run / 'controller.json').write_text(json.dumps(
                {'completed_round': 50, 'optimizer_step': 800, 'evaluations': []}))
            snapshot = collector.collect(directory, 'formal-test', read_resources=False)
            self.assertEqual(snapshot['methods']['visopd']['training']['optimizer_step'], 800)

    def test_collection_age_is_independent_of_training_metric_age(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);run=root/'runs/formal-test';run.mkdir(parents=True)
            (run/'metrics.jsonl').write_text(json.dumps({'event_id':'old','timestamp':'2020-01-01',
                'round':1,'metrics':{'loss':2.}})+'\n{"partial":')
            snapshot=collector.collect(root,'formal-test',now=1000.,read_resources=False)
            self.assertEqual(snapshot['methods']['root']['last_metric']['event_id'],'old')
            self.assertEqual(collector.freshness(snapshot,now=1600.),'current')
            self.assertEqual(collector.freshness(snapshot,now=1601.),'collection_interrupted')
            self.assertNotIn('training_failed',json.dumps(snapshot))

    def test_other_queue_and_escaping_paths_are_not_adopted(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'runs/ours').mkdir(parents=True);(root/'outside').mkdir()
            (root/'runs/queue.json').write_text(json.dumps({'identity':{'experiment_id':'other'},'tasks':[]}))
            snapshot=collector.collect(root,'ours',read_resources=False)
            self.assertNotIn('queue',snapshot)
            with self.assertRaises(ValueError):collector.collect(root,'../outside',read_resources=False)


if __name__=='__main__':unittest.main()
