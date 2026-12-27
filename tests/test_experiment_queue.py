import copy
import json
from pathlib import Path
import tempfile
import unittest

from opd.experiment_queue import ExperimentQueue


class ExperimentQueueTests(unittest.TestCase):
    def fixture(self, root, resume=False):
        plan = {'max_retries': 2, 'tasks': [
            {'task_id': 'ar-gsm8k', 'depends_on': [], 'weights': 'immutable-ar'},
            {'task_id': 'train', 'depends_on': ['ar-gsm8k']},
            {'task_id': 'ar-mmlu', 'depends_on': ['train'], 'weights': 'immutable-ar'}]}
        return ExperimentQueue(Path(root)/'queue.json', plan, {'release': 'frozen'}, resume=resume)

    def test_dependency_commit_and_resume_verify_real_receipt_references(self):
        with tempfile.TemporaryDirectory() as root:
            queue = self.fixture(root)
            with self.assertRaises(ValueError): queue.begin('train')
            queue.begin('ar-gsm8k')
            receipt = {'task_id': 'ar-gsm8k', 'passed': True, 'summary_sha256': 'complete-summary'}
            queue.finish('ar-gsm8k', receipt); queue.finish('ar-gsm8k', receipt)
            resumed = self.fixture(root, True); checked = []
            resumed.verify_completed(lambda spec, value: checked.append((spec['task_id'], value['summary_sha256'])))
            self.assertEqual(checked, [('ar-gsm8k', 'complete-summary')])
            self.assertEqual(resumed.next_task()['task_id'], 'train')

    def test_crash_replays_same_pinned_task_and_exhaustion_pauses_dependencies(self):
        with tempfile.TemporaryDirectory() as root:
            queue = self.fixture(root); original = queue.next_task()
            for _ in range(3):
                self.assertEqual(queue.next_task(), original); queue.begin('ar-gsm8k')
                queue = self.fixture(root, True); queue.recover_interrupted()
            self.assertEqual(queue.state['state'], 'paused')
            self.assertEqual(queue.state['tasks'][1]['state'], 'pending')
            with self.assertRaises(RuntimeError): queue.next_task()

    def test_wrong_identity_receipt_and_dependency_plan_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            queue = self.fixture(root); queue.begin('ar-gsm8k')
            with self.assertRaises(ValueError): queue.finish('ar-gsm8k', {'task_id': 'other', 'passed': True})
            with self.assertRaises(ValueError): ExperimentQueue(queue.path, queue.plan, {'release': 'new'}, resume=True)
            plan = copy.deepcopy(queue.plan); plan['tasks'][1]['depends_on'] = []
            with self.assertRaises(ValueError): ExperimentQueue(queue.path, plan, queue.identity, resume=True)
            queue.finish('ar-gsm8k', {'task_id': 'ar-gsm8k', 'passed': True})
            state = json.loads(queue.path.read_text()); state['tasks'][0]['result']['value']['passed'] = False
            queue.path.write_text(json.dumps(state))
            with self.assertRaisesRegex(ValueError, 'receipt'): self.fixture(root, True)

    def test_identity_failure_pauses_and_success_continues_queue(self):
        with tempfile.TemporaryDirectory() as root:
            queue = self.fixture(root); queue.begin('ar-gsm8k')
            self.assertTrue(queue.fail('ar-gsm8k', 'temporary timeout', transient=True))
            queue.begin('ar-gsm8k'); queue.finish('ar-gsm8k', {'task_id': 'ar-gsm8k', 'passed': True})
            queue.begin('train')
            self.assertFalse(queue.fail('train', 'different weights', transient=False))
            with self.assertRaises(RuntimeError): queue.next_task()

    def test_completed_queue_stays_completed_after_host_restart(self):
        with tempfile.TemporaryDirectory() as root:
            queue=self.fixture(root)
            while task:=queue.next_task():
                queue.begin(task['task_id']);queue.finish(task['task_id'],{'task_id':task['task_id'],'passed':True})
            resumed=self.fixture(root,True);resumed.recover_interrupted()
            self.assertEqual(resumed.state['state'],'completed');self.assertIsNone(resumed.next_task())

    def test_explicit_repair_preserves_failures_and_allows_only_one_more_attempt(self):
        with tempfile.TemporaryDirectory() as root:
            queue=self.fixture(root)
            for _ in range(3):
                queue.begin('ar-gsm8k');queue.fail('ar-gsm8k','fixed admission path',transient=True)
            failures=copy.deepcopy(queue._row('ar-gsm8k')['attempts'])
            with self.assertRaisesRegex(ValueError,'current paused'):
                queue.repair_retry('ar-gsm8k',after_attempt=2,reason='fixed',evidence={'sha256':'proof'})
            queue.repair_retry('ar-gsm8k',after_attempt=3,reason='fixed mounted evidence',evidence={'sha256':'proof'})
            with self.assertRaisesRegex(ValueError,'current paused'):
                queue.repair_retry('ar-gsm8k',after_attempt=3,reason='fixed',evidence={'sha256':'proof'})
            resumed=self.fixture(root,True);resumed.recover_interrupted(lambda *_:None)
            self.assertEqual(resumed._row('ar-gsm8k')['attempts'],failures)
            self.assertEqual(resumed.begin('ar-gsm8k'),4)
            self.assertFalse(resumed.fail('ar-gsm8k','new failure',transient=True))
            self.assertEqual(resumed._row('ar-gsm8k')['attempts'][:3],failures)
            with self.assertRaisesRegex(RuntimeError,'paused'):resumed.next_task()

    def test_repair_does_not_turn_host_crash_or_cleanup_failure_into_unlimited_retries(self):
        with tempfile.TemporaryDirectory() as root:
            queue=self.fixture(root)
            for _ in range(3):
                queue.begin('ar-gsm8k');queue.fail('ar-gsm8k','admission failed',transient=True)
            queue.repair_retry('ar-gsm8k',after_attempt=3,reason='fixed',evidence={'sha256':'proof'})
            def broken(*_):raise RuntimeError('cleanup failed')
            with self.assertRaisesRegex(RuntimeError,'cleanup failed'):queue.recover_interrupted(broken)
            resumed=self.fixture(root,True)
            self.assertEqual(resumed._row('ar-gsm8k')['repairs'][0]['failed_attempt']['error'],'admission failed')
            self.assertEqual(resumed.state['state'],'paused')
            self.assertTrue(resumed.fail('ar-gsm8k','cleanup verified after repair',transient=True,recovery=True))
            resumed.begin('ar-gsm8k');resumed=self.fixture(root,True);resumed.recover_interrupted()
            self.assertEqual(resumed.state['state'],'paused')
            self.assertEqual(len(resumed._row('ar-gsm8k')['attempts']),4)

    def test_early_repair_failure_or_crash_pauses_without_using_old_budget(self):
        for after_attempt in (1,2):
            for crash in (False,True):
                with self.subTest(after_attempt=after_attempt,crash=crash),tempfile.TemporaryDirectory() as root:
                    queue=self.fixture(root)
                    for number in range(1,after_attempt+1):
                        queue.begin('ar-gsm8k')
                        queue.fail('ar-gsm8k','original failure',transient=number<after_attempt)
                    failures=copy.deepcopy(queue._row('ar-gsm8k')['attempts'])
                    queue.repair_retry('ar-gsm8k',after_attempt=after_attempt,
                                       reason='repair verified',evidence={'sha256':'proof'})
                    resumed=self.fixture(root,True)
                    self.assertEqual(resumed.begin('ar-gsm8k'),after_attempt+1)
                    if crash:
                        resumed=self.fixture(root,True);resumed.recover_interrupted()
                    else:
                        self.assertFalse(resumed.fail('ar-gsm8k','repaired attempt failed',transient=True))
                    resumed=self.fixture(root,True)
                    self.assertEqual(resumed.state['state'],'paused')
                    self.assertEqual(resumed._row('ar-gsm8k')['attempts'][:after_attempt],failures)
                    self.assertEqual(len(resumed._row('ar-gsm8k')['attempts']),after_attempt+1)
                    with self.assertRaisesRegex(RuntimeError,'paused'):resumed.next_task()


if __name__ == '__main__': unittest.main()
