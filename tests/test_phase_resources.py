from types import SimpleNamespace
import unittest

from opd.resources import release_phase_resources,available_npus,create_phase_pool


class PhaseResourceTests(unittest.TestCase):
    def test_lagging_per_node_snapshot_blocks_next_stage(self):
        self.assertEqual(available_npus({'NPU':16},{'node':{'NPU':3}}),3)
        self.assertEqual(available_npus({'NPU':16},{'node':{'NPU':16}}),16)
        states=iter([3,9,16]);calls=[]
        def create():
            value=next(states);calls.append(value)
            if value<16:raise ValueError(f'Total available GPUs {value} is less than total desired GPUs 16')
            return 'real pool'
        self.assertEqual(create_phase_pool(create,sleep=lambda _:None),'real pool');self.assertEqual(calls,[3,9,16])

    def test_pool_wait_is_bounded_and_other_errors_are_not_retried(self):
        def occupied():raise ValueError('Total available GPUs 3 is less than total desired GPUs 16')
        with self.assertRaises(TimeoutError):create_phase_pool(occupied,timeout=0)
        def invalid():raise ValueError('Invalid placement configuration')
        with self.assertRaisesRegex(ValueError,'Invalid placement'):create_phase_pool(invalid)

    def test_group_constructor_failure_still_releases_pool(self):
        removed=[];pool=SimpleNamespace(pgs=['owned-pg'])
        result=release_phase_resources(None,pool,close=None,kill=lambda actor:None,
            remove=removed.append,available=lambda:16)
        self.assertEqual(removed,['owned-pg']);self.assertTrue(result['all_npus_released'])
        self.assertEqual(result['errors'],[])

    def test_one_actor_and_group_failure_do_not_skip_other_cleanup(self):
        called=[]
        def close(group):raise RuntimeError('child did not close')
        def kill(actor):
            called.append(('kill',actor))
            if actor=='a':raise RuntimeError('actor RPC failed')
        def remove(pg):
            called.append(('remove',pg))
            if pg=='p':raise RuntimeError('placement-group RPC failed')
        result=release_phase_resources(SimpleNamespace(workers=['a','b']),SimpleNamespace(pgs=['p','q']),
            close=close,kill=kill,remove=remove,available=lambda:16)
        self.assertEqual(called,[('kill','a'),('kill','b'),('remove','p'),('remove','q')])
        self.assertEqual([r['operation'] for r in result['errors']],['close_workers','kill_actor','remove_placement_group'])
        self.assertEqual(result['actors_attempted'],2);self.assertEqual(result['placement_groups_attempted'],2)

    def test_unreleased_or_unqueryable_resources_are_never_reported_free(self):
        result=release_phase_resources(None,SimpleNamespace(pgs=None),close=None,kill=lambda _:None,
            remove=lambda _:None,available=lambda:7,timeout=0)
        self.assertFalse(result['all_npus_released']);self.assertEqual(result['errors'][0]['operation'],'await_release')
        def unavailable():raise ConnectionError('ray unavailable')
        result=release_phase_resources(None,None,close=None,kill=lambda _:None,remove=lambda _:None,available=unavailable)
        self.assertFalse(result['all_npus_released']);self.assertIsNone(result['available_npus'])
        self.assertEqual(result['errors'][0]['operation'],'check_resources')


if __name__=='__main__':unittest.main()
