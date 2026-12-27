import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch


spec=importlib.util.spec_from_file_location('mm_service',Path(__file__).parents[1]/'scripts/mindspeed_service.py')
service=importlib.util.module_from_spec(spec);spec.loader.exec_module(service)


class CompletionReplyTests(unittest.TestCase):
    def test_init_and_restore_complete_device_before_pipe_success(self):
        for operation in ['initialize','restore']:
            with self.subTest(operation=operation):
                reply=io.StringIO();events=[]
                def sync():
                    self.assertEqual(reply.getvalue(),'')
                    events.append('sync')
                with patch.dict('sys.modules',{'torch':SimpleNamespace(npu=SimpleNamespace(synchronize=sync))}),patch('builtins.print'):
                    service.respond(reply,{'ok':True,'result':{}},sequence=1,session='child-a',rank=3,operation=operation)
                result=json.loads(reply.getvalue())
                self.assertEqual(events,['sync']);self.assertTrue(result['ok'])
                boundary=result['result']['device_completion']
                self.assertEqual((boundary['rank'],boundary['session'],boundary['operation']),(3,'child-a',operation))
                self.assertGreaterEqual(boundary['monotonic_end'],boundary['monotonic_start'])

    def test_sync_failure_cannot_publish_success_and_error_reply_does_not_sync(self):
        for operation in ['initialize','restore']:
            with self.subTest(operation=operation):
                reply=io.StringIO();calls=[]
                def sync():calls.append(1);raise RuntimeError('pending collective failed')
                with patch.dict('sys.modules',{'torch':SimpleNamespace(npu=SimpleNamespace(synchronize=sync))}),patch('builtins.print'):
                    with self.assertRaisesRegex(RuntimeError,'pending collective failed'):
                        service.respond(reply,{'ok':True,'result':{}},sequence=1,session='child-a',rank=3,operation=operation)
                    self.assertEqual(reply.getvalue(),'')
                    service.respond(reply,{'ok':False,'error':'pending collective failed'},sequence=1,session='child-a',rank=3,operation=operation)
                self.assertEqual(calls,[1]);self.assertFalse(json.loads(reply.getvalue())['ok'])

    def test_weight_handoff_releases_cache_before_success_without_changing_result(self):
        reply=io.StringIO();events=[]
        def sync():events.append('sync')
        def empty():
            self.assertEqual(reply.getvalue(),'')
            events.append('empty')
        npu=SimpleNamespace(synchronize=sync,empty_cache=empty,
                            memory_allocated=lambda:100,memory_reserved=lambda:200)
        with patch.dict('sys.modules',{'torch':SimpleNamespace(npu=npu)}),patch('builtins.print'):
            service.respond(reply,{'ok':True,'result':{'optimizer_step':1600}},
                            sequence=2,session='child-a',rank=3,operation='share_weights')
        self.assertEqual(events,['sync','empty'])
        self.assertEqual(json.loads(reply.getvalue())['result'],{'optimizer_step':1600})

    def test_other_operations_keep_existing_completion_path(self):
        for operation in ['update','save','export','close']:
            with self.subTest(operation=operation),patch.dict('sys.modules',{'torch':None}):
                reply=io.StringIO()
                service.respond(reply,{'ok':True,'result':{'value':1}},sequence=2,session='child-a',rank=3,operation=operation)
                self.assertEqual(json.loads(reply.getvalue())['result'],{'value':1})


if __name__=='__main__':unittest.main()
