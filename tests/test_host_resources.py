"""CPU fault cases for durable container ownership and finite host waits."""
import ast
import copy
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from opd.experiment_queue import ExperimentQueue
from opd.host_resources import (prepare_lease, read_lease, execution_owner, labels_for,
                                reclaim_owned, completed_response, wait_until, lock_until,
                                create_owned,assert_start_permitted,register_child,container_name)


class FakeDocker:
    def __init__(self, containers):
        self.containers=copy.deepcopy(containers);self.stopped=[];self.inspected=[]
    def inspect(self,name):
        self.inspected.append(name)
        return self.containers.get(name) or next((r for r in self.containers.values() if r['Id']==name),None)
    def remove(self,identity):
        self.stopped.append(identity)
        for name,row in list(self.containers.items()):
            if row['Id']==identity:del self.containers[name]
    def create(self,command,timeout):
        row=copy.deepcopy(self.creation_template);row['State']['Running']=False
        self.containers[row['Name'][1:]]=row
        return row['Id']


class HostResourceTests(unittest.TestCase):
    def verifier_module(self):
        path=Path(__file__).parents[1]/'scripts/verifier_host.py'
        spec=importlib.util.spec_from_file_location('verifier_host_test',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module

    def test_formal_verifier_without_manifest_still_cleans_old_children(self):
        module=self.verifier_module()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path,owner,_,_,docker,_,_=self.fixture(directory)
            create_owned(path,owner,['docker','create'],deadline=time.monotonic()+10,docker=docker)
            parent={'lease_path':str(path),'owner':owner}
            child,child_owner,_,_,child_docker,_,_=self.fixture(directory,role='verifier',
                task_id='verify-old',nonce='abcdef012345',parent=parent)
            register_child(path,child,owner)
            with patch.object(module,'reclaim_owned',side_effect=lambda p,o:reclaim_owned(p,o,docker=child_docker)):
                module.run_pending_verifiers(root,'sha256:image',root,root,parent_execution=parent)
            self.assertFalse((root/'manifest.json').exists())
            self.assertEqual(read_lease(child,child_owner)['state'],'released')
            self.assertEqual(child_docker.stopped,['verifier-id'])
            self.assertTrue(child_docker.containers['unrelated']['State']['Running'])

    def test_formal_verifier_job_uses_parent_without_manifest(self):
        module=self.verifier_module()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path,owner,_,_,docker,_,_=self.fixture(directory)
            create_owned(path,owner,['docker','create'],deadline=time.monotonic()+10,docker=docker)
            parent={'lease_path':str(path),'owner':owner};tag='verifier-000001'
            request=root/'logs'/(tag+'-request.json');request.write_text('{}')
            module.publish(root/'logs'/(tag+'-job.json'),{'request_file':request.name,
                'response_file':tag+'-response.json','request_sha256':module.digest(request)})
            def create_child(lease,child_owner,command,*,deadline):
                saved=read_lease(lease,child_owner);nonce=saved['nonce']
                docker.creation_template={'Id':'verifier-id','Name':'/'+container_name(child_owner,nonce),
                    'Image':child_owner['image'],'State':{'Running':False,'ExitCode':0},
                    'Config':{'Labels':labels_for(child_owner,nonce)}}
                output=next(arg for arg in command if 'dst=/verifier-output' in arg).split('src=',1)[1].split(',')[0]
                module.publish(Path(output)/'result.json',{'correct':[True,False]})
                return create_owned(lease,child_owner,command,deadline=deadline,docker=docker)
            with patch.object(module.os,'getgid',return_value=1000,create=True), \
                    patch.object(module.subprocess,'check_output',return_value='1000\n'), \
                    patch.object(module.subprocess,'run') as run, \
                    patch.object(module,'create_owned',side_effect=create_child), \
                    patch.object(module,'DockerProcess',return_value=docker), \
                    patch.object(module,'reclaim_owned',side_effect=lambda p,o:reclaim_owned(p,o,docker=docker)):
                module.run_pending_verifiers(root,'sha256:image',root,root,parent_execution=parent)
            receipt=json.loads((root/'logs'/(tag+'-job-result.json')).read_text())
            self.assertTrue(receipt['passed'],receipt)
            self.assertEqual(json.loads((root/'logs'/(tag+'-response.json')).read_text()),{'correct':[True,False]})
            child_owner=json.loads(Path(receipt['ownership_record']).read_text())['owner']
            child=read_lease(receipt['ownership_record'],child_owner)
            self.assertEqual(child['state'],'released')
            for key in ['run_id','run_root','release_id','image','configuration_sha256']:
                self.assertEqual(child['owner'][key],owner[key])
            run.assert_called_once()
            self.assertFalse((root/'manifest.json').exists())

    def test_verifier_cleanup_uses_old_child_owner_after_code_repair(self):
        module=self.verifier_module()
        for released in [False,True]:
            with self.subTest(released=released),tempfile.TemporaryDirectory() as directory:
                root=Path(directory)
                child,child_owner,_,_,child_docker,_,_=self.fixture(directory,role='verifier',
                    task_id='verify-old',nonce='abcdef012345',release='old')
                if released:reclaim_owned(child,child_owner,docker=child_docker)
                path,owner,_,_,docker,_,_=self.fixture(directory,release='new')
                create_owned(path,owner,['docker','create'],deadline=time.monotonic()+10,docker=docker)
                with patch.object(module,'reclaim_owned',side_effect=lambda p,o:reclaim_owned(p,o,docker=child_docker)) as cleanup:
                    module.run_pending_verifiers(root,'sha256:image',root,root,
                        parent_execution={'lease_path':str(path),'owner':owner})
                cleanup.assert_called_once_with(child,child_owner)
                self.assertEqual(read_lease(child,child_owner)['state'],'released')
                self.assertEqual(child_docker.stopped,['verifier-id'])
                self.assertTrue(child_docker.containers['unrelated']['State']['Running'])

    def test_formal_verifier_still_rejects_revoked_or_conflicting_parent(self):
        module=self.verifier_module()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path,owner,_,_,docker,_,_=self.fixture(directory)
            parent={'lease_path':str(path),'owner':owner}
            with self.assertRaisesRegex(RuntimeError,'revoked'):
                module.run_pending_verifiers(root,'sha256:image',root,root,parent_execution=parent)
            create_owned(path,owner,['docker','create'],deadline=time.monotonic()+10,docker=docker)
            with self.assertRaisesRegex(ValueError,'parent/runtime'):
                module.run_pending_verifiers(root,'sha256:other',root,root,parent_execution=parent)
            with self.assertRaisesRegex(ValueError,'ownership'):
                module.run_pending_verifiers(root,'sha256:image',root,root,
                    parent_execution={'lease_path':str(path),'owner':dict(owner,run_id='wrong')})

    def test_repeated_upgrade_uses_current_evaluation_and_retains_old_attempt_owners(self):
        source=Path(__file__).parents[1]/'scripts/run_experiment.py'
        main=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='main')
        functions=[n for n in ast.walk(main) if isinstance(n,ast.FunctionDef)
                   and n.name in ['task_release','task_request','attempt_owner']]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);baseline=(root/'original',{}, {'release_id':'original','image':'same'})
            middle=(root/'resident',{}, {'release_id':'resident','image':'same'})
            current=(root/'optimized',{'release_id':'optimized'},{'release_id':'optimized','image':'same'})
            admitted={row[2]['release_id']:row for row in [current,middle,baseline]}
            args=SimpleNamespace(command='train',resume=True,acceptance_root=root)
            namespace=dict(Path=Path,json=json,execution_owner=execution_owner,fingerprint=lambda _: 'config',
                baseline=baseline,release_path=current[0],release=current[1],manifest=current[2],
                admitted=admitted,acceptances={key:root/(key+'-acceptance') for key in admitted},
                experiment=root/'runs/formal',name='formal',purpose='formal',config={},ROOT=root,args=args)
            exec(compile(ast.Module(body=functions,type_ignores=[]),str(source),'exec'),namespace)
            baseline_task={'kind':'baseline_evaluation','method':'original-ar','task_id':'mmlu'}
            selected=namespace['task_release'](baseline_task)
            request=namespace['task_request'](baseline_task,1)
            self.assertEqual(selected,current)
            self.assertEqual(request['runtime_manifest'],current[2])
            self.assertEqual(request['acceptance_file'],str(root/'optimized-acceptance'))
            training={'kind':'training_segment','method':'opdlm-top16','task_id':'through-r100'}
            self.assertEqual(namespace['task_release'](training),current)
            lease=root/'lease.json';execution={'lease_path':str(lease)}
            for release_id in ['original','resident','optimized']:
                lease.write_text(json.dumps({'owner':{'release_id':release_id}}))
                owner=namespace['attempt_owner'](training,execution)
                self.assertEqual(owner['release_id'],release_id)
                self.assertEqual(owner['run_root'],str((root/'runs/formal/opdlm-top16').resolve()))
            lease.write_text(json.dumps({'owner':{'release_id':'foreign'}}))
            with self.assertRaisesRegex(ValueError,'unadmitted'):
                namespace['attempt_owner'](training,execution)

    def fixture(self, directory, *, role='application',task_id='test',nonce='0123456789ab',parent=None,release='release'):
        root=Path(directory);(root/'logs').mkdir(exist_ok=True)
        task={'task_id':task_id,'kind':'evaluation' if role=='application' else 'verifier','depends_on':[],'weights':'original'}
        request={'run_id':'test-run','run_root':str(root),'configuration_sha256':'configuration',
            'runtime_manifest':{'release_id':release,'image':'sha256:image'},'task':task,
            'execution_role':role,'execution_nonce':nonce,'parent_execution':parent}
        tag='application-'+task_id+'-'+nonce
        source=root/'logs'/(tag+'-request.json');target=root/'logs'/(tag+'-response.json')
        path=root/'logs'/(tag+'-owner.json');request['execution_lease']=str(path);source.write_text(json.dumps(request))
        execution=prepare_lease(path,request,source,target,nonce);owner=execution_owner(request)
        owned={'Id':'owned-id' if role=='application' else 'verifier-id','Name':'/'+container_name(owner,nonce),'Image':owner['image'],
            'State':{'Running':True},'Config':{'Labels':labels_for(owner,nonce)}}
        foreign={'Id':'foreign-id','Name':'/unrelated','Image':owner['image'],
            'State':{'Running':True},'Config':{'Labels':{}}}
        docker=FakeDocker({container_name(owner,nonce):owned,'unrelated':foreign});docker.creation_template=owned
        return path,owner,task,execution,docker,source,target

    def test_precreation_intent_reclaims_only_matching_orphan_after_host_crash(self):
        with tempfile.TemporaryDirectory() as directory:
            path,owner,task,_,docker,_,_=self.fixture(directory)
            result=reclaim_owned(path,owner,expected_task=task,docker=docker)
            self.assertEqual(docker.stopped,['owned-id']);self.assertTrue(docker.containers['unrelated']['State']['Running'])
            self.assertEqual(result['state'],'released');self.assertEqual(result['container_id'],'owned-id')
            reclaim_owned(path,owner,expected_task=task,docker=docker)
            self.assertEqual(docker.stopped,['owned-id'])

    def test_same_container_name_with_different_labels_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path,owner,task,_,docker,_,_=self.fixture(directory)
            docker.containers['opd-application-0123456789ab']['Config']['Labels']['io.dopd.owner']='unrelated'
            with self.assertRaisesRegex(ValueError,'different ownership'):
                reclaim_owned(path,owner,expected_task=task,docker=docker)
            self.assertEqual(docker.stopped,[])

    def test_changed_request_or_run_owner_is_rejected_before_docker_access(self):
        with tempfile.TemporaryDirectory() as directory:
            path,owner,task,_,docker,source,_=self.fixture(directory)
            with self.assertRaisesRegex(ValueError,'ownership'):
                reclaim_owned(path,dict(owner,run_id='another'),expected_task=task,docker=docker)
            changed=json.loads(source.read_text());changed['task']['weights']='other';source.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError,'durable intent'):
                reclaim_owned(path,owner,expected_task=task,docker=docker)
            self.assertEqual(docker.inspected,[])

    def test_completed_response_on_last_attempt_reconciles_without_new_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            path,owner,task,execution,docker,_,target=self.fixture(directory)
            plan={'max_retries':2,'tasks':[task]};queue=ExperimentQueue(Path(directory)/'queue.json',plan,owner)
            for _ in range(2):queue.begin('test');queue.fail('test','interrupted',transient=True)
            queue.begin('test');queue.bind_execution('test',execution)
            response={'task_id':'test','passed':True,'summary_sha256':'verified-content'};target.write_text(json.dumps(response))
            recovered=ExperimentQueue(queue.path,plan,owner,resume=True);checked=[]
            def reconcile(spec,intent):
                lease=reclaim_owned(intent['lease_path'],owner,expected_task=spec,docker=docker)
                return completed_response(lease,spec,lambda actual,result:checked.append((actual,result)))
            recovered.recover_interrupted(reconcile)
            self.assertEqual(recovered.state['state'],'completed')
            self.assertEqual(len(recovered.state['tasks'][0]['attempts']),3);self.assertEqual(checked,[(task,response)])
            self.assertEqual(docker.stopped,['owned-id']);self.assertIsNone(recovered.next_task())

    def test_failed_cleanup_can_be_retried_without_resuming_a_paused_task(self):
        with tempfile.TemporaryDirectory() as directory:
            _,owner,task,execution,docker,_,_=self.fixture(directory)
            queue=ExperimentQueue(Path(directory)/'queue.json',{'max_retries':2,'tasks':[task]},owner)
            queue.begin('test');queue.bind_execution('test',execution);queue.fail('test','cleanup failed',transient=False)
            def reclaim(spec,intent):
                reclaim_owned(intent['lease_path'],owner,expected_task=spec,docker=docker)
                return None
            queue.recover_interrupted(reclaim)
            self.assertEqual(docker.stopped,['owned-id']);self.assertEqual(queue.state['state'],'paused')
            with self.assertRaises(RuntimeError):queue.next_task()

    def test_paused_cleanup_with_verified_complete_result_is_accepted_without_recomputation(self):
        with tempfile.TemporaryDirectory() as directory:
            path,owner,task,execution,docker,_,target=self.fixture(directory)
            queue=ExperimentQueue(Path(directory)/'queue.json',{'max_retries':2,'tasks':[task]},owner)
            queue.begin('test');queue.bind_execution('test',execution);queue.fail('test','cleanup failed',transient=False)
            response={'task_id':'test','passed':True,'summary_sha256':'unchanged'};target.write_text(json.dumps(response))
            checked=[]
            def reconcile(spec,intent):
                lease=reclaim_owned(intent['lease_path'],owner,expected_task=spec,docker=docker)
                return completed_response(lease,spec,lambda task,result:checked.append(result))
            queue.recover_interrupted(reconcile)
            self.assertEqual(queue.state['state'],'completed');self.assertEqual(len(queue.state['tasks'][0]['attempts']),1)
            self.assertEqual(checked,[response]);self.assertEqual(docker.stopped,['owned-id'])

    def test_delayed_create_is_revoked_before_it_can_be_authorized(self):
        with tempfile.TemporaryDirectory() as directory:
            path,owner,task,_,docker,source,_=self.fixture(directory)
            docker.containers.pop('opd-application-0123456789ab')
            real_create=docker.create
            def delayed_create(command,timeout):
                self.assertEqual(command[:2],['docker','create']);self.assertNotIn('--rm',command)
                recovered=reclaim_owned(path,owner,expected_task=task,docker=docker)
                self.assertEqual(recovered['state'],'revoked_pending_create')
                # The original create reaches the daemon only after restart's
                # inspect found nothing. It creates a stopped object only.
                return real_create(command,timeout)
            docker.create=delayed_create
            with self.assertRaisesRegex(RuntimeError,'revoked'):
                create_owned(path,owner,['docker','create'],deadline=time.monotonic()+10,docker=docker)
            self.assertEqual(docker.stopped,['owned-id'])
            with self.assertRaisesRegex(RuntimeError,'revoked'):
                assert_start_permitted(json.loads(source.read_text()))
            self.assertTrue(docker.containers['unrelated']['State']['Running'])

    def test_committed_start_uses_id_and_revocation_rejects_delayed_entry(self):
        with tempfile.TemporaryDirectory() as directory:
            path,owner,task,_,docker,source,_=self.fixture(directory)
            docker.containers.pop('opd-application-0123456789ab')
            command=create_owned(path,owner,['docker','create'],deadline=time.monotonic()+10,docker=docker)
            self.assertEqual(command,['docker','start','--attach','owned-id'])
            assert_start_permitted(json.loads(source.read_text()))
            reclaim_owned(path,owner,expected_task=task,docker=docker)
            self.assertIsNone(docker.inspect(command[-1]))
            with self.assertRaisesRegex(RuntimeError,'revoked'):assert_start_permitted(json.loads(source.read_text()))

    def test_parent_recovery_reclaims_registered_cpu_verifier_and_preserves_foreign_work(self):
        with tempfile.TemporaryDirectory() as directory:
            path,owner,_,_,docker,_,_=self.fixture(directory)
            docker.containers.pop('opd-application-0123456789ab')
            create_owned(path,owner,['docker','create'],deadline=time.monotonic()+10,docker=docker)
            parent={'lease_path':str(path),'owner':owner}
            child,child_owner,_,_,child_docker,request,_=self.fixture(directory,role='verifier',task_id='verify-check',
                nonce='1123456789ab',parent=parent)
            register_child(path,child,owner)
            child_docker.containers.pop('opd-verifier-1123456789ab')
            create_owned(child,child_owner,['docker','create'],deadline=time.monotonic()+10,docker=child_docker)
            docker.containers.update(child_docker.containers)
            assert_start_permitted(json.loads(request.read_text()))
            reclaim_owned(path,owner,docker=docker)
            self.assertEqual(set(docker.stopped),{'owned-id','verifier-id'})
            self.assertTrue(docker.containers['unrelated']['State']['Running'])
            with self.assertRaisesRegex(RuntimeError,'revoked'):assert_start_permitted(json.loads(request.read_text()))

    def test_child_cleanup_failure_still_removes_parent_and_revokes_child_entry(self):
        with tempfile.TemporaryDirectory() as directory:
            path,owner,_,_,docker,_,_=self.fixture(directory)
            docker.containers.pop('opd-application-0123456789ab')
            create_owned(path,owner,['docker','create'],deadline=time.monotonic()+10,docker=docker)
            child,child_owner,_,_,child_docker,request,_=self.fixture(directory,role='verifier',task_id='verify-check',
                nonce='1123456789ab',parent={'lease_path':str(path),'owner':owner})
            register_child(path,child,owner)
            child_docker.containers.pop('opd-verifier-1123456789ab')
            create_owned(child,child_owner,['docker','create'],deadline=time.monotonic()+10,docker=child_docker)
            docker.containers.update(child_docker.containers)
            remove=docker.remove
            def fail_child(identity):
                if identity=='verifier-id':raise RuntimeError('Injected child cleanup failure')
                remove(identity)
            docker.remove=fail_child
            with self.assertRaisesRegex(RuntimeError,'child cleanup'):
                reclaim_owned(path,owner,docker=docker)
            self.assertIsNone(docker.inspect('owned-id'))
            self.assertEqual(read_lease(path,owner)['state'],'cleanup_failed')
            with self.assertRaisesRegex(RuntimeError,'revoked'):assert_start_permitted(json.loads(request.read_text()))
            docker.remove=remove
            self.assertEqual(reclaim_owned(path,owner,docker=docker)['state'],'released')
            self.assertIsNone(docker.inspect('verifier-id'))

    def test_actual_resource_wait_has_deadline_and_never_stops_unrelated_container(self):
        source=Path(__file__).parents[1]/'scripts/run_experiment.py'
        node=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='wait_machine')
        clock=[100.];calls=[]
        def call(*args,**kwargs):
            calls.append(args)
            if args==('docker','ps','-q'):return 'foreign-id'
            if args==('docker','inspect','foreign-id'):return json.dumps([{'HostConfig':{'Devices':[{'PathOnHost':'/dev/davinci0'}]}}])
            self.fail('Unexpected mutation or NPU access: '+str(args))
        def sleep(seconds):clock[0]+=seconds
        namespace={'json':json,'time':SimpleNamespace(monotonic=lambda:clock[0]),'call':call,
            'wait_until':lambda check,deadline:wait_until(check,deadline,now=lambda:clock[0],sleep=sleep)}
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),namespace)
        with self.assertRaisesRegex(TimeoutError,'waiting'):namespace['wait_machine'](103.)
        self.assertEqual(clock[0],103.);self.assertEqual(len(calls),6)

    @unittest.skipIf(os.name=='nt','Real flock is verified in the Linux CPU environment')
    def test_existing_machine_lock_times_out_and_remains_owned(self):
        import fcntl
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'machine.lock'
            with path.open('a+') as holder:
                fcntl.flock(holder,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with self.assertRaises(TimeoutError):
                    with lock_until(path,time.monotonic()+.05):self.fail('Foreign lock was acquired')
                fcntl.flock(holder,fcntl.LOCK_UN)
            with lock_until(path,time.monotonic()+1):pass


if __name__=='__main__':unittest.main()
