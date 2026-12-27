from contextlib import nullcontext, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from opd.config import fingerprint, load
from opd.data import file_sha256
from opd.release import (verify_release, source_git_settings, source_files, copy_dependency,
                         continue_experiment, continuation_sources, checkpoint_source_identity,
                         continuation_replaced_methods, replace_method_experiment)
from opd.checkpoint import atomic_text,CheckpointStore
from opd.controller import RoundController
from opd.experiment_queue import ExperimentQueue
from opd.host_resources import prepare_lease
from opd.queue import experiment_queue_plan
from test_round_controller import ResidentRuntime


class ReleaseTests(unittest.TestCase):
    def fixture(self, directory):
        root=Path(directory);(root/'src').mkdir();(root/'src/app.py').write_text('VALUE=1\n')
        dep=root/'deps/example';dep.mkdir(parents=True);(dep/'backend.py').write_text('BACKEND=1\n')
        subprocess.run(['git','init','-q',str(dep)],check=True,capture_output=True)
        subprocess.run(['git','-C',str(dep),'add','backend.py'],check=True,capture_output=True)
        subprocess.run(['git','-C',str(dep),'-c','user.name=CPU fixture','-c','user.email=fixture@example.invalid',
                        '-c','core.hooksPath='+str(root/'no-hooks'),'commit','-qm','fixture'],check=True,capture_output=True)
        commit=subprocess.check_output(['git','-C',str(dep),'rev-parse','HEAD'],text=True).strip()
        body={'schema_version':1,'project_commit':'fixture','image':'fixture-image',
              'files':{'src/app.py':file_sha256(root/'src/app.py')},
              'dependencies':{'example':{'commit':commit,'files':{'backend.py':file_sha256(dep/'backend.py')},
                                         'git_settings':source_git_settings(dep)}},
              'dependency_identity':{'repositories':{},'runtime_processes':{}}}
        config={'configuration':'fixture'}
        manifest=dict(body,release_id=fingerprint(body),resolved_configuration_sha256=fingerprint(config))
        (root/'resolved-config.json').write_text(json.dumps(config));(root/'release.json').write_text(json.dumps(manifest))
        return root,dep

    def test_runtime_loading_does_not_rehash_source_or_read_acceptance(self):
        with tempfile.TemporaryDirectory() as directory:
            root,_=self.fixture(directory)
            with patch('opd.release.file_sha256',side_effect=AssertionError('runtime source audit')),patch('opd.config.validate') as validate:
                manifest,config=verify_release(root,verify_contents=False)
            self.assertEqual(config,{'configuration':'fixture'})
            validate.assert_called_once_with(config)
            self.assertEqual(manifest['project_commit'],'fixture')

    def test_runtime_loading_still_requires_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root,_=self.fixture(directory)
            (root/'resolved-config.json').unlink()
            with self.assertRaises(FileNotFoundError):verify_release(root,verify_contents=False)
            (root/'resolved-config.json').write_text('{}')
            with self.assertRaises((KeyError,ValueError)):verify_release(root,verify_contents=False)

    def test_content_and_unexpected_code_are_checked_before_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            root,dep=self.fixture(directory);verify_release(root)
            (dep/'extra.py').write_text('UNEXPECTED=True\n')
            with self.assertRaisesRegex(ValueError,'Unexpected dependency'):verify_release(root)
            (dep/'extra.py').unlink();(root/'src/app.py').write_text('VALUE=2\n')
            with self.assertRaisesRegex(ValueError,'source changed'):verify_release(root)

    def test_resolved_configuration_and_manifest_seal_are_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            root,_=self.fixture(directory)
            (root/'resolved-config.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'configuration'):verify_release(root)
            manifest=json.loads((root/'release.json').read_text());manifest['image']='different'
            (root/'release.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'seal'):verify_release(root)

    def test_crlf_source_snapshot_preserves_clean_git_interpretation(self):
        with tempfile.TemporaryDirectory() as directory:
            root,source=self.fixture(directory)
            subprocess.run(['git','-C',str(source),'config','core.autocrlf','input'],check=True)
            (source/'backend.py').write_bytes(b'BACKEND=1\r\n')
            record={'commit':subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip(),
                    'files':source_files(source),'git_settings':source_git_settings(source)}
            target=root/'copy';copy_dependency(source,target,record)
            self.assertEqual((source/'backend.py').read_bytes(),(target/'backend.py').read_bytes())
            self.assertEqual(subprocess.run(['git','-C',str(target),'diff','--exit-code','HEAD'],capture_output=True).returncode,0)
            self.assertEqual(source_git_settings(target),record['git_settings'])

    def test_changed_git_source_interpretation_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root,dep=self.fixture(directory)
            subprocess.run(['git','-C',str(dep),'config','core.eol','crlf'],check=True)
            with self.assertRaisesRegex(ValueError,'source interpretation'):verify_release(root)


class MethodReplacementTests(unittest.TestCase):
    def fixture(self, root):
        project = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location('run_experiment_for_replacement',
                                                      project/'scripts/run_experiment.py')
        host = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'fcntl': SimpleNamespace(flock=lambda *args: None, LOCK_EX=1, LOCK_NB=2)}):
            spec.loader.exec_module(host)
        host.ROOT = root
        (root/'.runtime').mkdir()
        run = root/'runs/formal'
        (run/'original-ar').mkdir(parents=True)
        old = load(project/'configs/experiment.yaml')
        new = load(project/'configs/experiment.yaml')
        old_method = old['method_configs']['eopdlm']
        old_method.update(objective='reverse_surrogate_plus_entropy_gated_forward_kl',
                          teacher_topk_normalization='conditional_topk', entropy_comparison='strictly_greater')
        del old_method['prefix_alignment'], old_method['reverse_skew_alpha']
        manifests = []
        for release_id, config in [('a'*64, old), ('b'*64, new)]:
            release = {'release_id': release_id, 'image': 'same', 'project_commit': release_id,
                       'files': {'src/opd/methods/eopdlm.py': release_id}, 'dependencies': {'mm': 'same'}}
            path = root/'code/releases'/release_id[:16]
            path.mkdir(parents=True)
            host.write(path/'release.json', release)
            host.write(path/'resolved-config.json', config)
            manifests.append(host.static_manifest(release, config, 'formal'))
        host.write(run/'original-ar/manifest.json', dict(manifests[0], run_id='formal-original-ar'))
        return host, run, old, new, *manifests

    def test_replace_method_backs_up_files_and_resumes_formal_queue(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            host, run, old, new, source, target = self.fixture(root)
            plan = experiment_queue_plan(old)
            path = root/'runs/queue.json'
            queue = ExperimentQueue(path, plan, {'experiment_id': run.name, 'release_id': source['release_id'],
                                                   'configuration_sha256': plan['configuration_sha256']})
            self.assertEqual(len(queue.state['tasks']), 56)
            for row in queue.state['tasks']:
                result = {'task_id': row['spec']['task_id'], 'passed': True}
                row.update(state='completed', attempts=[{'number': 1, 'state': 'completed'}],
                           result={'value': result, 'sha256': fingerprint(result)})
            queue.state['state'] = 'completed'
            row = next(row for row in queue.state['tasks'] if row['spec']['method'] == 'eopdlm')
            row['repairs'] = [{'preserved': 'old repair'}]
            host.write(path, queue.state)
            original_queue = path.read_bytes()
            (run/'summary.json').write_bytes(b'{"old": true}\n')

            handoff = root/'.runtime/formal-eopdlm'
            (run/'eopdlm/checkpoints').mkdir(parents=True)
            handoff.mkdir()
            (run/'eopdlm/checkpoints/checkpoint.txt').write_bytes(b'old checkpoint')
            (handoff/'handoff.txt').write_bytes(b'old handoff')
            backup = root/'backup'
            record = replace_method_experiment(run, path, backup, source, target, old, new, method='eopdlm',
                                               previous_acceptance='old-acceptance', handoff_roots=[handoff])
            updated = json.loads(path.read_text(encoding='utf8'))
            self.assertEqual((backup/'queue-before-replace.json').read_bytes(), original_queue)
            self.assertEqual((backup/'summary-before-replace.json').read_bytes(), b'{"old": true}\n')
            self.assertFalse((run/'summary.json').exists())
            self.assertEqual((backup/'eopdlm/checkpoints/checkpoint.txt').read_bytes(), b'old checkpoint')
            self.assertEqual((backup/handoff.name/'handoff.txt').read_bytes(), b'old handoff')
            self.assertFalse((run/'eopdlm').exists())
            self.assertFalse(handoff.exists())
            self.assertEqual(updated['state'], 'ready')
            self.assertEqual(updated['identity']['release_id'], target['release_id'])
            self.assertEqual(updated['identity']['configuration_sha256'], fingerprint(new))
            self.assertEqual(updated['plan'], experiment_queue_plan(new))
            kept = 0
            reset = {'eopdlm': 0, 'visopd': 0, 'original-ar': 0}
            affected = set()
            for before, after in zip(queue.state['tasks'], updated['tasks'], strict=True):
                spec = before['spec']
                if spec['method'] == 'eopdlm' or affected.intersection(spec['depends_on']):
                    self.assertEqual(after, dict(spec=spec, state='pending', attempts=[], result=None))
                    affected.add(spec['task_id'])
                    reset[spec['method']] += 1
                else:
                    self.assertEqual(after, before)
                    self.assertEqual(after['state'], 'completed')
                    kept += 1
            self.assertEqual(kept, 31)
            self.assertEqual(reset, {'eopdlm': 10, 'visopd': 10, 'original-ar': 5})
            resumed = ExperimentQueue(path, experiment_queue_plan(new),
                                      {'experiment_id': run.name, 'release_id': target['release_id'],
                                       'configuration_sha256': target['configuration_sha256']}, resume=True)
            self.assertEqual(resumed.next_task()['task_id'], 'eopdlm-through-r0050')
            self.assertEqual(continuation_sources(run, target), [(source, 'old-acceptance')])
            self.assertEqual(continuation_replaced_methods(run, target), {'eopdlm'})
            transaction = json.loads(record.read_text(encoding='utf8'))
            self.assertEqual(transaction['backup_root'], str(backup.resolve()))
            transaction['replaced_methods'] = []
            host.write(record, transaction)
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                continuation_sources(run, target)

    def test_scheduler_uses_published_configuration_of_historical_leases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            host, run, old, new, source, target = self.fixture(root)
            reuse = root/'ar-gsm8k'
            reuse.mkdir()
            old_plan = experiment_queue_plan(old)
            # A baseline followed by the first EOPDLM segment is enough to exercise both lease identities.
            baseline = old_plan['tasks'][0]
            baseline.update(selection='original-ar', weight_selection={'fixture': 'ar'},
                            reuse_source=str(reuse.resolve()))
            segment = next(task for task in old_plan['tasks'] if task['method'] == 'eopdlm')
            segment['depends_on'] = [baseline['task_id']]
            old_plan['tasks'] = [baseline, segment]
            path = root/'runs/queue.json'
            owner = {'experiment_id': run.name, 'release_id': source['release_id'],
                     'configuration_sha256': fingerprint(old), 'purpose': 'formal'}
            queue = ExperimentQueue(path, old_plan, owner)
            nonce = '0'*12
            logs = run/'original-ar/logs'
            logs.mkdir()
            tag = 'application-'+baseline['task_id']+'-'+nonce
            request_path = logs/(tag+'-request.json')
            request = {'run_id': 'formal-original-ar', 'run_root': str(run/'original-ar'),
                       'runtime_manifest': source, 'configuration_sha256': fingerprint(old), 'task': baseline}
            host.write(request_path, request)
            lease = prepare_lease(logs/(tag+'-owner.json'), request, request_path,
                                  logs/(tag+'-response.json'), nonce)
            queue.begin(baseline['task_id'])
            queue.bind_execution(baseline['task_id'], lease)
            queue.finish(baseline['task_id'], {'task_id': baseline['task_id'], 'passed': True})
            replace_method_experiment(run, path, root/'backup', source, target, old, new,
                                      method='eopdlm', previous_acceptance='old-acceptance')

            release_path = root/'code/releases'/target['release_id'][:16]
            host.__file__ = str(release_path/'scripts/run_experiment.py')
            args = ['run_experiment.py', 'train', '--resume', '--run-id', run.name, '--release', str(release_path),
                    '--reuse-ar-gsm8k', str(reuse)]
            new_plan = dict(old_plan, configuration_sha256=fingerprint(new))
            new_plan['tasks'] = [{k: v for k, v in baseline.items() if k not in
                                  ['selection', 'weight_selection', 'reuse_source']}, segment]
            with (patch.object(sys, 'argv', args), patch.object(host, 'experiment_queue_plan', return_value=new_plan),
                  patch.object(host, 'lock_until', return_value=nullcontext()), patch.object(host, 'wait_machine'),
                  patch.object(host, 'read_lease', wraps=host.read_lease) as read_lease,
                  patch.object(host, 'run_container', return_value={'task_id': segment['task_id'], 'passed': True}) as run_task,
                  patch('opd.application.resolve_weight', return_value=baseline['weight_selection']),
                  patch('opd.application.publish_experiment_summary'), redirect_stdout(io.StringIO())):
                host.main()
            self.assertEqual(read_lease.call_args.args[1]['configuration_sha256'], fingerprint(old))
            run_task.assert_called_once()
            self.assertEqual(run_task.call_args.args[3]['configuration_sha256'], fingerprint(new))
            self.assertEqual(json.loads(path.read_text(encoding='utf8'))['state'], 'completed')


class ContinuationTests(unittest.TestCase):
    def initial_fixture(self,root):
        root=Path(root);experiment=root/'formal';experiment.mkdir()
        runtime=ResidentRuntime(experiment/'dopd-top16');config=runtime.experiment
        old={'release_id':'old-release','configuration_sha256':fingerprint(config),'image':'same',
             'dependency_snapshots':{'mm':'unchanged'},'source_files':{'train.py':'old'}}
        new=dict(old,release_id='new-release',source_files={'train.py':'new'})
        runtime.run_identity.update(method='dopd-top16',code_sha256=fingerprint(old['source_files']),
                                    initial_weights_sha256=runtime.initial['sha256'])
        runtime.controller=RoundController(runtime,root/'handoff')
        runtime.controller.journal.begin_round()
        runtime.controller.journal.record_failure(ValueError('rollout metadata mismatch'))
        atomic_text(runtime.root/'manifest.json',json.dumps(dict(old,run_id=runtime.run_identity['run_id'])))
        task={'task_id':'dopd-top16-through-r0050','depends_on':[]};plan={'tasks':[task],'max_retries':2}
        path=root/'queue.json';queue=ExperimentQueue(path,plan,{'experiment_id':experiment.name,
            'configuration_sha256':fingerprint(config),'release_id':old['release_id']})
        queue.begin(task['task_id']);queue.fail(task['task_id'],'rollout metadata mismatch',transient=False)
        return experiment,path,runtime,old,new,queue

    def test_zero_update_repair_preserves_failure_and_replays_first_round(self):
        with tempfile.TemporaryDirectory() as root:
            experiment,path,runtime,old,new,queue=self.initial_fixture(root)
            before=json.loads((runtime.root/'controller.json').read_text())
            with self.assertRaisesRegex(ValueError,'queue boundary'):
                continue_experiment(experiment,path,old,new,runtime.experiment,previous_acceptance='old')
            queue.repair_retry('dopd-top16-through-r0050',after_attempt=1,
                               reason='fix metadata comparison',evidence={'cpu':'passed'})
            record=continue_experiment(experiment,path,old,new,runtime.experiment,previous_acceptance='old')
            continue_experiment(experiment,path,old,new,runtime.experiment,previous_acceptance='old')
            state=json.loads((runtime.root/'controller.json').read_text())
            self.assertIsNone(state['checkpoint']);self.assertEqual(state['pending'],before['pending'])
            self.assertEqual(state['last_error'],before['last_error'])
            self.assertTrue(json.loads(record.read_text())['applied'])
            self.assertEqual(json.loads(path.read_text())['tasks'],queue.state['tasks'])
            resumed=ResidentRuntime(runtime.root);resumed.run_identity=state['identity']
            controller=RoundController(resumed,Path(root)/'new-handoff',resume=True)
            resumed.controller=controller
            controller.run(stop_round=2)
            self.assertEqual(resumed.generated,[list(range(128)),list(range(128,256))])
            self.assertEqual(resumed.updated,list(range(1,33)))
            self.assertEqual(controller.journal.state['attempt'],3)
            self.assertEqual(controller.journal.state['abandoned_attempts'][0]['attempt'],1)
            self.assertEqual(controller.journal.state['completed_round'],2)

    def test_zero_update_migration_rejects_nonzero_or_published_state(self):
        for change in ['completed_round','optimizer_step','sample_position','save','weights','publication']:
            with self.subTest(change=change),tempfile.TemporaryDirectory() as root:
                experiment,path,runtime,old,new,queue=self.initial_fixture(root)
                queue.repair_retry('dopd-top16-through-r0050',after_attempt=1,reason='fixed',evidence={'cpu':'passed'})
                journal=runtime.root/'controller.json';state=json.loads(journal.read_text())
                if change in ['completed_round','optimizer_step','sample_position']:state[change]=1
                elif change=='save':state['pending']['save']={'full_root':'not-empty'}
                elif change=='weights':state['weights']['sha256']='updated'
                else:(runtime.root/'checkpoints/global_step_10').mkdir()
                atomic_text(journal,json.dumps(state));original=path.read_text()
                with self.assertRaises(ValueError):
                    continue_experiment(experiment,path,old,new,runtime.experiment,previous_acceptance='old')
                self.assertEqual(json.loads(journal.read_text()),state)
                self.assertEqual(path.read_text(),original)

    def test_checkpoint_identity_requires_each_admitted_same_checkpoint_link(self):
        original={'run_id':'same','code_sha256':'a'};middle=dict(original,code_sha256='b');last=dict(original,code_sha256='c')
        checkpoint={'checkpoint_id':'full90','progress':{'optimizer_step':1440,'run_identity':original}}
        links=[{'source_identity':original,'target_identity':middle,'checkpoint_id':'full90','optimizer_step':1440},
               {'source_identity':middle,'target_identity':last,'checkpoint_id':'full90','optimizer_step':1440}]
        self.assertEqual(checkpoint_source_identity(checkpoint,last,links),original)
        for broken in [links[:1],links[1:],[links[0],dict(links[1],checkpoint_id='other')],
                       [links[0],dict(links[1],optimizer_step=1456)],
                       [links[0],dict(links[1],target_identity=dict(last,run_id='other'))]]:
            with self.subTest(broken=broken),self.assertRaises(ValueError):
                checkpoint_source_identity(checkpoint,last,broken)

    def test_code_repair_before_first_update_reuses_unchanged_full_checkpoint(self):
        with tempfile.TemporaryDirectory() as root:
            experiment,queue_path,runtime,old,middle=self.fixture(root)
            first=continue_experiment(experiment,queue_path,old,middle,runtime.experiment,previous_acceptance='original')
            last=dict(middle,release_id='fixed-release',source_files={'train.py':'fixed'})
            before=json.loads((runtime.root/'controller.json').read_text());checkpoint=before['checkpoint']
            record=continue_experiment(experiment,queue_path,middle,last,runtime.experiment,previous_acceptance='middle')
            state=json.loads((runtime.root/'controller.json').read_text())
            self.assertEqual(state['checkpoint'],checkpoint)
            self.assertEqual(state['completed_round'],50);self.assertEqual(state['optimizer_step'],800)
            self.assertEqual(checkpoint_source_identity(checkpoint,state['identity'],state['continuations']),checkpoint['progress']['run_identity'])
            self.assertEqual([x['round'] for x in state['continuations']],[50,50])
            self.assertTrue(json.loads(first.read_text())['applied']);self.assertTrue(json.loads(record.read_text())['applied'])
            continue_experiment(experiment,queue_path,middle,last,runtime.experiment,previous_acceptance='middle')

    def test_repeated_continuation_retains_original_baseline_and_rejects_broken_chain(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            original={'release_id':'original','configuration_sha256':'same','image':'same',
                      'dependency_snapshots':{'mm':'same'},'source_files':{'train.py':'a'}}
            resident=dict(original,release_id='resident',source_files={'train.py':'b'})
            optimized=dict(original,release_id='optimized',source_files={'train.py':'c'})
            (root/'original-ar').mkdir()
            (root/'original-ar/manifest.json').write_text(json.dumps(dict(original,run_id='formal-original-ar')))
            for source,target,acceptance in [(original,resident,'original-acceptance'),
                                              (resident,optimized,'resident-acceptance')]:
                body={'schema_version':1,'applied':True,'identity':{'source_manifest':source,
                    'target_manifest':target,'previous_acceptance':acceptance}}
                (root/('continuation-'+target['release_id']+'.json')).write_text(json.dumps(body))
            self.assertEqual(continuation_sources(root,optimized),
                             [(resident,'resident-acceptance'),(original,'original-acceptance')])
            path=root/'continuation-resident.json';body=json.loads(path.read_text())
            path.unlink()
            with self.assertRaisesRegex(ValueError,'incomplete at the original AR'):
                continuation_sources(root,optimized)
            body['applied']=False;path.write_text(json.dumps(body))
            with self.assertRaisesRegex(ValueError,'incomplete'):
                continuation_sources(root,optimized)
            body['applied']=True;body['identity']['source_manifest']=optimized
            path.write_text(json.dumps(body))
            with self.assertRaisesRegex(ValueError,'incomplete'):
                continuation_sources(root,optimized)

    def fixture(self,root):
        root=Path(root);experiment=root/'formal';experiment.mkdir()
        runtime=ResidentRuntime(experiment/'opdlm-top16');config=runtime.experiment
        old={'release_id':'old-release','configuration_sha256':fingerprint(config),'image':'same',
             'dependency_snapshots':{'mm':'unchanged'},'source_files':{'train.py':'old'}}
        new=dict(old,release_id='new-release',source_files={'train.py':'new'})
        runtime.run_identity['code_sha256']=fingerprint(old['source_files'])
        runtime.controller=RoundController(runtime,root/'handoff');runtime.controller.run(stop_round=50)
        atomic_text(runtime.root/'manifest.json',json.dumps(dict(old,run_id=runtime.run_identity['run_id'])))
        task={'task_id':'through-r50','depends_on':[]};plan={'tasks':[task],'max_retries':2}
        path=root/'queue.json';queue=ExperimentQueue(path,plan,{'experiment_id':experiment.name,
            'configuration_sha256':fingerprint(config),'release_id':old['release_id']})
        queue.begin(task['task_id']);queue.finish(task['task_id'],{'task_id':task['task_id'],'passed':True})
        return experiment,path,runtime,old,new

    def test_code_continuation_preserves_full_state_and_survives_partial_admission(self):
        with tempfile.TemporaryDirectory() as root:
            experiment,queue_path,runtime,old,new=self.fixture(root);journal=runtime.root/'controller.json'
            original=journal.read_text();old_full=runtime.controller.journal.state['checkpoint']
            def interrupted(path,text):
                atomic_text(path,text)
                if Path(path)==runtime.root/'manifest.json':raise RuntimeError('injected admission gap')
            with patch('opd.release.atomic_text',side_effect=interrupted),self.assertRaisesRegex(RuntimeError,'admission gap'):
                continue_experiment(experiment,queue_path,old,new,runtime.experiment,previous_acceptance='old-acceptance')
            record=continue_experiment(experiment,queue_path,old,new,runtime.experiment,previous_acceptance='old-acceptance')
            state=json.loads(journal.read_text());self.assertEqual(state['checkpoint'],old_full)
            self.assertEqual(state['optimizer_step'],800);self.assertEqual(state['sample_position'],6400)
            self.assertEqual(state['identity']['code_sha256'],fingerprint(new['source_files']))
            self.assertEqual(json.loads(record.read_text())['changes'][1]['before'],json.loads(original))
            # Recovery from new publication before latest update must accept the
            # explicitly pinned old full; subsequent pruning must preserve it.
            store=CheckpointStore(runtime.root/'checkpoints',state['identity']);staging=store.begin(60)
            (staging/'state.bin').write_text('960');progress=dict(old_full['progress'],optimizer_step=960,
                sample_position=7680,run_identity=state['identity'])
            path,manifest=store.publish(staging,round_number=60,progress=progress,update_latest=False)
            store.recover_published(60,expected_progress=progress,previous_checkpoint=old_full)
            store.prune_rolling(path,protected_ids=[old_full['checkpoint_id']])
            self.assertTrue(Path(old_full['path']).exists())
            state.update(completed_round=61,optimizer_step=976,sample_position=7808)
            atomic_text(journal,json.dumps(state))
            continue_experiment(experiment,queue_path,old,new,runtime.experiment,previous_acceptance='old-acceptance')
            self.assertEqual(json.loads(journal.read_text())['completed_round'],61)

    def test_incomplete_evaluation_and_changed_semantics_are_not_admitted(self):
        with tempfile.TemporaryDirectory() as root:
            experiment,queue_path,runtime,old,new=self.fixture(root)
            changed=dict(new,dependency_snapshots={'mm':'changed'})
            with self.assertRaisesRegex(ValueError,'unchanged'):
                continue_experiment(experiment,queue_path,old,changed,runtime.experiment,previous_acceptance='old')
            journal=runtime.root/'controller.json';state=json.loads(journal.read_text())
            state['evaluations'][0]['state']='pending';atomic_text(journal,json.dumps(state))
            with self.assertRaisesRegex(ValueError,'unfinished evaluation'):
                continue_experiment(experiment,queue_path,old,new,runtime.experiment,previous_acceptance='old')

    def test_saved_round80_reconciles_interrupted_segment_without_completing_round100(self):
        with tempfile.TemporaryDirectory() as root:
            experiment,queue_path,runtime,old,new=self.fixture(root)
            runtime.controller.run(stop_round=80)
            runtime.controller.journal.begin_round()  # Stop after full80, during next rollout.
            value=json.loads(queue_path.read_text());task={'task_id':'through-r100','depends_on':['through-r50']}
            value['plan']['tasks'].append(task)
            value['tasks'].append({'spec':task,'state':'pending','attempts':[],'result':None})
            atomic_text(queue_path,json.dumps(value))
            queue=ExperimentQueue(queue_path,value['plan'],value['identity'],resume=True)
            queue.begin(task['task_id']);queue.fail(task['task_id'],'authorized saved-boundary stop',transient=False)
            with self.assertRaisesRegex(ValueError,'queue boundary'):
                continue_experiment(experiment,queue_path,old,new,runtime.experiment,previous_acceptance='old')
            self.assertTrue(queue.fail(task['task_id'],'authorized saved-boundary stop',transient=True,recovery=True))
            with self.assertRaisesRegex(ValueError,'complete full-state boundary'):
                continue_experiment(experiment,queue_path,old,new,runtime.experiment,previous_acceptance='old')
            runtime.controller.journal.abandon_unpublished('authorized saved-boundary stop')
            continue_experiment(experiment,queue_path,old,new,runtime.experiment,previous_acceptance='old')
            admitted=json.loads(queue_path.read_text());row=admitted['tasks'][-1]
            self.assertEqual(row['state'],'pending');self.assertIsNone(row['result'])
            self.assertEqual(row['attempts'],[{'number':1,'state':'failed','error':'authorized saved-boundary stop'}])
            state=json.loads((runtime.root/'controller.json').read_text())
            self.assertEqual(state['completed_round'],80);self.assertEqual(state['optimizer_step'],1280)
            self.assertEqual(state['sample_position'],10240);self.assertIsNone(state['pending'])


if __name__=='__main__':unittest.main()
