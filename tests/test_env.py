"""Check host settings and the frozen configuration consumed inside containers."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from opd.config import fingerprint, load
from opd.env import environment, expand, npu_devices

ROOT = Path(__file__).resolve().parents[1]


class EnvironmentTests(unittest.TestCase):
    def test_local_file_and_process_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / '.env.local'
            path.write_text('# settings\nOPD_PROJECT_ROOT="/srv/with spaces"\n'
                            'OPD_DOCKER_IMAGE=local-image\nOPD_PIP_INDEX_URL=https://example.org/simple\n',
                            encoding='utf8')
            with patch.dict(os.environ, {'OPD_PROJECT_ROOT': '/srv/override'}, clear=True), \
                    patch('opd.env.getpass.getuser', return_value='tester'):
                values = environment(directory)
                self.assertNotIn('OPD_DOCKER_IMAGE', os.environ)
            self.assertEqual(values['OPD_PROJECT_ROOT'], '/srv/override')
            self.assertEqual(values['OPD_DOCKER_IMAGE'], 'local-image')
            self.assertEqual(values['OPD_PIP_INDEX_URL'], 'https://example.org/simple')
            self.assertEqual(values['OPD_CONTAINER_USER'], 'tester')
            self.assertEqual(npu_devices(values['OPD_NPU_DEVICES']), list(map(str, range(16))))

    def test_placeholder_is_data_and_missing_variables_fail(self):
        value = {'paths': ['$' + '{ROOT}/models']}
        self.assertEqual(expand(value, {'ROOT': 'a: b # c'}), {'paths': ['a: b # c/models']})
        with self.assertRaisesRegex(ValueError, 'ROOT'):
            expand(value, {})

    def test_snapshot_preserves_host_configuration(self):
        with patch.dict(os.environ, {'OPD_PROJECT_ROOT': '/srv/demo'}):
            config = load(ROOT / 'configs/experiment.example.yaml')
        self.assertEqual(config['project_root'], '/srv/demo')
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory) / 'resolved-config.json'
            snapshot.write_text(json.dumps(config), encoding='utf8')
            with patch.dict(os.environ, {'OPD_PROJECT_ROOT': '/different'}):
                self.assertEqual(fingerprint(load(snapshot)), fingerprint(config))

    def test_device_assignment_rejects_incomplete_or_duplicate_sets(self):
        self.assertEqual(npu_devices('7, 2', count=2), ['7', '2'])
        for value in ('7,7', '7', 'a,1', '0,01', '0,1,2'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                npu_devices(value, count=2)

    def test_image_receives_reserved_ports_and_only_the_project_assets(self):
        import importlib.util
        import sys
        import time
        from types import SimpleNamespace

        spec = importlib.util.spec_from_file_location('application_launcher', ROOT / 'scripts/run_experiment.py')
        host = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'fcntl': SimpleNamespace(), 'verifier_host': SimpleNamespace(run_pending_verifiers=None)}):
            spec.loader.exec_module(host)
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                run = root / 'runs' / 'visopd'
                run.mkdir(parents=True)
                host.ROOT = root
                devices = ','.join(str(i) for i in reversed(range(16)))
                host.SETTINGS = {'OPD_CONTAINER_USER': 'trainer', 'OPD_NPU_DEVICES': devices}
                host.call = lambda *args: '[{"Config":{"Env":[]}}]'
                host.os = SimpleNamespace(getuid=lambda: 1000, getgid=lambda: 1000)
                host.Path = lambda path: (SimpleNamespace(stat=lambda: SimpleNamespace(st_gid=100))
                                          if path == '/dev/davinci_manager' else Path(path))
                release = {'release_id':'fixture', 'image':'fixture', 'dependencies':{}}
                request = {'task':{'task_id':'t1', 'kind':'training_segment', 'method':'visopd'},
                           'run_id':'test', 'run_root':str(run), 'runtime_manifest':release,
                           'configuration_sha256':'fixture'}
                # Stop before creating a lease, a container or a process.
                with patch.object(host, 'prepare_lease', side_effect=InterruptedError), self.assertRaises(InterruptedError):
                    host.run_container(root / 'release', release, {'resources':{'npu_count':16}}, request,
                                       deadline=time.monotonic()+60, queue=None)
                command = json.loads(next((run / 'logs').glob('*-command.json')).read_text())
                self.assertEqual(command[command.index('--sysctl')+1], 'net.ipv4.ip_local_reserved_ports=60000-60031')
                self.assertIn('ASCEND_RT_VISIBLE_DEVICES='+devices, command)
                self.assertIn('USER=trainer', command)
                self.assertIn('OPD_PROJECT_ROOT='+str(root), command)
                self.assertEqual([arg for arg in command if '/assets' in arg],
                                 [f'type=bind,src={root}/assets,dst={root}/assets,readonly'])
