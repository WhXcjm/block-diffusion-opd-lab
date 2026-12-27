import ast
from pathlib import Path
import unittest
from unittest.mock import patch
from types import ModuleType
import importlib.util
import sys

from opd.backends.mindspeed_mm.environment import training_environment
from opd.runtime_imports import isolate_controller_imports,TRAINING_ONLY_PACKAGES


class RuntimeEnvironmentTests(unittest.TestCase):
    def test_controller_and_worker_optional_imports_are_explicitly_unavailable(self):
        with patch.dict(sys.modules,{name:None for name in TRAINING_ONLY_PACKAGES}):
            isolate_controller_imports();isolate_controller_imports()
            for name in TRAINING_ONLY_PACKAGES:
                self.assertIsNone(importlib.util.find_spec(name))
                with self.assertRaises(ModuleNotFoundError):__import__(name)

    def test_isolation_refuses_to_hide_an_already_imported_native_backend(self):
        with patch.dict(sys.modules,{'mindspeed':ModuleType('mindspeed')}):
            with self.assertRaisesRegex(RuntimeError,'before process isolation'):isolate_controller_imports()

    def test_mm_child_paths_are_added_without_mutating_controller_environment(self):
        controller={'PYTHONPATH':'/workspace/src:/cann','RANK':'7'}
        child=training_environment(controller,'/project')
        self.assertEqual(controller,{'PYTHONPATH':'/workspace/src:/cann','RANK':'7'})
        expected=[str(Path('/project')/'code'/name) for name in ['MindSpeed-MM','MindSpeed','Megatron-LM']]
        self.assertEqual(child['PYTHONPATH'].split(':'),expected+['/workspace/src','/cann'])
        self.assertEqual(child['RANK'],'7')
        self.assertEqual(training_environment(child,'/project'),child)

    def test_real_child_launch_sites_apply_the_separate_environment(self):
        tree=ast.parse((Path(__file__).parents[1]/'src/opd/workers.py').read_text())
        worker=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='TrainingWorker')
        methods = {node.name: node for node in worker.body if isinstance(node, ast.FunctionDef)}
        self.assertNotIn('_run_child', methods)
        calls = [n for n in ast.walk(methods['initialize_backend']) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name) and n.func.id == 'training_environment']
        self.assertEqual(len(calls), 1)


if __name__=='__main__':unittest.main()
