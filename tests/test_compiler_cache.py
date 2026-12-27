from contextlib import contextmanager
import multiprocessing
import os
import sys
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace,ModuleType
import unittest
from unittest.mock import patch

from opd.backends.vllm_ascend.compiler_cache import install_launcher_cache_guard,observation


def unsafe_cached_compile(root):
    """Reproduce the pinned header-before-gch publication ordering on CPU."""
    root=Path(root)
    if not (root/'header').exists():
        (root/'header').write_text('published')
        time.sleep(.15)
        (root/'gch').write_text('complete')
    if not (root/'gch').exists():raise RuntimeError('consumer saw incomplete precompiled header')
    return 'loaded'


def compile_child(root,start,results):
    driver=SimpleNamespace(make_npu_launcher_stub=unsafe_cached_compile)
    install_launcher_cache_guard(driver,root);start.wait(5)
    try:results.put(driver.make_npu_launcher_stub(root))
    except BaseException as exc:results.put(repr(exc))


class CompilerCacheTests(unittest.TestCase):
    def test_install_binds_the_registered_dynamic_launcher_namespace(self):
        namespace={'__name__':'ascend'}
        exec(compile('def make_npu_launcher_stub(*args): return "native.so"\n'
            'class NPULauncher:\n def __init__(self): self.result=make_npu_launcher_stub()\n'
            'class Driver:\n def __init__(self): self.launcher_cls=NPULauncher\n',__file__,'exec'),namespace)
        module=ModuleType('triton.backends');module.backends={'ascend':SimpleNamespace(driver=namespace['Driver'])}
        original=namespace['make_npu_launcher_stub']
        @contextmanager
        def locked(*args):yield
        with tempfile.TemporaryDirectory() as root,patch.dict(sys.modules,{'triton.backends':module}),\
                patch('opd.backends.vllm_ascend.compiler_cache.lock_until',locked):
            install_launcher_cache_guard(cache_root=root)
            self.assertIsNot(namespace['make_npu_launcher_stub'],original)
            self.assertEqual(namespace['Driver']().launcher_cls().result,'native.so')
            self.assertEqual(observation()['calls'],1)

    @unittest.skipUnless(os.name=='posix','Cross-process flock is verified on the Linux host')
    def test_two_consumers_never_observe_partial_header(self):
        with tempfile.TemporaryDirectory() as root:
            ctx=multiprocessing.get_context('spawn');start=ctx.Event();results=ctx.Queue()
            jobs=[ctx.Process(target=compile_child,args=(root,start,results)) for _ in range(2)]
            try:
                for job in jobs:job.start()
                start.set();self.assertEqual([results.get(timeout=10) for _ in jobs],['loaded','loaded'])
                for job in jobs:job.join(10);self.assertEqual(job.exitcode,0)
            finally:
                for job in jobs:
                    if job.is_alive():job.terminate();job.join()

    def test_guard_is_idempotent_and_timeout_does_not_call_compiler(self):
        calls=[]
        def compiler(*args):calls.append(args);return 'cached.so'
        driver=SimpleNamespace(make_npu_launcher_stub=compiler)
        with tempfile.TemporaryDirectory() as root:
            install_launcher_cache_guard(driver,root);first=driver.make_npu_launcher_stub
            install_launcher_cache_guard(driver,root);self.assertIs(first,driver.make_npu_launcher_stub)
            with patch('opd.backends.vllm_ascend.compiler_cache.lock_until',side_effect=TimeoutError('bounded')):
                with self.assertRaises(TimeoutError):driver.make_npu_launcher_stub('header','wrapper')
            self.assertEqual(calls,[]);self.assertEqual(observation()['failures'],1)
            @contextmanager
            def locked(*args):yield
            with patch('opd.backends.vllm_ascend.compiler_cache.lock_until',locked):
                self.assertEqual(driver.make_npu_launcher_stub('header','wrapper'),'cached.so')
            self.assertEqual(calls,[('header','wrapper')]);self.assertEqual(observation()['calls'],1)


if __name__=='__main__':unittest.main()
