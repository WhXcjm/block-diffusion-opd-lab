"""Serialize the pinned Ascend launcher's non-atomic precompiled header cache."""
import functools
import hashlib
import inspect
from pathlib import Path
import time

from opd.host_resources import lock_until

_state=None


def install_launcher_cache_guard(driver=None,cache_root=None):
    global _state
    if driver is None:
        # Triton discovers backends with spec_from_file_location('ascend',...).
        # Importing triton.backends.ascend.driver creates a different module.
        # Bind the namespace actually used by the registered launcher class.
        from triton.backends import backends
        namespace=backends['ascend'].driver.__init__.__globals__
        if namespace['NPULauncher'].__init__.__globals__ is not namespace:
            raise RuntimeError('Unexpected pinned Ascend launcher namespace')
    else:namespace=vars(driver)
    original=namespace['make_npu_launcher_stub']
    if hasattr(original,'_opd_cache_guard'):
        _state=original._opd_cache_guard;return observation()
    if cache_root is None:
        cache_root=Path(namespace['get_cache_manager']('0'*64).cache_dir).parent
    cache_root=Path(cache_root).resolve();cache_root.mkdir(parents=True,exist_ok=True)
    lock_path=cache_root/'.opd-launcher.lock'
    source=Path(inspect.getfile(original))
    state={'enabled':True,'lock_path':str(lock_path),'timeout_seconds':180,
           'upstream_source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
           'calls':0,'wait_seconds':0.0,'failures':0}

    @functools.wraps(original)
    def guarded(*args,**kwargs):
        began=time.monotonic()
        try:
            # The upstream function publishes precompiled.h before compiling
            # its .gch in place. Hold one cross-process lock over that complete
            # operation AND consumers, so no worker can load a partial .gch.
            with lock_until(lock_path,began+state['timeout_seconds']):
                state['wait_seconds']+=time.monotonic()-began;state['calls']+=1
                return original(*args,**kwargs)
        except BaseException:
            state['failures']+=1;raise
    guarded._opd_cache_guard=state
    namespace['make_npu_launcher_stub']=guarded;_state=state
    return observation()


def observation():
    return dict(_state) if _state is not None else {'enabled':False}
