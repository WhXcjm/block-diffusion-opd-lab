"""Terminate a training child if its owning verl/Ray worker disappears."""
import ctypes
import os
import signal


def bind_parent_lifetime():
    expected=int(os.environ['OPD_OWNER_PID'])
    if os.name!='posix' or expected<=1 or os.getppid()!=expected:
        raise RuntimeError('Training subprocess must have its declared live verl owner')
    libc=ctypes.CDLL(None,use_errno=True)
    if libc.prctl(1,signal.SIGTERM)!=0:raise OSError(ctypes.get_errno(),'Cannot bind training subprocess lifetime')
    if os.getppid()!=expected:os.kill(os.getpid(),signal.SIGTERM)
