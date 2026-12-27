"""Real CPU collectives check local IO failure propagation without NPU work."""
from datetime import timedelta
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest


def rank_main(rank, port, directory, mode):
    import torch.distributed as dist
    from opd.backends.mindspeed_mm.control import local_phase
    address = f'tcp://127.0.0.1:{port}'
    if os.name == 'nt':
        address += '?use_libuv=0'
    dist.init_process_group('gloo',init_method=address,rank=rank,world_size=2,
                            timeout=timedelta(seconds=3))
    if rank==1 and mode=='rank_exit':os._exit(7)
    start=time.monotonic();error=None
    try:
        def local_io():
            if rank==1:raise OSError('injected rank-local checkpoint write failure')
            return 'local IO completed'
        local_phase(dist.group.WORLD,'checkpoint_write',local_io)
    except Exception as exc:error=str(exc)
    Path(directory,f'rank-{rank}.json').write_text(json.dumps({'error':error,'seconds':time.monotonic()-start}))
    if not error:raise RuntimeError('Expected collective failure was silently ignored')


@unittest.skipUnless(importlib.util.find_spec('torch'),'Failure propagation checks require the pinned Torch runtime')
class DistributedCheckpointFailureTests(unittest.TestCase):
    def run_case(self, mode):
        with tempfile.TemporaryDirectory() as directory:
            with socket.socket() as listener:
                listener.bind(('127.0.0.1',0));port=listener.getsockname()[1]
            processes=[subprocess.Popen([sys.executable,__file__,'--rank-test',str(rank),str(port),directory,mode],
                stdout=subprocess.PIPE,stderr=subprocess.PIPE) for rank in [0,1]]
            try:
                results=[p.communicate(timeout=20) for p in processes]
                self.assertEqual(processes[0].returncode,0,results[0])
                self.assertEqual(processes[1].returncode,7 if mode=='rank_exit' else 0,results[1])
                rows=[json.loads(Path(directory,f'rank-{r}.json').read_text()) for r in ([0] if mode=='rank_exit' else [0,1])]
                self.assertTrue(all(r['seconds']<10 and r['error'] for r in rows))
                if mode=='local_error':
                    self.assertTrue(all('rank-local checkpoint write failure' in r['error'] and "'rank': 1" in r['error'] for r in rows))
            finally:
                for p in processes:
                    if p.poll() is None:p.kill();p.wait()

    def test_local_io_failure_reaches_all_ranks(self):self.run_case('local_error')
    def test_disappearing_rank_does_not_leave_peer_waiting_forever(self):self.run_case('rank_exit')


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--rank-test':rank_main(int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],sys.argv[5])
    else:unittest.main()
