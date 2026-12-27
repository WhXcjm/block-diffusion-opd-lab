"""Check host and parent startup grants before importing the CPU verifier."""
import json
import os
from pathlib import Path
import sys

from opd.host_resources import assert_start_permitted


request=json.loads(Path(sys.argv[1]).read_text())
assert_start_permitted(request)
if request['task']['kind']!='verifier':raise ValueError('Expected an owned CPU verifier request')
os.execv(sys.executable,[sys.executable,'/workspace/scripts/verify_rollouts.py',request['verifier_request'],
                       '--response-file',request['verifier_output']])
