"""Container entry for one task from the persistent host scheduler."""
import json
from pathlib import Path
import sys
import traceback

from opd.checkpoint import atomic_text
from opd.host_resources import assert_start_permitted


def main():
    request = json.loads(Path(sys.argv[1]).read_text())
    try:
        assert_start_permitted(request)
        from opd.application import execute_task
        result = execute_task(request)
    except BaseException as exc:
        atomic_text(request['response_file'], json.dumps({'task_id': request['task']['task_id'],
            'passed': False, 'error_type': type(exc).__name__, 'error': str(exc)})+'\n')
        traceback.print_exc(); raise
    atomic_text(request['response_file'], json.dumps(result, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__': main()
