"""Durable serial experiment queue, shared by the host and verl runtime entry.

The host holds the existing machine scheduler lock for one task at a time.
The runtime implements each task with the actual verl trainers and workers.
"""
import copy
import json
from pathlib import Path

from .checkpoint import atomic_text
from .config import fingerprint


class ExperimentQueue:
    def __init__(self, path, plan, identity, *, resume=False):
        self.path = Path(path)
        self.identity = copy.deepcopy(identity)
        self.plan = copy.deepcopy(plan)
        seen = set()
        for task in plan['tasks']:
            if task['task_id'] in seen or not set(task['depends_on']) <= seen:
                raise ValueError('Queue tasks must be unique and topologically ordered')
            seen.add(task['task_id'])
        if self.path.exists():
            if not resume:
                raise FileExistsError('Existing queue requires explicit resume')
            self.state = json.loads(self.path.read_text(encoding='utf8'))
            if self.state['identity'] != identity or self.state['plan'] != plan:
                raise ValueError('Queue release, configuration, assets or dependency plan changed')
        else:
            if resume:
                raise FileNotFoundError('No queue to resume')
            self.state = {'schema_version': 1, 'identity': identity, 'plan': plan, 'state': 'ready',
                'tasks': [{'spec': task, 'state': 'pending', 'attempts': [], 'result': None} for task in plan['tasks']]}
            self._write()
        self._validate()

    def _validate(self):
        if self.state['schema_version'] != 1 or [t['spec'] for t in self.state['tasks']] != self.plan['tasks']:
            raise ValueError('Persisted queue spec changed')
        completed = set(); running = 0
        for row in self.state['tasks']:
            if row['state'] not in ['pending', 'running', 'paused', 'completed']:
                raise ValueError('Unknown queue task state')
            for repair in row.get('repairs', []):
                number = repair['after_attempt']
                if (not isinstance(number, int) or not 1 <= number <= len(row['attempts'])
                        or not repair.get('reason') or not repair.get('evidence')
                        or repair['attempt_sha256'] != fingerprint(repair['failed_attempt'])
                        or repair['failed_attempt']['number'] != number
                        or repair['failed_attempt']['state'] not in ['failed','interrupted']
                        or repair['failed_attempt'].get('execution') != row['attempts'][number-1].get('execution')):
                    raise ValueError('Repair retry no longer matches the preserved failed attempt')
            if len({r['after_attempt'] for r in row.get('repairs', [])}) != len(row.get('repairs', [])):
                raise ValueError('Duplicate repair retry')
            if row['state'] in ['running', 'completed'] and not set(row['spec']['depends_on']) <= completed:
                raise ValueError('Queue task ran before its dependencies completed')
            if row['state'] == 'completed':
                if row['result'] is None or fingerprint(row['result']['value']) != row['result']['sha256']:
                    raise ValueError('Completed task receipt changed')
                completed.add(row['spec']['task_id'])
            running += row['state'] == 'running'
        if running > 1:
            raise ValueError('Only one full-machine task can run')

    def _write(self):
        atomic_text(self.path, json.dumps(self.state, ensure_ascii=False, indent=2, allow_nan=False) + '\n')

    def recover_interrupted(self,recover_result=None):
        """Count a crashed task as an attempt, then resume its own durable state."""
        for row in self.state['tasks']:
            if row['state']!='completed' and row['attempts']:
                if recover_result is not None:
                    try:result=recover_result(row['spec'],row['attempts'][-1].get('execution'))
                    except BaseException as exc:
                        self.fail(row['spec']['task_id'],repr(exc),transient=False,recovery=True);raise
                    if result is not None:
                        self.finish(row['spec']['task_id'],result,recovery=True);continue
            if row['state'] == 'running':
                row['attempts'][-1].update(state='interrupted', error='host/runtime process interrupted')
                row['state'] = 'pending' if len(row['attempts']) < self._attempt_limit(row) else 'paused'
        self.state['state'] = ('completed' if all(t['state']=='completed' for t in self.state['tasks']) else
                               'paused' if any(t['state']=='paused' for t in self.state['tasks']) else 'ready')
        self._write()

    def next_task(self):
        self._validate()
        row = next((t for t in self.state['tasks'] if t['state'] != 'completed'), None)
        if row is not None and row['state'] != 'pending':
            raise RuntimeError('Queue is paused or a task is still running')
        return copy.deepcopy(row['spec']) if row else None

    def begin(self, task_id):
        task = self.next_task()
        if task is None or task['task_id'] != task_id:
            raise ValueError('Task is not the next ready dependency')
        row = self._row(task_id)
        if len(row['attempts']) >= self._attempt_limit(row):
            raise RuntimeError('Finite queue retry budget exhausted')
        number = len(row['attempts']) + 1
        row['attempts'].append({'number': number, 'state': 'running'})
        row['state'] = 'running'; self.state['state'] = 'running'; self._write()
        return number

    def finish(self, task_id, result, *, recovery=False):
        row = self._row(task_id)
        record = {'value': copy.deepcopy(result), 'sha256': fingerprint(result)}
        if row['state'] == 'completed':
            if row['result'] != record:
                raise ValueError('Completed queue task cannot change')
            return
        if row['state'] != 'running' and not (recovery and row['attempts'] and row['state'] in ['pending','paused']):
            raise ValueError('Cannot finish a task that was not started')
        if result.get('task_id') != task_id or result.get('passed') is not True:
            raise ValueError('Runtime returned a different or incomplete task')
        row.update(state='completed', result=record)
        row['attempts'][-1]['state'] = 'completed'
        self.state['state'] = 'completed' if all(t['state'] == 'completed' for t in self.state['tasks']) else 'ready'
        self._validate(); self._write()

    def bind_execution(self,task_id,execution):
        row=self._row(task_id)
        if row['state']!='running':raise ValueError('Only an active task can own a container intent')
        attempt=row['attempts'][-1]
        if 'execution' in attempt and attempt['execution']!=execution:
            raise ValueError('An attempt cannot adopt a different container intent')
        attempt['execution']=copy.deepcopy(execution);self._write()

    def fail(self, task_id, error, *, transient, recovery=False):
        row = self._row(task_id)
        if (row['state']!='running' and not (recovery and row['state'] in ['pending','paused'])) or not row['attempts']:
            raise ValueError('Cannot fail an inactive task')
        retry = transient and len(row['attempts']) < self._attempt_limit(row)
        row['attempts'][-1].update(state='failed', error=str(error))
        row['state'] = 'pending' if retry else 'paused'
        self.state['state'] = 'ready' if retry else 'paused'; self._write()
        return retry

    def _attempt_limit(self, row):
        repairs = row.get('repairs', [])
        return repairs[-1]['after_attempt']+1 if repairs else self.plan['max_retries']+1

    def repair_retry(self, task_id, *, after_attempt, reason, evidence):
        """Operator-only: admit one repaired attempt, retaining the failure and budget.

        The caller holds the owner/machine locks and verifies the repair evidence
        and released resources. Automatic recovery never calls this method.
        """
        self._validate(); row = self._row(task_id)
        if (row['state'] != 'paused' or len(row['attempts']) != after_attempt
                or row['attempts'][-1]['state'] not in ['failed', 'interrupted']
                or any(r['after_attempt'] == after_attempt for r in row.get('repairs', []))
                or not isinstance(reason, str) or not reason.strip()
                or not isinstance(evidence, dict) or not evidence):
            raise ValueError('Repair retry requires the current paused failed attempt and evidence')
        row.setdefault('repairs', []).append({'after_attempt':after_attempt, 'reason':reason,
            'evidence':copy.deepcopy(evidence), 'failed_attempt':copy.deepcopy(row['attempts'][-1]),
            'attempt_sha256':fingerprint(row['attempts'][-1])})
        row['state'] = 'pending'; self.state['state'] = 'ready'
        self._validate(); self._write()

    def _row(self, task_id):
        return next(row for row in self.state['tasks'] if row['spec']['task_id'] == task_id)

    def verify_completed(self, verify_result):
        """Verify referenced summaries/controller state before reusing completion."""
        self._validate()
        for row in self.state['tasks']:
            if row['state'] == 'completed':
                verify_result(row['spec'], row['result']['value'])
