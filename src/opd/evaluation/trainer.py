"""Independent evaluation controller using the same verl resource/worker path."""
import json
from pathlib import Path

from verl.single_controller.ray import RayWorkerGroup, ResourcePoolManager
from verl.trainer.ppo.utils import Role

from opd.config import fingerprint
from opd.metrics import append_event
from opd.trainer import OPDTrainer, write_json


class EvaluationTrainer(OPDTrainer):
    def __init__(self, experiment, run_root, *, tokenizer_path, method, round_number=0, optimizer_step=0,diagnostic=False,resume=False,
                 reuse_source=None):
        self.experiment = experiment; self.root = Path(run_root); self.method = method
        self.diagnostic = diagnostic; self.round_number = round_number
        self.reuse_source = Path(reuse_source).resolve(strict=True) if reuse_source else None
        for name in ['logs', 'eval']: (self.root/name).mkdir(exist_ok=True)
        self.runtime_manifest = json.loads((self.root/'manifest.json').read_text())
        self.run_id = self.runtime_manifest['run_id']; self.initial = {'root': str(Path(tokenizer_path).resolve())}
        self.completed_updates = optimizer_step; self.phase_pool = None; self.phase_group = None
        self.resource_release_failed = False; self.phase_number = 0
        self.run_identity = {'run_id': self.run_id, 'method': method, 'diagnostic': diagnostic,
            'round': round_number, 'configuration_sha256': fingerprint(experiment),
            'optimizer_step':optimizer_step,
            'code_sha256': fingerprint(self.runtime_manifest['source_files']), 'image': self.runtime_manifest['image'],
            'tokenizer_path': self.initial['root'], 'kind': 'independent_evaluation'}
        identity_file = self.root/'identity.json'
        if identity_file.exists():
            if not resume or json.loads(identity_file.read_text()) != self.run_identity:
                raise ValueError('Independent evaluation resume identity changed or resume was not requested')
        elif resume:
            raise FileNotFoundError('Independent evaluation has no identity to resume')
        else:
            write_json(identity_file, self.run_identity)
            write_json(self.root/'effective-config.json', experiment)
        state_path = self.root/'state.json'
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if state['run_identity'] != self.run_identity:
                raise ValueError('Independent evaluator state belongs to another run')
            self.phase_number = state['phase_sequence']
        self.resource_pool_manager = ResourcePoolManager({'opd_stage': [16]}, {Role.ActorRollout: 'opd_stage'})
        self.ray_worker_group_cls = RayWorkerGroup
        self.report = {'run_id': self.run_id, 'method': method, 'diagnostic': diagnostic,
                       'formal_training': False, 'phases': [], 'updates': [], 'run_identity': self.run_identity}

    def _state(self, phase):
        self._phase = phase
        state = {'phase': phase, 'run_identity': self.run_identity, 'phase_sequence': self.phase_number}
        write_json(self.root/'state.json', state)
        return state

    def _next_phase_number(self, phase):
        self.phase_number += 1; self._state(phase)
        return self.phase_number

    def _emit_metric(self, event):
        append_event(self.root/'metrics.jsonl', dict(event, round=self.round_number, diagnostic=self.diagnostic))
