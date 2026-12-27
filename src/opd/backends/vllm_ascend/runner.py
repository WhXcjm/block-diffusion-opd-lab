"""NPUModelRunner extension dispatched by native vLLM EngineCore/Executor."""
import inspect
import time

import torch
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.workspace import init_workspace_manager
from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
from vllm_ascend.worker.worker import NPUWorker

from .diffusion import BlockDiffusionRunner
from .sampling import reveal_batch


class OPDNPUWorker(NPUWorker):
    def init_device(self):
        # Same initialization as pinned NPUWorker.init_device; its runner
        # constructor is the extension point needed for diffusion execution.
        if self.use_v2_model_runner:
            raise RuntimeError('This pinned OPD extension targets the V1 Ascend runner')
        self.device = self._init_device()
        init_workspace_manager(self.device, 1)
        self.model_runner = OPDNPUModelRunner(self.vllm_config, self.device)


class OPDNPUModelRunner(NPUModelRunner):
    @torch.inference_mode()
    def execute_model(self, scheduler_output, intermediate_tensors=None):
        if not hasattr(self, 'opd_states'):
            self.opd_states, self.opd_audits = {}, {}
            self.opd_runner = BlockDiffusionRunner(self)
        for request_id in scheduler_output.finished_req_ids:
            state = self.opd_states.pop(request_id, None)
            if state is not None and not state['audit']['finished']:
                self.opd_audits.pop(state['audit']['audit_id'], None)
        actions = getattr(scheduler_output, 'opd_actions', None)
        if not actions:
            previous_context = getattr(self.model,'_opd_metric_context',None)
            self.model._opd_metric_context = {'scope':'ar','phase':'forward',
                'requests':len(scheduler_output.num_scheduled_tokens),'input_positions':scheduler_output.total_num_scheduled_tokens}
            try:
                return super().execute_model(scheduler_output, intermediate_tensors)
            finally:
                self.model._opd_metric_context = previous_context
        if intermediate_tensors is not None:
            raise RuntimeError('The verified OPD runner uses PP=1')
        started = time.monotonic()
        for action in actions:
            request_id, options = action['request_id'], action['options']
            if options['weight_version'] != getattr(self, '_opd_weight_version', None):
                raise RuntimeError('Native diffusion request uses unacknowledged weights')
            if request_id not in self.opd_states:
                audit = {'request_id': request_id, 'audit_id': options['audit_id'],
                    'prompt_ids': list(action['prompt_ids']), 'seed': action['seed'],
                    'weight_version': options['weight_version'], 'raw_tokens': [], 'first_reveal': [],
                    'first_block_trace': [], 'allocated_prefill_seconds': 0.0,
                    'allocated_generation_seconds': 0.0, 'scheduled_steps': 0, 'finished': False,
                    'call_stack': [{'function': f.function, 'file': f.filename} for f in inspect.stack()[:12]]}
                self.opd_audits[options['audit_id']] = audit
                self.opd_states[request_id] = {'generator': torch.Generator(device=self.device).manual_seed(action['seed']),
                    'audit': audit, 'prompt_length': len(action['prompt_ids']), 'arrival': started}
            self.opd_states[request_id]['audit']['scheduled_steps'] += 1
        phase = actions[0]['phase']
        if any(a['phase'] != phase for a in actions):
            raise RuntimeError('Each OPD step must have one execution phase')
        if phase == 'prefill':
            self.opd_runner._forward([a['prompt_ids'][a['start']:a['start']+a['count']] for a in actions],
                [a['start'] for a in actions], [a['pages'] for a in actions], prefill=True, logits=False,metric_scope='native_diffusion')
            generated = [[] for _ in actions]
        else:
            generated = self._denoise_actions(actions)
        torch.npu.synchronize()
        duration = time.monotonic()-started
        for action in actions:
            state = self.opd_states[action['request_id']]
            state['audit']['allocated_prefill_seconds' if phase == 'prefill' else 'allocated_generation_seconds'] += duration/len(actions)
            if state['audit']['finished']:
                state['audit']['request_latency_seconds'] = time.monotonic()-state['arrival']
        ids = [a['request_id'] for a in actions]
        return ModelRunnerOutput(req_ids=ids, req_id_to_index={r:i for i,r in enumerate(ids)},
            sampled_token_ids=generated, logprobs=None, prompt_logprobs_dict={}, pooler_output=[])

    def _denoise_actions(self, actions):
        canvas = [[151669]*a['count'] for a in actions]
        reveals = [[0]*a['count'] for a in actions]
        commits = []
        for action in actions:
            previous = self.opd_states[action['request_id']].get('pending_commit')
            if previous is not None:
                if (previous['start']+len(previous['tokens']) != action['start']
                        or previous['pages'] != action['pages']):
                    raise RuntimeError('Deferred commit no longer matches the native request position/pages')
                commits.append(previous)
        for step in range(1, 5):
            pending = [i for i,x in enumerate(canvas) if 151669 in x]
            if not pending:
                break
            # Each previous block and next MASK block is a separate TND query
            # with its own visible KV length. All disjoint slots are written
            # before attention: the next block sees the committed predecessor,
            # while the predecessor cannot see the next block. This combines
            # two model calls without widening either block's attention.
            prefix = commits if step == 1 else []
            scores = self.opd_runner._forward([p['tokens'] for p in prefix]+[canvas[i] for i in pending],
                [p['start'] for p in prefix]+[actions[i]['start'] for i in pending],
                [p['pages'] for p in prefix]+[actions[i]['pages'] for i in pending],metric_scope='native_diffusion',
                logit_positions=[[] for _ in prefix] + [
                    [p for p, token in enumerate(canvas[i]) if token == 151669] for i in pending])[len(prefix):]
            if prefix:
                for action in actions:self.opd_states[action['request_id']].pop('pending_commit',None)
                self.opd_runner.graph_counts['fused_commit_blocks'] += len(prefix)
            strategies={actions[i]['options'].get('remasking_strategy','low_confidence_dynamic') for i in pending}
            thresholds={actions[i]['options'].get('dynamic_threshold',0.9) for i in pending}
            if len(strategies)!=1 or len(thresholds)!=1: raise ValueError('Mixed remasking policies in native batch')
            selections=reveal_batch(scores,[canvas[i] for i in pending],step,
                greedy=[actions[i]['greedy'] for i in pending],
                generators=[self.opd_states[actions[i]['request_id']]['generator'] for i in pending],
                scores_are_masked=True,
                remasking_strategy=strategies.pop(),dynamic_threshold=thresholds.pop())
            for i, (positions, tokens) in zip(pending, selections, strict=True):
                audit=self.opd_states[actions[i]['request_id']]['audit']
                for position,token in zip(positions,tokens,strict=True):
                    canvas[i][position]=token;reveals[i][position]=step
                if not audit['raw_tokens']:
                    audit['first_block_trace'].append({'step': step,'positions': positions,'values': tokens})
        generated = []
        for i, action in enumerate(actions):
            if 151669 in canvas[i]:
                raise RuntimeError('A native diffusion block still contains MASK')
            audit = self.opd_states[action['request_id']]['audit']
            tokens = canvas[i]
            audit['raw_tokens'].extend(tokens)
            audit['first_reveal'].extend(reveals[i])
            eos = 151645 in tokens
            audit['finished'] = eos or len(audit['raw_tokens']) >= action['max_new_tokens']
            audit['finish_reason'] = 'eos' if eos else 'length' if audit['finished'] else None
            generated.append(list(tokens))
            if not audit['finished']:
                self.opd_states[action['request_id']]['pending_commit'] = {
                    'tokens': list(tokens), 'start': action['start'], 'pages': list(action['pages'])}
        return generated
