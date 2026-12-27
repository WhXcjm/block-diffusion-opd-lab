"""Block diffusion scheduling through the pinned vLLM EngineCore lifecycle."""
from dataclasses import dataclass, field
import time

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreEventType
from vllm.v1.request import RequestStatus


def diffusion_options(request):
    params = request.sampling_params
    return (params.extra_args or {}).get('opd') if params else None


@dataclass
class OPDSchedulerOutput(SchedulerOutput):
    opd_actions: list[dict] = field(default_factory=list)


class OPDScheduler(Scheduler):
    def add_request(self, request):
        options = diffusion_options(request)
        if self.requests and any(bool(diffusion_options(r)) != bool(options) for r in self.requests.values()):
            raise RuntimeError('Drain this engine before mixing AR and diffusion requests')
        if options:
            if (self.cache_config.enable_prefix_caching or self.connector or self.ec_connector
                    or self.scheduler_config.async_scheduling or self.vllm_config.speculative_config):
                raise RuntimeError('This OPD scheduler requires synchronous generation without prefix or external KV caching')
            if request.prompt_token_ids is None or request.has_encoder_inputs or request.lora_request:
                raise ValueError('Only the frozen text Qwen3 requests are supported')
            if request.num_prompt_tokens + request.max_tokens > self.max_model_len:
                raise ValueError('Full prompt and generation budget must fit')
            if request.sampling_params.n != 1 or request.sampling_params.stop or request.sampling_params.ignore_eos:
                raise ValueError('Diffusion requests require one sample and natural EOS')
            if request.sampling_params.temperature not in [0.0, 1.0] or request.sampling_params.seed is None:
                raise ValueError('Use explicit greedy or temperature-one requests with a per-sample seed')
            params = request.sampling_params
            if (params.top_p != 1.0 or params.top_k not in [-1, 0] or params.min_p != 0.0
                    or params.presence_penalty != 0.0 or params.frequency_penalty != 0.0
                    or params.repetition_penalty != 1.0 or params.min_tokens != 0
                    or params.stop_token_ids or params.logit_bias or params.allowed_token_ids
                    or params.bad_words or params.structured_outputs or params.logprobs is not None
                    or params.prompt_logprobs is not None or request.eos_token_id != 151645):
                raise ValueError('Unsupported sampling, scoring or stop settings cannot be ignored by OPD')
            request.num_cached_tokens = 0
        super().add_request(request)

    def schedule(self):
        if not self.requests or not diffusion_options(next(iter(self.requests.values()))):
            return super().schedule()
        # Reserve each admitted request's full context through the real cache
        # manager; denoising may revisit slots but never creates a second owner.
        while self.waiting and len(self.running) < self.max_num_running_reqs:
            request = self.waiting.peek_request()
            blocks = self.kv_cache_manager.allocate_slots(request, request.num_prompt_tokens+request.max_tokens)
            if blocks is None:
                if not self.running:
                    raise RuntimeError('The request cannot fit in the available native KV cache')
                break
            self.waiting.pop_request()
            request.status = RequestStatus.RUNNING
            self.running.append(request)
            if self.log_stats:
                request.record_event(EngineCoreEventType.SCHEDULED, time.monotonic())
        prefilling = [r for r in self.running if r.num_computed_tokens < r.num_prompt_tokens]
        if prefilling:
            offset = min(r.num_computed_tokens for r in prefilling)
            selected = [r for r in prefilling if r.num_computed_tokens == offset]
            chunk = max(4, (self.max_num_scheduled_tokens//len(selected)//4)*4)
            phase = 'prefill'
        else:
            selected = self.running[:self.max_num_scheduled_tokens//4]
            chunk, phase = 4, 'denoise_block'
        output = OPDSchedulerOutput(**vars(SchedulerOutput.make_empty()))
        output.finished_req_ids = self.finished_req_ids
        for request in selected:
            count = min(chunk, request.num_prompt_tokens-request.num_computed_tokens) if phase == 'prefill' else min(
                4, request.max_tokens-request.num_output_tokens)
            if count <= 0:
                raise RuntimeError('The native request lifecycle left a finished request running')
            pages = self.kv_cache_manager.get_block_ids(request.request_id)
            if len(pages) != 1:
                raise RuntimeError('The verified Qwen3 adapter expects a single full-attention KV group')
            output.num_scheduled_tokens[request.request_id] = count
            output.opd_actions.append({'request_id': request.request_id, 'phase': phase,
                'start': request.num_computed_tokens, 'count': count, 'pages': pages[0],
                'prompt_ids': request.prompt_token_ids, 'max_new_tokens': request.max_tokens,
                'seed': request.sampling_params.seed, 'greedy': request.sampling_params.temperature == 0,
                'options': diffusion_options(request)})
        output.total_num_scheduled_tokens = sum(output.num_scheduled_tokens.values())
        if not output.total_num_scheduled_tokens or output.total_num_scheduled_tokens > self.max_num_scheduled_tokens:
            raise RuntimeError('Invalid OPD token scheduling budget')
        # EngineCore invokes this schedule, dispatches execute_model, then uses
        # the inherited update_from_output for EOS, output, and cache release.
        self._update_after_schedule(output)
        return output
