"""Block diffusion using vLLM Qwen3, its paged KV cache and Ascend attention.

The native scheduler assigns pages for each request. The worker runs
the native loaded model inside the same forward context used by NPUModelRunner.
Only attention metadata and the denoising scheduling policy differ from AR.
"""
import math
from types import MethodType

import torch
import torch_npu
from vllm.config import set_current_vllm_config
from vllm_ascend.ascend_forward_context import set_ascend_forward_context
from vllm_ascend.attention.attention_v1 import AscendAttentionState, AscendMetadata


def _block_fia(implementation, query, key, value, metadata, output):
    if not getattr(metadata, 'opd_block_diffusion', False):
        return implementation._opd_original_fia(query, key, value, metadata, output)
    key, value, block_size, block_table, lengths = implementation._get_fia_params(key, value, metadata)
    count = metadata.actual_seq_lengths_q[-1]
    if metadata.attn_mask is not None:
        # CANN 8.5 paged FIA rejects custom masks (it accepts only causal
        # sparse_mode=3 when a mask is provided). Ascend's dense fusion
        # attention supports the exact block mask; gather only active KV.
        keys, values, cumulative_kv = [], [], []
        total = 0
        for index, length in enumerate(lengths):
            page_count = math.ceil(length/block_size)
            pages = block_table[index, :page_count].long()
            keys.append(implementation.key_cache.index_select(0, pages).flatten(0, 1)[:length])
            values.append(implementation.value_cache.index_select(0, pages).flatten(0, 1)[:length])
            total += length
            cumulative_kv.append(total)
    if metadata.attn_mask is not None:
        result = torch_npu.npu_fusion_attention(
            query=query[:count], key=torch.cat(keys), value=torch.cat(values),
            head_num=implementation.num_heads, input_layout='TND', scale=implementation.scale,
            atten_mask=metadata.attn_mask, sparse_mode=0, keep_prob=1.0,
            actual_seq_qlen=metadata.actual_seq_lengths_q, actual_seq_kvlen=cumulative_kv,
        )[0]
        output[:count] = result.view(count, implementation.num_heads, implementation.head_size)
        return output
    result, _ = torch_npu.npu_fused_infer_attention_score(
        query=query[:count], key=key, value=value, atten_mask=metadata.attn_mask,
        block_table=block_table, input_layout='TND', block_size=block_size,
        actual_seq_lengths=metadata.actual_seq_lengths_q, actual_seq_lengths_kv=lengths,
        num_key_value_heads=implementation.num_kv_heads, num_heads=implementation.num_heads,
        scale=implementation.scale, sparse_mode=0,
    )
    output[:count] = result.view(count, implementation.num_heads, implementation.head_size)
    return output


class BlockDiffusionRunner:
    def __init__(self, native_runner):
        self.runner = native_runner
        self.config = native_runner.vllm_config
        self.model = native_runner.model
        self.device = native_runner.device
        self.attention = self.config.compilation_config.static_forward_context
        self.paged_block_size = self.config.cache_config.block_size
        self.graphs = {}
        self.graph_version = None
        self.graph_addresses = None
        self.graph_observed = False
        self.graph_counts = {'captures': 0, 'replays': 0, 'invalidations': 0,
                             'metadata_updates': 0, 'metadata_reuses': 0, 'fused_commit_blocks': 0}
        if self.config.parallel_config.tensor_parallel_size != 1 or not self.config.model_config.enforce_eager:
            raise RuntimeError('Initial diffusion adapter requires eager TP=1; other layouts need separate verification')
        for layer in self.attention.values():
            implementation = layer.impl
            if not hasattr(implementation, '_opd_original_fia'):
                implementation._opd_original_fia = implementation.forward_fused_infer_attention
                implementation.forward_fused_infer_attention = MethodType(_block_fia, implementation)

    def _graph_inputs(self, batch_size, long_values, layout_values):
        # Check addresses once per accepted weight version, never hash weights
        # on the hot path. In-place loads can reuse graphs across rounds.
        version = self.runner._opd_weight_version
        if version != self.graph_version:
            tensors = list(self.model.parameters()) + list(self.model.buffers()) + [cache for layer in self.attention.values()
                                                       for cache in layer.kv_cache[0]]
            addresses = [(t.data_ptr(), tuple(t.shape), t.dtype) for t in tensors]
            if self.graph_addresses is not None and addresses != self.graph_addresses:
                torch.npu.synchronize()
                for entry in self.graphs.values():
                    if 'graph' in entry:entry['graph'].reset()
                self.graphs.clear()
                self.graph_counts['invalidations'] += 1
            self.graph_addresses, self.graph_version = addresses, version
            self.graph_observed = False
        entry = self.graphs.get(batch_size)
        if entry is None:
            entry = {'tokens': torch.tensor(long_values, dtype=torch.long, device=self.device),
                     'layout': torch.tensor(layout_values, dtype=torch.int32, device=self.device)}
            self.graphs[batch_size] = entry
        else:
            entry['tokens'].copy_(torch.tensor(long_values, dtype=torch.long, device='cpu'))
            entry['layout'].copy_(torch.tensor(layout_values, dtype=torch.int32, device='cpu'))
        return entry

    def _graph_forward(self, entry, ids, rope, metadata):
        if 'graph' not in entry:
            context = self.model._opd_metric_context
            direct = {name: layer.use_direct_call for name, layer in self.attention.items()}
            try:
                # Native direct calls expose FIA to TorchNPU's graph update
                # dispatcher without changing its block visibility or kernels.
                for layer in self.attention.values():layer.use_direct_call = True
                self.model._opd_metric_context = dict(context, phase='graph_warmup')
                self.model(input_ids=ids, positions=rope)
                torch.npu.synchronize()
                self.model._opd_metric_context = dict(context, phase='graph_capture')
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, auto_dispatch_capture=True):
                    output = self.model(input_ids=ids, positions=rope)
                records = graph.graph_dispatch_mode.graph_dispatch_records
                # The pinned TorchNPU update helper broadcasts one dict to all
                # recorded FIA tasks; reject missing/extra captures explicitly.
                if len(records) != len(self.attention) or any(
                        r.kwargs.get('sparse_mode', 0) != 0 or r.kwargs.get('atten_mask') is not None
                        for r in records):
                    raise RuntimeError('Diffusion graph must capture every noncausal paged attention layer')
                entry.update(graph=graph, output=output, metadata=metadata, ids=ids, rope=rope)
                self.graph_counts['captures'] += 1
            finally:
                for name, layer in self.attention.items():layer.use_direct_call = direct[name]
                self.model._opd_metric_context = context
        # Update tasks use a different stream. Finish the preceding replay and
        # input copies before editing its dynamic lengths and recording events.
        torch.npu.synchronize()
        lengths = (tuple(metadata.actual_seq_lengths_q), tuple(metadata.seq_lens_list))
        if entry.get('lengths') != lengths:
            entry['graph'].update([{'actual_seq_lengths': list(lengths[0]),
                                    'actual_seq_lengths_kv': list(lengths[1])}])
            entry['lengths'] = lengths
            self.graph_counts['metadata_updates'] += 1
        else:
            # The pinned graph resets each ExternalEvent when replaying. Even
            # when FIA's host lengths are unchanged, signal every layer again;
            # omitting this would leave the next replay waiting indefinitely.
            dispatch = entry['graph'].graph_dispatch_mode
            with torch.npu.stream(dispatch.update_stream):
                for record in dispatch.graph_dispatch_records:record.event.record(dispatch.update_stream)
            self.graph_counts['metadata_reuses'] += 1
        before, after = self.model._opd_graph_hooks
        before(self.model, (), {})
        output = None
        try:
            entry['graph'].replay()
            output = entry['output']
            self.graph_counts['replays'] += 1
            return output
        finally:
            after(self.model, (), {}, output)

    @torch.inference_mode()
    def _forward(self, tokens, starts, block_ids, *, prefill=False, logits=True, recompute_prompt_length=None,
                 metric_scope='eager_diffusion', logit_positions=None):
        counts = [len(t) for t in tokens]
        ends = [start + count for start, count in zip(starts, counts, strict=True)]
        positions, slots = [], []
        for start, count, pages in zip(starts, counts, block_ids, strict=True):
            positions.extend(range(start, start + count))
            slots.extend(pages[p // self.paged_block_size] * self.paged_block_size + p % self.paged_block_size
                         for p in range(start, start + count))
        cumulative = [0]
        for count in counts:
            cumulative.append(cumulative[-1] + count)
        graph_enabled = (metric_scope == 'native_diffusion' and not prefill
                         and all(count == 4 for count in counts)
                         and 1 <= len(tokens) <= 2*self.config.scheduler_config.max_num_seqs)
        table_width = max(map(len, block_ids))
        if graph_enabled:
            # Stable table width avoids recapturing when a sequence crosses a
            # page boundary. Tail blocks and prefill keep their eager path.
            table_width = math.ceil(self.config.model_config.max_model_len/self.paged_block_size)
            if any(len(pages) > table_width for pages in block_ids):
                raise ValueError('Diffusion pages exceed the configured context')
        tables = [page for pages in block_ids for page in list(pages)+[0]*(table_width-len(pages))]
        long_values = [[t for row in tokens for t in row], positions]
        layout_values = ends+cumulative+slots+tables
        entry = self._graph_inputs(len(tokens), long_values, layout_values) if graph_enabled else None
        long_inputs = entry['tokens'] if entry is not None else torch.tensor(long_values, dtype=torch.long, device=self.device)
        layout_inputs = entry['layout'] if entry is not None else torch.tensor(layout_values, dtype=torch.int32, device=self.device)
        ids, rope = long_inputs.unbind(0)
        seq_lens, query_start_loc, slot_mapping, table_values = layout_inputs.split(
                [len(tokens), len(tokens)+1, sum(counts), len(tokens)*table_width])
        tables = table_values.view(len(tokens), table_width)
        attention_mask = None
        if prefill:
            if len(set(starts)) != 1:
                raise ValueError('Prefill batches must share the same block-aligned chunk offset')
            q_positions = torch.arange(starts[0], starts[0] + max(counts), device=self.device)
            k_positions = torch.arange(max(ends), device=self.device)
            if recompute_prompt_length is None:
                q_groups, k_groups = q_positions//4, k_positions//4
            else:
                boundary = recompute_prompt_length
                offset = math.ceil(boundary/4)
                q_groups = torch.where(q_positions < boundary, q_positions//4, (q_positions-boundary)//4+offset)
                k_groups = torch.where(k_positions < boundary, k_positions//4, (k_positions-boundary)//4+offset)
            attention_mask = (q_groups[:, None] < k_groups[None, :]).contiguous()
        metadata = AscendMetadata(
            attn_mask=attention_mask, attn_state=AscendAttentionState.ChunkedPrefill,
            num_actual_tokens=sum(counts), num_actual_tokens_pcp_padded=sum(counts),
            num_prefills=len(tokens), num_decodes=0, num_decode_tokens=0,
            seq_lens=seq_lens, seq_lens_list=ends,
            actual_seq_lengths_q=cumulative[1:],
            query_start_loc=query_start_loc,
            max_query_len=max(counts), block_tables=tables,
            # A3 ATB ReshapeAndCache accepts int32 slot indices, matching
            # the native Ascend model runner's block table buffers.
            slot_mapping=slot_mapping,
            causal=False, model_runner_type='generate',
        )
        metadata.opd_block_diffusion = True
        per_layer = {name: metadata for name in self.attention}
        previous_context = getattr(self.model,'_opd_metric_context',None)
        self.model._opd_metric_context = {'scope':metric_scope,'phase':'prefill' if prefill else 'denoise' if logits else 'commit',
            'requests':len(tokens),'input_positions':sum(counts),'kv_positions':sum(ends)}
        try:
            with set_current_vllm_config(self.config), set_ascend_forward_context(
                    per_layer, self.config, num_tokens=sum(counts), num_actual_tokens=sum(counts),
                    model_instance=self.model, input_ids=ids):
                if entry is not None and self.graph_observed:
                    hidden = self._graph_forward(entry, ids, rope, metadata)
                else:
                    hidden = self.model(input_ids=ids, positions=rope)
        finally:
            self.model._opd_metric_context = previous_context
        if not logits:
            return None
        if logit_positions is not None:
            if len(logit_positions) != len(counts) or any(
                    positions != sorted(set(positions))
                    or (positions and (positions[0] < 0 or positions[-1] >= count))
                    for positions, count in zip(logit_positions, counts, strict=True)):
                raise ValueError('Invalid requested logit positions')
            selected = [offset+position for offset, positions in zip(cumulative[:-1], logit_positions, strict=True)
                        for position in positions]
            if not selected:raise ValueError('Invalid empty logit positions; use logits=False for commits only')
            hidden = hidden.index_select(0, torch.tensor(selected, dtype=torch.long, device=self.device))
            counts = [len(positions) for positions in logit_positions]
        scores = self.model.compute_logits(hidden).float()
        if entry is not None:self.graph_observed = True  # First eager execution observes BF16 after every load.
        return list(scores.split(counts))
