# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tensor-parallel GLM 5.3 decoder layers and vocabulary projection."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch

from ignition.components.state import gather_rows

from hyperflare_recipes.components.bf16_experts import PreparedBF16Experts
from hyperflare_recipes.components.collectives import (
    PreparedAllReduce, PreparedAllReduceAdd, PreparedAllReduceRMSNorm, validate_fused_all_reduce,
    validate_fused_all_reduce_rows, validate_fused_all_reduce_slice,
)
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.mlp import PreparedMLP
from hyperflare_recipes.components.moe import PreparedRoutedExperts, PreparedRouter, RouterScratch
from hyperflare_recipes.components.rotary import PreparedRotaryAngles
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from hyperflare_recipes.components.weight_first_projection import PreparedWeightFirstProjection
from hyperflare_recipes.components.weight_prefetch import PreparedWeightPrefetch, join_weight_prefetch

from .attention import (
    PAGE_TOKENS, QUERY_RANK, AttentionMetadata, ExampleBuffers, PreparedAttention, Selection, rotary_frequencies,
)
from .indexer import INDEX_HEADS, INDEX_WIDTH, PreparedIndexer, index_tables
from .pool import ContinuationPool
from .weights import BF16Experts, LayerWeights, ModelWeights, MoEWeights

if TYPE_CHECKING:
    from hyperflare_recipes.components.paged_batch import Metadata

HIDDEN, VOCABULARY = 6144, 154880
REDUCE_ROWS = 8


def _reduction_output_dtype(operation, default):
    layouts = getattr(operation, "_operand_layouts", None)
    if layouts is not None and layouts[1] is not None:
        return layouts[1][1]
    layout = getattr(operation, "output_layout", None)
    if layout is not None:
        return layout[2]
    return getattr(getattr(operation, "output", None), "dtype", default)


class SlicedReduction:
    """One fused reduction applied to consecutive row slices of its operands.

    `prepare(length, suffix)` prepares the reduction of `length` rows, and equally long slices share
    it. With `normalizes`, the slices write their normalized rows into one output.
    """

    def __init__(self, rows, prepare, *, normalizes):
        self.rows = rows
        count = -(-rows // REDUCE_ROWS)
        bounds, start = [], 0
        for index in range(count):
            end = start + rows // count + (index < rows % count)
            bounds.append((start, end))
            start = end
        self.bounds, self.normalizes, self.operations = tuple(bounds), normalizes, {}
        for start, end in self.bounds:
            length = end - start
            if length not in self.operations:
                self.operations[length] = prepare(length, "" if count == 1 else f".rows{length}")

    def __call__(self, source, residual):
        """Reduce `source` into `residual` in place and return the normalized rows, or the residual."""
        validate_fused_all_reduce_rows(source, residual, self.rows)
        if len(self.bounds) == 1:
            # The operation validates the full matrices and its chosen destination before launch.
            return self.operations[self.rows](source, residual)
        output = None
        if self.normalizes:
            dtypes = tuple(_reduction_output_dtype(op, source.dtype) for op in self.operations.values())
            if any(dtype != dtypes[0] for dtype in dtypes):
                raise ValueError("sliced RMSNorm operations require the same output dtype")
            output = torch.empty(source.shape, dtype=dtypes[0], device=source.device)
        # An earlier slice can overwrite an operand read only by a later slice.
        reads = [source]
        attributes = ("input_addend", "group_weights", "group_ids")
        if self.normalizes:
            attributes += ("weight",)
        for operation in self.operations.values():
            for attr in attributes:
                operand = getattr(operation, attr, None)
                if operand is not None:
                    reads.append(operand)
        validate_fused_all_reduce(residual, reads, output)
        for start, end in self.bounds:
            validate_fused_all_reduce_slice(self.operations[end - start], source[start:end], residual[start:end],
                                            output[start:end] if self.normalizes else None)
        for start, end in self.bounds:
            operation = self.operations[end - start]
            if self.normalizes:
                operation(source[start:end], residual[start:end], output=output[start:end])
            else:
                operation(source[start:end], residual[start:end])
        return output if self.normalizes else residual


def attention_metadata(metadata: Metadata, *, mode="decode") -> AttentionMetadata:
    """Resolve physical token slots, index pages, and causal lengths once for the packed batch."""
    positions = metadata.positions
    position = positions.clamp(min=0)
    pages = metadata.page_table[metadata.requests, position // PAGE_TOKENS].long()
    slots = torch.where((positions >= 0) & (pages >= 0), pages * PAGE_TOKENS + position % PAGE_TOKENS, -1)
    visible = (positions + 1).clamp(min=0).to(torch.int32)
    tables = index_tables(metadata.page_table, metadata.requests, mode=mode)
    return AttentionMetadata(positions, slots, metadata.requests, metadata.page_table, tables, visible)


@torch.compiler.allow_in_graph
def _packed_norm_weight(weight):
    """Materialize the logical gain values for Triton's contiguous loads."""
    if weight.is_neg() or weight.is_conj():
        return weight.clone(memory_format=torch.contiguous_format)
    return weight.contiguous()


def _normalize(hidden, weight, eps):
    from flashinfer.triton.norm import rms_norm

    normalized = torch.empty_like(hidden)
    rms_norm(hidden, _packed_norm_weight(weight), normalized, eps, round_before_weight=True)
    return normalized


class PreparedMoE:
    """Compute the routed and shared experts' contributions on one intermediate-channel partition."""

    def __init__(self, config, source, weights: MoEWeights, *, session, name, workspace,
                 buffers: ExampleBuffers, a4_prefill=False, external_input_projections: bool = False):
        rows = source.shape[0]
        experts, top = config.raw["n_routed_experts"], config.raw["num_experts_per_tok"]
        self.unquantized = isinstance(weights.experts, BF16Experts)
        if self.unquantized:
            count, hidden, local = weights.experts.down.shape
        else:
            count, hidden = weights.experts.num_experts, weights.experts.hidden_size
            local = weights.experts.intermediate_size
        if (count, hidden) != (experts, HIDDEN):
            raise ValueError("GLM 5.3 routing requires every expert and the full hidden width on each rank")

        logits = buffers("moe.logits", rows, experts, dtype=torch.float32)
        scratch = RouterScratch(buffers("moe.selected", rows, top, dtype=torch.float32),
                                buffers("moe.ids", rows, top, dtype=torch.int32),
                                buffers("moe.weights", rows, top, dtype=torch.float32))
        self.router_projection = None
        if not external_input_projections:
            self.router_projection = UnquantizedProjection(source, weights.router, logits,
                                                           session=session, name=f"{name}.router")
        self.routing = PreparedRouter(
            logits, scratch, session=session, name=f"{name}.route_topk", score_func="sigmoid",
            renormalize=True, routed_scaling_factor=config.routed_scale, correction_bias=weights.correction)
        self.shared = PreparedMLP(
            source, weights.shared, buffers("mlp.gate_up", rows, 2 * local), buffers("mlp.intermediate", rows, local),
            buffers("mlp.output", rows, HIDDEN), session=session, name=f"{name}.shared", workspace=workspace,
            prepare_up=not external_input_projections)
        if self.unquantized:
            self.experts = PreparedBF16Experts(
                source, weights.experts.gate_up, weights.experts.down, scratch.ids, scratch.weights,
                buffers("moe.routes", rows, top, HIDDEN), buffers("moe.valid", 1, dtype=torch.int32))
        else:
            self.experts = PreparedRoutedExperts(
                source, weights.experts, scratch.ids, scratch.weights, buffers("moe.routed", rows, HIDDEN),
                session=session, name=f"{name}.experts", workspace=workspace,
                router_plan=self.routing.plan, a4_prefill=a4_prefill)

    def functional(self, *, session):
        if self.router_projection is not None:
            self.router_projection.functional(session=session)
        for operator in (self.routing, self.shared, self.experts):
            operator.functional(session=session)
        return self

    def __call__(self, source, *, router_logits=None, shared_gate_up=None):
        if router_logits is None:
            if self.router_projection is None:
                raise RuntimeError("GLM 5.3 MoE prepared with external input projections requires router_logits")
            router_logits = self.router_projection(source)
        routes = self.routing(router_logits)
        if self.unquantized:
            # BF16 experts return one unweighted vector per route.
            valid = torch.full((1,), source.shape[0], dtype=torch.int32, device=source.device)
            vectors = self.experts.run(source, routes.ids, routes.weights, valid)
            routed = (vectors.float() * routes.weights[:, :, None]).sum(1).to(torch.bfloat16)
        else:
            routed = self.experts(source, routes.ids, routes.weights)
        shared = self.shared(source) if shared_gate_up is None else self.shared.from_gate_up(shared_gate_up)
        return torch.add(routed, shared)


class PreparedLayer:
    """Attention and feed-forward updates to a rank's replicated residual stream."""

    def __init__(self, config, index, weights: LayerWeights, pool: ContinuationPool, metadata: AttentionMetadata,
                 angles: PreparedRotaryAngles, *, rows, heads, mode, runtime, coordinator, session, name, workspace,
                 buffers: ExampleBuffers, cache_only=False, next_norm=None, a4_prefill=False,
                 fuse_reductions: bool = False):
        self.index, self.selects, self.eps, self.norms = index, config.selects(index), config.norm_eps, weights.norms
        self._unfused_norms = {name: _packed_norm_weight(gain) for name, gain in weights.norms.items()}
        self.following_prefetch = self.output_prefetch = None
        cache, index_cache = pool.latent(index), pool.index(index)
        if self.selects != (index_cache is not None):
            raise ValueError("each GLM 5.3 layer that selects attention records requires its own index pages")
        source = buffers("layer.source", rows, HIDDEN)
        self.attention = PreparedAttention(
            weights.attention, source, metadata, cache, angles, heads=heads, selects=self.selects,
            eps=1e-6, softmax_scale=config.qk_head_dim ** -0.5, mode=mode, session=session,
            name=f"{name}.attention", workspace=workspace, buffers=buffers, cache_only=cache_only)
        self.indexer = self.attention_reduce = self.mlp = self.mlp_reduce = None
        if self.selects:
            self.indexer = PreparedIndexer(
                weights.attention, buffers("indexer.residual", rows, QUERY_RANK),
                buffers("indexer.key", rows, INDEX_WIDTH),
                buffers("indexer.head_weights", rows, INDEX_HEADS, dtype=torch.float32), metadata, index_cache, angles,
                mode=mode, session=session, name=f"{name}.indexer", workspace=workspace,
                buffers=buffers, cache_only=cache_only)
        if cache_only:
            self.fused, self.weight_first = False, None
            return
        part, output = buffers("layer.part", rows, HIDDEN), buffers("layer.sum", rows, HIDDEN)
        slice_rows = min(rows, REDUCE_ROWS)
        post_norm = self.norms["post_attention_layernorm"]

        def reduction_fits(length, weight, residual=None, **semantics):
            if residual is not None:
                residual = residual[:length]
            if weight is None:
                return PreparedAllReduceAdd.fits(runtime, part[:length], residual)
            return PreparedAllReduceRMSNorm.fits(runtime, part[:length], residual, weight, output[:length], **semantics)

        # Draft decoding requires FP32 reductions and rounds normalized values before applying the weight.
        residual = None
        if (fuse_reductions and mode == "decode"
                and reduction_fits(slice_rows, post_norm) and reduction_fits(slice_rows, next_norm)):
            residual = buffers("layer.residual", rows if rows <= 16 else slice_rows, HIDDEN)
        self.fused = (residual is not None and reduction_fits(slice_rows, post_norm, residual)
                      and reduction_fits(slice_rows, next_norm, residual))
        shard_semantics = dict(round_before_weight=True, reduction_order="shard_owner")
        shard_owner = (self.fused and rows <= 16 and reduction_fits(rows, post_norm, residual, **shard_semantics)
                       and (next_norm is None or reduction_fits(rows, next_norm, residual, **shard_semantics)))
        self.weight_first = None
        if isinstance(weights.mlp, MoEWeights):
            if (shard_owner and not isinstance(weights.mlp.experts, BF16Experts)
                    and PreparedWeightFirstProjection.fits(source, weights.mlp.router, weights.mlp.shared.gate_up)
                    and reduction_fits(rows, post_norm, residual, trigger_dependents=True, **shard_semantics)):
                self.weight_first = PreparedWeightFirstProjection(
                    source, weights.mlp.router, weights.mlp.shared.gate_up, session=session,
                    name=f"{name}.moe.input_projections")
            self.mlp = PreparedMoE(config, source, weights.mlp, session=session, name=f"{name}.moe",
                                   workspace=workspace, buffers=buffers, a4_prefill=mode == "prefill" and a4_prefill,
                                   external_input_projections=self.weight_first is not None)
        else:
            local = weights.mlp.down.shape[1]
            self.mlp = PreparedMLP(
                source, weights.mlp, buffers("mlp.gate_up", rows, 2 * local), buffers("mlp.intermediate", rows, local),
                buffers("mlp.output", rows, HIDDEN), session=session, name=f"{name}.mlp", workspace=workspace)

        common = dict(runtime=runtime, session=session, coordinator=coordinator)
        if self.fused:
            self.normalizes_output = next_norm is not None

            def reduction(weight, label, *, trigger_dependents=False):
                def prepare(length, suffix, **semantics):
                    options = dict(name=f"{name}.{label}{suffix}", reduction_dtype=torch.bfloat16, **common)
                    if weight is None:
                        return PreparedAllReduceAdd(part[:length], residual[:length], **options)
                    return PreparedAllReduceRMSNorm(part[:length], residual[:length], weight, output[:length],
                                                    eps=self.eps, **options, **semantics)

                if shard_owner and weight is not None:
                    return prepare(rows, "", trigger_dependents=trigger_dependents, **shard_semantics)
                return SlicedReduction(rows, prepare, normalizes=weight is not None)

            self.attention_reduce = reduction(post_norm, "attention_reduce_norm",
                                              trigger_dependents=self.weight_first is not None)
            self.mlp_reduce = reduction(next_norm, "mlp_reduce" if next_norm is None else "mlp_reduce_norm")
        else:
            self.attention_reduce = PreparedAllReduce(part, output, name=f"{name}.attention_reduce", **common)
            self.mlp_reduce = PreparedAllReduce(part, output, name=f"{name}.mlp_reduce", **common)

    def functional(self, *, session):
        for operator in (self.attention, self.indexer, self.mlp, self.attention_reduce, self.mlp_reduce):
            if isinstance(operator, SlicedReduction):
                for operation in operator.operations.values():
                    operation.functional(session=session)
            elif operator is not None:
                operator.functional(session=session)
        return self

    def _normalized(self, hidden, name):
        return _normalize(hidden, self._unfused_norms[name], self.eps)

    def store(self, hidden, metadata, angles):
        """Store the latent record and optional index key for each live draft row."""
        key = self.attention.store(self._normalized(hidden, "input_layernorm"), metadata, angles)
        if self.indexer is not None:
            self.indexer.store(key, metadata, angles)

    def attention_part(self, hidden, metadata, angles, selection, *, reuse_selection=False, normalized_input=None):
        """Compute this head partition's update and return the selection used for attention."""
        if normalized_input is None:
            normalized_input = self._normalized(hidden, "input_layernorm")
        projected = self.attention.project(normalized_input, metadata, angles)
        if self.indexer is not None and not reuse_selection:
            selection = self.indexer(projected.query_residual, projected.index_key, projected.index_weights,
                                     metadata, angles)
        elif selection is None:
            raise ValueError("GLM 5.3 attention requires a selection from an indexing layer or draft step")
        return self.attention.attend(projected.absorbed, selection, metadata), selection

    def mlp_part(self, hidden):
        """Compute this intermediate-channel partition's feed-forward update."""
        return self._mlp_from_normalized(self._normalized(hidden, "post_attention_layernorm"))

    def _mlp_from_normalized(self, normalized):
        if self.weight_first is None:
            return self.mlp(normalized)
        router_logits, shared_gate_up = self.weight_first(normalized)
        return self.mlp(normalized, router_logits=router_logits, shared_gate_up=shared_gate_up)

    def forward_with_norm(self, hidden, metadata, angles, selection, *, reuse_selection=False, prefetch_sums=None,
                          normalized_input=None):
        """Consume the residual and return its update, any fused normalization, and the attended selection."""
        if prefetch_sums is not None and self.output_prefetch is not None:
            self.output_prefetch(hidden, prefetch_sums)
        part, selection = self.attention_part(hidden, metadata, angles, selection, reuse_selection=reuse_selection,
                                              normalized_input=normalized_input)
        if self.fused:
            local = self._mlp_from_normalized(self.attention_reduce(part, hidden))
        else:
            hidden = torch.add(hidden, self.attention_reduce(part))
            local = self.mlp_part(hidden)
        if prefetch_sums is not None and self.following_prefetch is not None:
            self.following_prefetch(local, prefetch_sums)
        if self.fused:
            reduced = self.mlp_reduce(local, hidden)
            return hidden, reduced if self.normalizes_output else None, selection
        return torch.add(hidden, self.mlp_reduce(local)), None, selection

    def __call__(self, hidden, metadata, angles, selection: Selection | None, *, reuse_selection=False,
                 prefetch_sums=None, normalized_input=None):
        """Return the updated residual and selection while preserving the caller's input."""
        residual = hidden.clone() if self.fused else hidden
        residual, _, selection = self.forward_with_norm(
            residual, metadata, angles, selection, reuse_selection=reuse_selection, prefetch_sums=prefetch_sums,
            normalized_input=normalized_input)
        return residual, selection


class PreparedDecoder:
    """Embed packed tokens, run the target layers, and score the sampled rows."""

    def __init__(self, weights: ModelWeights, metadata: Metadata, pool: ContinuationPool, *, mode, runtime,
                 vocabulary_runtime, coordinator, session, name, workspace, examples: ExampleBuffers | None = None,
                 overlap=False, a4_prefill=False):
        config, shard, device = weights.config, weights.shard, weights.embedding.device
        tokens, samples = metadata.token_ids.numel(), metadata.sample_indices.numel()
        self.weights, self.pool, self.eps, self.mode = weights, pool, config.norm_eps, mode
        self._unfused_output_norm = _packed_norm_weight(weights.norm)
        self.auxiliary = None
        self.feeds_draft = weights.draft is not None
        buffers = ExampleBuffers(device) if examples is None else examples
        example = AttentionMetadata(metadata.positions, buffers("slots", tokens, dtype=torch.int64),
                                    metadata.requests, metadata.page_table)
        self.frequencies = rotary_frequencies(config.rope_theta, device)
        self.angles = PreparedRotaryAngles(metadata.positions, self.frequencies)
        self.embedding = PreparedEmbedding(weights.embedding, metadata.token_ids, buffers("layer.sum", tokens, HIDDEN),
            num_rows=metadata.live_counts[:1], session=session, name=f"{name}.embedding")
        self.layers = tuple(
            PreparedLayer(config, index, layer, pool, example, self.angles, rows=tokens,
                heads=config.raw["num_attention_heads"] // shard.world_size, mode=mode, runtime=runtime,
                coordinator=coordinator, session=session, name=f"{name}.layer{index}", workspace=workspace,
                buffers=buffers, a4_prefill=a4_prefill, fuse_reductions=True,
                next_norm=(weights.layers[index + 1].norms["input_layernorm"]
                           if index + 1 < len(weights.layers) else weights.norm))
            for index, layer in enumerate(weights.layers))

        self.stream_handle = None
        if (overlap and mode == "decode" and tokens <= 64 and shard.world_size == 8
                and device.type == "cuda" and torch.cuda.get_device_capability(device) == (12, 0)):
            stream = workspace.auxiliary_stream
            self.stream_handle = stream.cuda_stream
            output_programs, following_programs = (12, 24) if tokens in (3, 4) else (32, 64)
            if tokens <= 8:
                for layer, source in zip(self.layers, weights.layers, strict=True):
                    layer.output_prefetch = PreparedWeightPrefetch(
                        [source.attention["o_proj"]], output_programs, stream)
            for layer, following in zip(self.layers[:-1], weights.layers[1:], strict=True):
                names = ("input_proj", "q_b_proj", "indexer.wq_b")
                targets = [following.attention[key] for key in names if key in following.attention]
                layer.following_prefetch = PreparedWeightPrefetch(targets, following_programs, stream)

        self.scratch = SimpleNamespace(logits=buffers("head.logits", samples, VOCABULARY))
        self.head = PreparedVocabularyProjection(
            buffers("head.source", samples, HIDDEN), weights.head,
            buffers("head.local", samples, weights.head.shape[0]),
            self.scratch.logits, runtime=vocabulary_runtime, coordinator=coordinator, session=session,
            name=f"{name}.lm_head", workspace=workspace)
        self.embedding.functional(session=session, dynamic_inputs=True)
        self.angles.functional()
        for layer in self.layers:
            layer.functional(session=session)
        self.head.functional(session=session)

    def release_outputs(self):
        self.scratch = None

    def commit(self, counts, records, metadata):
        """Verification rows store their records in the requests' pages; rows past the accepted count stay
        beyond each request's consumed length, where no later row reads them before they are rewritten."""

    def __call__(self, metadata: Metadata, *, observe=None):
        """Return sampled hidden states and logits, optional draft context, and no deferred cache records.

        Draft context contains the original token embeddings, all rows' final normalized hidden states,
        and the hidden state each request held before this forward.
        """
        placement = attention_metadata(metadata, mode=self.mode)
        saved = None
        if self.feeds_draft:
            previous = self.pool.last_hidden
            saved = gather_rows(previous, metadata.state_rows, previous.new_empty((metadata.state_rows.numel(), HIDDEN)))
        embedded = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1])
        # Fused reductions own a writable residual. Draft feedback still reads the token embeddings.
        hidden = embedded.clone() if self.feeds_draft and self.layers[0].fused else embedded
        angles = self.angles(metadata.positions)
        sums = None if self.stream_handle is None else torch.empty(64, dtype=torch.int64, device=hidden.device)
        normalized_input = selection = None
        for layer in self.layers:
            hidden, normalized_input, selection = layer.forward_with_norm(
                hidden, placement, angles, selection, prefetch_sums=sums, normalized_input=normalized_input)
            if observe is not None:
                observe(layer.index, hidden.clone() if layer.fused else hidden, selection)
        if sums is not None:
            join_weight_prefetch(hidden, sums, self.stream_handle)
        every = normalized_input
        if self.feeds_draft and every is None:
            every = _normalize(hidden, self._unfused_output_norm, self.eps)
        if every is None:
            normalized = _normalize(hidden[metadata.sample_indices], self._unfused_output_norm, self.eps)
        else:
            normalized = every[metadata.sample_indices]
        context = (embedded, every, saved) if self.feeds_draft else None
        return normalized, self.head(normalized), context, None
