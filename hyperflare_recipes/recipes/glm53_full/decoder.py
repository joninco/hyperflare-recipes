# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tensor-parallel GLM 5.3 decoder layers and vocabulary projection."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch

from ignition.components.state import gather_rows

from hyperflare_recipes.components.bf16_experts import PreparedBF16Experts
from hyperflare_recipes.components.collectives import PreparedAllReduce, PreparedAllReduceAdd, PreparedAllReduceRMSNorm
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.mlp import PreparedMLP
from hyperflare_recipes.components.moe import PreparedRoutedExperts, PreparedRouter, RouterScratch
from hyperflare_recipes.components.rotary import PreparedRotaryAngles
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from hyperflare_recipes.components.weight_prefetch import PreparedWeightPrefetch, join_weight_prefetch

from .attention import (
    QUERY_RANK, AttentionMetadata, ExampleBuffers, PreparedAttention, Selection, rotary_frequencies,
)
from .dcp import (
    ContextShards, PrefillSlabs, validate_key_slab, validate_latent_slab, validate_prefill_marks,
    validate_prefill_slab_presence,
)
from .indexer import INDEX_HEADS, INDEX_WIDTH, PreparedIndexer, index_tables
from .pool import ContinuationPool
from .weights import BF16Experts, LayerWeights, ModelWeights, MoEWeights

if TYPE_CHECKING:
    from hyperflare_recipes.components.paged_batch import Metadata

HIDDEN, VOCABULARY = 6144, 154880
REDUCE_ROWS = 8


class SlicedReduction:
    """One fused reduction applied to consecutive row slices of its operands.

    `prepare(length, suffix)` prepares the reduction of `length` rows, and equally long slices share
    it. With `normalizes`, the slices write their normalized rows into one output.
    """

    def __init__(self, rows, prepare, *, normalizes):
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
        if len(self.bounds) == 1:
            return self.operations[source.shape[0]](source, residual)
        output = torch.empty_like(source) if self.normalizes else None
        for start, end in self.bounds:
            operation = self.operations[end - start]
            if self.normalizes:
                operation(source[start:end], residual[start:end], output=output[start:end])
            else:
                operation(source[start:end], residual[start:end])
        return output if self.normalizes else residual


def attention_metadata(metadata: Metadata, *, mode="decode", shards=ContextShards()) -> AttentionMetadata:
    """Resolve physical token slots, index pages, and causal lengths once for the packed batch."""
    if mode == "prefill" and metadata.page_table.shape[0] != 1:
        raise ValueError("GLM 5.3 prefill indexes the pages of one request")
    tables = None
    if mode == "decode" or shards.world == 1:
        tables = index_tables(metadata.page_table, metadata.requests, mode=mode, shards=shards)
    return AttentionMetadata.for_positions(metadata.positions, metadata.requests, metadata.page_table,
                                           shards=shards, index_tables=tables)


def _normalize(hidden, weight, eps):
    from flashinfer.triton.norm import rms_norm

    normalized = torch.empty_like(hidden)
    rms_norm(hidden, weight, normalized, eps, round_before_weight=True)
    return normalized


class PreparedMoE:
    """Compute the routed and shared experts' contributions on one intermediate-channel partition."""

    def __init__(self, config, source, weights: MoEWeights, *, session, name, workspace,
                 buffers: ExampleBuffers, a4_prefill=False):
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
        self.router_projection = UnquantizedProjection(source, weights.router, logits,
                                                       session=session, name=f"{name}.router")
        self.routing = PreparedRouter(
            logits, scratch, session=session, name=f"{name}.route_topk", score_func="sigmoid",
            renormalize=True, routed_scaling_factor=config.routed_scale, correction_bias=weights.correction)
        self.shared = PreparedMLP(
            source, weights.shared, buffers("mlp.gate_up", rows, 2 * local), buffers("mlp.intermediate", rows, local),
            buffers("mlp.output", rows, HIDDEN), session=session, name=f"{name}.shared", workspace=workspace)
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
        for operator in (self.router_projection, self.routing, self.shared, self.experts):
            operator.functional(session=session)
        return self

    def __call__(self, source):
        routes = self.routing(self.router_projection(source))
        if self.unquantized:
            # BF16 experts return one unweighted vector per route.
            valid = torch.full((1,), source.shape[0], dtype=torch.int32, device=source.device)
            vectors = self.experts.run(source, routes.ids, routes.weights, valid)
            routed = (vectors.float() * routes.weights[:, :, None]).sum(1).to(torch.bfloat16)
        else:
            routed = self.experts(source, routes.ids, routes.weights)
        return torch.add(routed, self.shared(source))


class PreparedLayer:
    """Attention and feed-forward updates to a rank's replicated residual stream."""

    def __init__(self, config, index, weights: LayerWeights, pool: ContinuationPool, metadata: AttentionMetadata,
                 angles: PreparedRotaryAngles, *, rows, heads, mode, runtime, coordinator, session, name, workspace,
                 buffers: ExampleBuffers, cache_only=False, next_norm=None, a4_prefill=False,
                 fuse_reductions: bool = False, context=None):
        self.index, self.selects, self.eps, self.norms = index, config.selects(index), config.norm_eps, weights.norms
        self.following_prefetch = self.output_prefetch = None
        cache, index_cache = pool.latent(index), pool.index(index)
        if self.selects != (index_cache is not None):
            raise ValueError("each GLM 5.3 layer that selects attention records requires its own index pages")
        source = buffers("layer.source", rows, HIDDEN)
        layer = "draft" if index == config.draft_layer else index
        context_min = getattr(context, "min_model_pages", None)
        pool_min = getattr(pool, "min_model_pages", None)
        if context_min is not None and pool_min is not None and context_min != pool_min:
            raise ValueError("context and continuation pool minimum model-page requirements must match")
        min_model_pages = pool_min if context_min is None else context_min
        context_storage = getattr(context, "storage", None)
        pool_storage = getattr(pool, "storage", None)
        if context_storage is not None and pool_storage is not None and context_storage is not pool_storage:
            raise ValueError("context and continuation pool VMM storage owners must match")
        storage = pool_storage if context_storage is None else context_storage
        self.attention = PreparedAttention(
            weights.attention, source, metadata, cache, angles, heads=heads, selects=self.selects,
            eps=1e-6, softmax_scale=config.qk_head_dim ** -0.5, mode=mode, session=session,
            name=f"{name}.attention", workspace=workspace, buffers=buffers, cache_only=cache_only,
            context=context, layer=layer, min_model_pages=min_model_pages, storage=storage)
        self.indexer = self.attention_reduce = self.mlp = self.mlp_reduce = None
        self.fused = False
        if self.selects:
            self.indexer = PreparedIndexer(
                weights.attention, buffers("indexer.residual", rows, QUERY_RANK),
                buffers("indexer.key", rows, INDEX_WIDTH),
                buffers("indexer.head_weights", rows, INDEX_HEADS, dtype=torch.float32), metadata, index_cache, angles,
                mode=mode, session=session, name=f"{name}.indexer", workspace=workspace,
                buffers=buffers, cache_only=cache_only, context=context, layer=layer,
                min_model_pages=min_model_pages, storage=storage)
        if cache_only:
            return
        if isinstance(weights.mlp, MoEWeights):
            self.mlp = PreparedMoE(config, source, weights.mlp, session=session, name=f"{name}.moe",
                                   workspace=workspace, buffers=buffers, a4_prefill=mode == "prefill" and a4_prefill)
        else:
            local = weights.mlp.down.shape[1]
            self.mlp = PreparedMLP(
                source, weights.mlp, buffers("mlp.gate_up", rows, 2 * local), buffers("mlp.intermediate", rows, local),
                buffers("mlp.output", rows, HIDDEN), session=session, name=f"{name}.mlp", workspace=workspace)

        part, output = buffers("layer.part", rows, HIDDEN), buffers("layer.sum", rows, HIDDEN)
        common = dict(runtime=runtime, session=session, coordinator=coordinator)
        # Draft decoding requires FP32 reductions and rounds normalized values before applying the weight.
        self.fused = (fuse_reductions and mode == "decode"
                      and PreparedAllReduceRMSNorm.fits(runtime, source[:min(rows, REDUCE_ROWS)]))
        if self.fused:
            residual = buffers("layer.residual", min(rows, REDUCE_ROWS), HIDDEN)
            self.normalizes_output = next_norm is not None

            def reduction(weight, label):
                def prepare(length, suffix):
                    options = dict(name=f"{name}.{label}{suffix}", reduction_dtype=torch.bfloat16, **common)
                    if weight is None:
                        return PreparedAllReduceAdd(part[:length], residual[:length], **options)
                    return PreparedAllReduceRMSNorm(part[:length], residual[:length], weight, output[:length],
                                                    eps=self.eps, **options)

                return SlicedReduction(rows, prepare, normalizes=weight is not None)

            self.attention_reduce = reduction(self.norms["post_attention_layernorm"], "attention_reduce_norm")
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
        return _normalize(hidden, self.norms[name], self.eps)

    def store(self, hidden, metadata, angles):
        """Store the latent record and optional index key for each live draft row."""
        key = self.attention.store(self._normalized(hidden, "input_layernorm"), metadata, angles)
        if self.indexer is not None:
            self.indexer.store(key, metadata, angles)

    def attention_part(self, hidden, metadata, angles, selection, *, reuse_selection=False, normalized_input=None,
                       slabs=None):
        """Compute this head partition's update and return the selection used for attention."""
        validate_prefill_slab_presence(slabs, self.attention.slab_positions)
        if slabs is not None:
            validate_latent_slab(slabs.records, min_positions=self.attention.slab_positions,
                                 device=self.attention.cache.device)
            validate_prefill_marks(slabs.marks, slabs.records)
            if self.indexer is not None and not reuse_selection:
                validate_key_slab(slabs.keys, min_pages=self.indexer.slab_pages, device=self.indexer.cache.device)
        if normalized_input is None:
            normalized_input = self._normalized(hidden, "input_layernorm")
        slab_args = {} if slabs is None else {"slabs": slabs}
        projected = self.attention.project(normalized_input, metadata, angles, **slab_args)
        if self.indexer is not None and not reuse_selection:
            selection = self.indexer(projected.query_residual, projected.index_key, projected.index_weights,
                                     metadata, angles, **slab_args)
        elif selection is None:
            raise ValueError("GLM 5.3 attention requires a selection from an indexing layer or draft step")
        return self.attention.attend(projected.absorbed, selection, metadata, **slab_args), selection

    def mlp_part(self, hidden):
        """Compute this intermediate-channel partition's feed-forward update."""
        return self.mlp(self._normalized(hidden, "post_attention_layernorm"))

    def forward_with_norm(self, hidden, metadata, angles, selection, *, reuse_selection=False, prefetch_sums=None,
                          normalized_input=None, slabs=None):
        """Consume the residual and return its update, any fused normalization, and the attended selection."""
        if prefetch_sums is not None and self.output_prefetch is not None:
            self.output_prefetch(hidden, prefetch_sums)
        part, selection = self.attention_part(hidden, metadata, angles, selection, reuse_selection=reuse_selection,
                                              normalized_input=normalized_input, slabs=slabs)
        if self.fused:
            local = self.mlp(self.attention_reduce(part, hidden))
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
                 prefetch_sums=None, normalized_input=None, slabs=None):
        """Return the updated residual and selection while preserving the caller's input."""
        residual = hidden.clone() if self.fused else hidden
        residual, _, selection = self.forward_with_norm(
            residual, metadata, angles, selection, reuse_selection=reuse_selection, prefetch_sums=prefetch_sums,
            normalized_input=normalized_input, slabs=slabs)
        return residual, selection


class PreparedDecoder:
    """Embed packed tokens, run the target layers, and score the sampled rows."""

    def __init__(self, weights: ModelWeights, metadata: Metadata, pool: ContinuationPool, *, mode, runtime,
                 vocabulary_runtime, coordinator, session, name, workspace, examples: ExampleBuffers | None = None,
                 overlap=False, a4_prefill=False, context=None):
        config, shard, device = weights.config, weights.shard, weights.embedding.device
        tokens, samples = metadata.token_ids.numel(), metadata.sample_indices.numel()
        self.weights, self.pool, self.eps, self.mode = weights, pool, config.norm_eps, mode
        self.shards = ContextShards() if context is None else context.shards
        self.slab_positions = context.slab_positions if context is not None and mode == "prefill" else 0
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
                buffers=buffers, a4_prefill=a4_prefill, fuse_reductions=True, context=context,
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
        placement = attention_metadata(metadata, mode=self.mode, shards=self.shards)
        saved = None
        if self.feeds_draft:
            previous = self.pool.last_hidden
            saved = gather_rows(previous, metadata.state_rows, previous.new_empty((metadata.state_rows.numel(), HIDDEN)))
        embedded = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1])
        # Fused reductions own a writable residual. Draft feedback still reads the token embeddings.
        hidden = embedded.clone() if self.feeds_draft and self.layers[0].fused else embedded
        slabs = PrefillSlabs.allocate(self.slab_positions, hidden.device) if self.slab_positions else None
        angles = self.angles(placement.positions)
        sums = None if self.stream_handle is None else torch.empty(64, dtype=torch.int64, device=hidden.device)
        normalized_input = selection = None
        for layer in self.layers:
            hidden, normalized_input, selection = layer.forward_with_norm(
                hidden, placement, angles, selection, prefetch_sums=sums, normalized_input=normalized_input, slabs=slabs)
            if observe is not None:
                observe(layer.index, hidden.clone() if layer.fused else hidden, selection)
        if sums is not None:
            join_weight_prefetch(hidden, sums, self.stream_handle)
        every = normalized_input
        if self.feeds_draft and every is None:
            every = _normalize(hidden, self.weights.norm, self.eps)
        if every is None:
            normalized = _normalize(hidden[metadata.sample_indices], self.weights.norm, self.eps)
        else:
            normalized = every[metadata.sample_indices]
        context = (embedded, every, saved) if self.feeds_draft else None
        return normalized, self.head(normalized), context, None
