# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare the GLM 5.3 graph catalog and runtime core bindings for one of eight tensor-parallel ranks."""

import hashlib
import json
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

from ignition.components.capacity import (
    batch_capacities, prefill_capacities, request_capacity, serving_modes, speculative_shapes,
    speculative_token_capacity,
)
from ignition.components.completion import VECTOR_TOKENS_FIELD, CompletionOutputs
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.collectives import CollectivePreparation
from ignition.preparation.execution import GraphSignature
from ignition.preparation.frontend import prepare_frontend
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.rank_group import minimum_across_ranks
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from hyperflare_recipes.components.collectives import (
    create_all_gather_runtime, create_all_reduce_runtime, create_dma_all_reduce_runtime,
    create_result_broadcast_runtime,
)
from hyperflare_recipes.components.head_exchange import create_head_exchange
from hyperflare_recipes.components.parallel import TensorParallelShard

from .attention import LATENT, PAGE_TOKENS, ROTARY, TOPK, ExampleBuffers
from .contract import prepare as prepare_contract
from .dcp import ContextParallel, ContextShards
from .decoder import PreparedDecoder
from .frontend import chat_template_asset
from .pool import ContinuationPool, ImportedCacheMappings, continuation_layout, page_bytes
from .recipe import RECIPE, Glm53FullParameters
from .weights import ModelWeights

DMA_PREFILL_ROWS = 512
_COMPILED_KINDS = ("prefill", "decode", "resume", "speculative")


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: Glm53FullParameters = field(default_factory=lambda: Glm53FullParameters(
        max_concurrency=8, max_concurrency_limit=64, prefill_chunk=4096))
    devices: tuple[int, ...] = tuple(range(8))
    context: int = 1048576
    minimum_pages: int | None = None
    sampling_defaults: dict | None = None

    @property
    def stream_overlap(self) -> bool:
        return self.parameters.stream_overlap.enabled

    @property
    def context_parallel(self) -> bool:
        return self.parameters.context_parallel.enabled

    @property
    def context_parallel_size(self) -> int:
        return self.parameters.context_parallel.effective_size(len(self.devices)) if self.context_parallel else 1

    @property
    def page_tokens(self) -> int:
        """Global positions covered by one page with 256 local records per context rank."""
        return PAGE_TOKENS * self.context_parallel_size

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def expert_scale_compression(self) -> str | None:
        return self.parameters.expert_scale_compression.encoding

    @property
    def draft_head_quantization(self) -> str | None:
        return self.parameters.draft_quantization.draft_head_quantization

    @property
    def draft_experts_quantization(self) -> str | None:
        return self.parameters.draft_quantization.draft_experts_quantization

    @property
    def mtp(self) -> bool:
        return self.speculation is not None

    @property
    def speculative_shapes(self):
        """Request batch size and verification width for each speculative round."""
        return (speculative_shapes(self.max_active, self.speculative_widths, self.speculative_token_capacity)
                if self.mtp else ())

    @property
    def round_tokens(self):
        """Largest number of target rows in a decode or verification graph."""
        return max((batch * width for batch, width in self.speculative_shapes),
                   default=request_capacity(self.max_active))

    @property
    def preparation_pages(self):
        """Back one prefill chunk and two boundary pages per request during preparation."""
        return -(-self.prefill_chunk_size // self.page_tokens) + 2 * request_capacity(self.max_active)

    @property
    def tuning_state_rows(self):
        """Reserve a null row and live request rows, with room for a single-request snapshot."""
        return max(3, 1 + request_capacity(self.max_active))

    def __post_init__(self):
        if not isinstance(self.parameters, Glm53FullParameters):
            raise TypeError("GLM 5.3 preparation requires Glm53FullParameters")
        if (not isinstance(self.devices, tuple) or len(self.devices) != 8
                or any(type(device) is not int or device < 0 for device in self.devices)
                or len(set(self.devices)) != 8):
            raise ValueError("GLM 5.3 preparation requires eight distinct non-negative CUDA device ordinals")
        if self.prompt_logprobs:
            raise ValueError("GLM 5.3 preparation does not capture prompt-scoring graphs")
        request_capacity(self.max_active)
        for name in ("context", "prefill_chunk_size", "snapshot_budget_bytes", "headroom_bytes"):
            if type(getattr(self, name)) is not int:
                raise TypeError(f"GLM 5.3 {name} must be an integer")
        cp = self.parameters.context_parallel
        if type(cp.enabled) is not bool:
            raise TypeError("GLM 5.3 context_parallel.enabled must be a boolean")
        if not cp.enabled and cp.size is not None:
            raise ValueError("--no-context-parallel cannot accompany --dcp-size")
        if cp.size is not None and (type(cp.size) is not int or cp.size not in (4, 8)):
            raise ValueError("GLM 5.3 --dcp-size must be 4 or 8")
        dcp_size = self.context_parallel_size
        if type(dcp_size) is not int or dcp_size not in (1, 4, 8):
            raise ValueError("GLM 5.3 requires one, four, or eight context ranks per group")
        page_tokens = self.page_tokens
        if not page_tokens <= self.context <= 1048576 or self.context % page_tokens:
            raise ValueError(f"GLM 5.3 context must be a multiple of {page_tokens} in [{page_tokens}, 1048576]")
        if not 128 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 128:
            raise ValueError("GLM 5.3 prefill chunk size must be a positive multiple of 128 within the context")
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("GLM 5.3 snapshot budget must be positive and headroom non-negative")
        if self.minimum_pages is not None and (type(self.minimum_pages) is not int or self.minimum_pages <= 0):
            raise ValueError("GLM 5.3 minimum page capacity must be a positive integer")
        widths = self.speculative_widths
        if self.mtp_only and (not self.mtp or max(widths, default=1) <= 1 or self.speculative_fixed_width == 1):
            raise ValueError("--mtp-only requires enabled learned speculation with positive draft depth")
        speculative_shapes(self.max_active, widths, self.speculative_token_capacity)
        if max(widths) > 8:
            raise ValueError("GLM 5.3 speculative rounds support at most seven draft tokens")
        if self.speculative_fixed_width is not None and self.speculative_fixed_width not in widths:
            raise ValueError("fixed verification width must belong to the prepared widths")


def tuning_identity(config, headers, world_size, *, context_parallel_size=1, a4_prefill=False,
                    draft_head_quantization=None, draft_experts_quantization=None):
    """Scope kernel selections to checkpoint geometry, shard headers, parallel group sizes, and operator precision."""
    value = {"config": config.raw, "headers": headers, "world_size": world_size,
             "contract": "glm53-full.graph-inputs.v1"}
    if context_parallel_size > 1:
        value["context_parallel_size"] = context_parallel_size
    if a4_prefill:
        value["prefill_expert_activation"] = "a4"
    if draft_head_quantization is not None:
        value["draft_head_quantization"] = draft_head_quantization
    if draft_experts_quantization is not None:
        value["draft_experts_quantization"] = draft_experts_quantization
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _speculative_rounds(owner, shapes, examples):
    from hyperflare_recipes.components.causal_draft import PreparedCausalDraftRound

    from .mtp import PreparedContext, PreparedProposals

    def verifier(weights, buffers, metadata, pool, *, mode, **common):
        # Every verification row attends through its own position, including earlier rows in the same round.
        return PreparedDecoder(weights, metadata, pool, mode="decode" if mode == "verify" else mode,
                               examples=buffers, **common)

    def accepted(weights, metadata, pool, *, name, **common):
        return PreparedContext(weights, None, metadata, pool, inputs=owner.inputs, draft_page_tables=owner.draft_tables,
                               name=name, buffers=examples, **common)

    def proposals(weights, pool, buffers, batch, depth, **common):
        return PreparedProposals(weights, pool, owner.inputs, batch, depth, draft_page_tables=owner.draft_tables,
                                 buffers=buffers, **common)

    for batch, width in sorted(shapes, key=lambda shape: shape[0] * shape[1], reverse=True):
        name = f"speculative{batch}x{width}"
        forward = PreparedCausalDraftRound(
            owner, batch, width, name, decoder_factory=verifier,
            context_factory=partial(accepted, name=name + ".context"), proposal_factory=proposals, draft_context_lag=1)
        forward.prepare()
        yield name, forward, batch, width


@torch.no_grad()
@with_autotune_effort
def prepare_rank(snapshot, config, *, rank, group, progress=None, core_storage):
    """Load, tune, and capture the text catalog on one rank of a supervised group.

    Core storage owns the addresses of the weights, continuation state, page
    pools, and collective mappings. All ranks retain the mappings until native
    replay has drained.
    """
    from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
    from ignition.components.state_transfer import StateCommands

    from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
    from hyperflare_recipes.components.paged_generation import PreparedGeneration
    from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
    from hyperflare_recipes.components.paged_resume import PreparedResume

    if group is None:
        raise ValueError("GLM 5.3 preparation requires an eight-rank process group")
    snapshot = Path(snapshot).resolve()
    shard = TensorParallelShard(rank, len(config.devices))
    device = torch.device("cuda", config.devices[rank])
    torch.cuda.set_device(device)
    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
        headers = [item.header_sha256 for item in manifest.shards]
        metadata_path = manifest.metadata_path
    # The loaded experts retain their shared scale-expansion scratch through capture.
    weights = ModelWeights.load(
        manifest, device, shard=shard, progress=progress, draft=config.mtp,
        expert_scale_compression=config.expert_scale_compression,
        draft_head_quantization=config.draft_head_quantization,
        draft_experts_quantization=config.draft_experts_quantization)
    del manifest
    release_unused()

    model = weights.config
    layout = continuation_layout(model, draft=config.mtp)
    page_size = page_bytes(model, draft=config.mtp)
    snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
    if snapshots < 1:
        raise ValueError("snapshot budget must hold a complete GLM 5.3 continuation row")
    slots, blocks = request_capacity(config.max_active), config.context // config.page_tokens
    state_rows = slots + snapshots
    capture_state_rows = min(state_rows + 1, 1 + 2 * slots)
    pages = config.preparation_pages
    shapes, round_tokens = config.speculative_shapes, config.round_tokens
    total_memory = minimum_across_ranks(torch.cuda.mem_get_info(device)[1], group)
    maximum_pages = total_memory // page_size
    if config.minimum_pages is not None and config.minimum_pages > maximum_pages:
        raise ValueError("GLM 5.3 minimum page capacity exceeds the rank's virtual cache extent")
    ipc = core_storage.peer_storage
    with phase(progress, "Allocate model state and collectives"):
        pool = ContinuationPool.for_model(
            model, state_rows + 1, pages, device, draft=config.mtp, storage=core_storage,
            maximum_pages=maximum_pages, maximum_rows=total_memory // layout.row_bytes,
            backed_slots=min(capture_state_rows, config.tuning_state_rows))
        requests = DeviceRequestState.allocate(device, vocab_size=model.vocabulary, capacity=slots)
        inputs = BatchInputs.allocate(max(config.prefill_chunk_size, round_tokens), blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=model.vocabulary, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        max_width = max(config.speculative_widths)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + max_width), device=device)
        coordinator = CollectivePreparation(group)
        collective = create_all_reduce_runtime(
            group, device, max_tokens=max(min(config.prefill_chunk_size, DMA_PREFILL_ROWS), round_tokens),
            hidden_size=model.hidden, ipc=ipc)
        prefill_collective = None
        if config.prefill_chunk_size >= DMA_PREFILL_ROWS:
            prefill_collective = create_dma_all_reduce_runtime(group, device, max_tokens=config.prefill_chunk_size,
                                                              hidden_size=model.hidden, ipc=ipc)
        vocabulary_collective = create_all_gather_runtime(
            group, device, max_rows=round_tokens, columns=weights.head.shape[0] * shard.world_size, ipc=ipc)
        dcp_size = config.context_parallel_size
        context = None
        context_resources = ()
        if dcp_size > 1:
            exchange, exchange_ipc = group, ipc
            if dcp_size < shard.world_size:
                # Every TP rank creates the contiguous context groups in the same order.
                for start in range(0, shard.world_size, dcp_size):
                    ranks = tuple(range(start, start + dcp_size))
                    subgroup = dist.new_group(ranks=list(ranks), backend=dist.get_backend(group))
                    coordinator.register_group(ranks, subgroup)
                    if rank in ranks:
                        exchange = subgroup
                exchange_ipc = ipc.for_group(exchange)
            context = ContextParallel(
                ContextShards.on(rank % dcp_size, dcp_size, device),
                heads=create_head_exchange(exchange, device, max_rows=round_tokens,
                    heads=model.raw["num_attention_heads"] * dcp_size // shard.world_size,
                    head_dim=LATENT, query_head_dim=LATENT + ROTARY, ipc=exchange_ipc),
                candidates=create_all_gather_runtime(exchange, device, max_rows=round_tokens,
                    columns=TOPK * 4 * dcp_size, ipc=exchange_ipc),
                coordinator=coordinator, peers=pool.share_layer_pages(core_storage, exchange, "latent"),
                index_peers=pool.share_layer_pages(core_storage, exchange, "indexer"), slab_positions=config.context,
                local_pages=pool.pages, min_model_pages=pages, storage=core_storage)
            context_resources = (context.candidates, context.heads, ImportedCacheMappings(ipc, context))
        result_collective = None
        if config.mtp:
            from hyperflare_recipes.components.draft_sampling import PreparedDraftDistribution
            from hyperflare_recipes.components.speculation import SpeculativeAcceptance

            result_layouts = (SpeculativeAcceptance.broadcast_layout(slots, max_width),)
            if max_width > 1:
                result_layouts += (PreparedDraftDistribution.broadcast_layout(slots),)
            result_collective = create_result_broadcast_runtime(group, device, layouts=result_layouts, ipc=ipc)

        identity = tuning_identity(
            model, headers, shard.world_size, context_parallel_size=dcp_size, a4_prefill=True,
            draft_head_quantization=config.draft_head_quantization,
            draft_experts_quantization=config.draft_experts_quantization)
        session = RecordedPreparationSession(
            device=device, checkpoint=identity, workload_schema="glm53-full", numerical_policy="default",
            coordinator=coordinator, headroom_bytes=config.headroom_bytes, benchmark_storage=core_storage,
            compile_workers=config.compile_workers, autotune_effort=config.autotune_effort,
            tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations, lock_gpu_clocks=config.lock_gpu_clocks)
        session.__enter__()
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)
        buffers = dict(inputs.buffers(), **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing, memory_capacity=pool.memory_capacity, request_pending_token=requests.pending_token,
            sampling_grammar_mask=requests.grammar_mask, frame_index=frame, submission_sequence=sequence,
            **completion.buffers())

    examples = ExampleBuffers(device)
    collectives = dict(runtime=collective, vocabulary_runtime=vocabulary_collective, coordinator=coordinator)
    draft_context = speculation = None
    draft_tables = None
    if config.mtp:
        from hyperflare_recipes.components.speculation import SpeculativeRngState

        from .mtp import PreparedContext

        draft_tables = torch.full_like(inputs.page_tables, -1)
        buffers["draft_page_tables"] = draft_tables
        draft_context = partial(PreparedContext, inputs=inputs, draft_page_tables=draft_tables, context=context,
                                runtime=collective, coordinator=coordinator, buffers=examples)
        # Each target operator requests its example by shape, so every round can use the same operand pool.
        speculation = SimpleNamespace(
            weights=weights, pool=pool, inputs=inputs, draft_tables=draft_tables, requests=requests,
            scratch=SimpleNamespace(rows=lambda tokens, rows: examples), draft_scratch=examples,
            session=session, workspace=arena, collectives=dict(collectives, context=context),
            result_runtime=result_collective,
            overlap=config.stream_overlap, completion=completion, frame=frame, sequence=sequence,
            rng=SpeculativeRngState.allocate(device, capacity=slots),
            offset=torch.zeros(slots, dtype=torch.int64, device=device),
            generation=torch.zeros(slots, dtype=torch.int64, device=device), page_tokens=config.page_tokens)

    forwards, signatures = {}, {}
    prefill_sizes, batch_sizes = prefill_capacities(config.prefill_chunk_size), batch_capacities(config.max_active)
    modes = serving_modes(config.mtp, config.mtp_only)
    graph_count = (len(modes) * (len(prefill_sizes) + 4 * len(batch_sizes))
                   + (len(batch_sizes) if False in modes else 0) + len(shapes))
    with phase(progress, "Construct graph catalog", total=graph_count) as stage:
        def add(name, forward, kind, rows, tokens, fields, enabled):
            forwards[name] = forward
            signatures[name] = GraphSignature(kind, rows, tokens, tuple(fields),
                                              speculation_enabled=enabled if config.mtp else None)
            stage.update(advance=1)

        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
        for enabled in modes:
            suffix = "-no-mtp" if config.mtp and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            # Width-one speculative rounds provide decode for requests that maintain draft state.
            decode_sizes = () if enabled else reversed(batch_sizes)
            for mode, sizes in (("prefill", reversed(prefill_sizes)), ("decode", decode_sizes)):
                for capacity in sizes:
                    prefill = mode == "prefill"
                    rows = 1 if prefill else capacity
                    name = f"{mode}{capacity}" + (suffix if prefill else "")
                    metadata = Metadata.allocate(capacity, rows, blocks, device)
                    reducing = prefill_collective if prefill and capacity >= DMA_PREFILL_ROWS else collective
                    decoder = PreparedDecoder(
                        mode_weights, metadata, pool, mode=mode, runtime=reducing,
                        vocabulary_runtime=vocabulary_collective, coordinator=coordinator, session=session,
                        name=name, workspace=arena, examples=examples, overlap=config.stream_overlap,
                        a4_prefill=prefill, context=context)
                    batch = PreparedBatch(
                        inputs, requests, metadata, mode=mode, shard=shard, pool=pool, page_tokens=config.page_tokens)
                    # Validation reduces request flags even when the decoder uses DMA for its full hidden matrices.
                    forward = PreparedGeneration(decoder, batch, completion, frame, sequence, runtime=collective,
                        coordinator=coordinator, session=session, name=name + ".generation", workspace=arena,
                        context_factory=draft_context if enabled else None)
                    add(name, forward, mode, rows, capacity if prefill else 1,
                        (*forward_inputs, "draft_page_tables") if enabled else forward_inputs, enabled)
        if speculation is not None:
            for name, forward, rows, width in _speculative_rounds(speculation, shapes, examples):
                add(name, forward, "speculative", rows, width, (*forward_inputs, "draft_page_tables"), True)

        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        for enabled in modes:
            suffix = "-no-mtp" if config.mtp and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for capacity in reversed(batch_sizes):
                name = f"resume{capacity}" + suffix
                forward = PreparedResume(mode_weights, requests, pool, inputs, completion, frame, sequence,
                    rows=capacity, session=session, name=name, workspace=arena, **collectives)
                add(name, forward, "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"), enabled)
                for mode in ("init", "restore", "snapshot"):
                    name = f"{mode}{capacity}" + suffix
                    forward = PreparedMaintenance(mode, requests, pool, commands, inputs, completion, frame, sequence,
                        runtime=collective, coordinator=coordinator, session=session, name=name, capacity=capacity,
                        admission_buffers=admission, page_tokens=config.page_tokens, draft_state=enabled,
                        trailing_pages=pool.draft_pages() if enabled else (),
                        trailing_tables=draft_tables if enabled else None)
                    fields = (row_inputs if mode == "snapshot"
                              else ("request_state_rows", *admission.__dataclass_fields__))
                    add(name, forward, mode, capacity, 1,
                        (*fields, "page_tables", *(("draft_page_tables",) if enabled else ()), *commands.buffers()),
                        enabled)

    del metadata, decoder, batch, forward
    # Serving graphs retain plan state such as PCIe gather selectors, so tuning uses persistent
    # core storage. Benchmark fixtures and graph warmups use their own transient pools.
    with phase(progress, "Prepare and tune kernels") as stage:
        tuning = session.tune(show_progress=progress is not None and rank == 0, console=stage.console)
        examples.clear()
        arena.release_preparation()
    release_unused()
    torch.cuda.empty_cache()
    core_storage.seal_low_window()
    stream, graph_pool = torch.cuda.Stream(device=device), core_storage.graph_pool.id

    def materialize():
        # Snapshot graphs need distinct live and destination rows during warmup and capture.
        core_storage.grow("STATE_ROWS", capture_state_rows)
        pool.memory_capacity[0] = capture_state_rows
        pool.clear_for_preparation()

    graphs, compiled = capture_forwards(
        forwards, signatures, session=session, device=device, stream=stream, pool=graph_pool,
        collective=collective, coordinator=coordinator, compile_decoder=config.compile_decoder,
        progress=progress, cache_root=config.kernel_cache, retain_graphs=config.retain_graphs,
        materialize=materialize, warmup_storage=core_storage, compile_kinds=_COMPILED_KINDS)
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    release_unused()

    tokenizer_path = metadata_path / "tokenizer.json"
    assets = {
        "tokenizer": {
            "path": str(tokenizer_path),
            "sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        },
        "chat_template": chat_template_asset(metadata_path),
    }
    generation = json.loads((metadata_path / "generation_config.json").read_text())
    sampling_defaults = (RECIPE.sampling_defaults.as_dict()
                         if config.sampling_defaults is None else config.sampling_defaults)
    server_config = dict(
        identity=identity, model_id=snapshot.name, max_sequence_tokens=config.context,
        prefill_chunk_size=config.prefill_chunk_size,
        pages=pages, state_rows=state_rows, snapshots=snapshots, page_tokens=config.page_tokens,
        frontend=prepare_frontend(metadata_path, eos_token_ids=generation["eos_token_id"]),
        sampling_defaults=sampling_defaults, assets=assets, model_contract=prepare_contract(
            signatures, buffers, pool, vocabulary=model.vocabulary, page_tokens=config.page_tokens,
            draft_lag=1 if config.mtp else None))
    if config.mtp:
        server_config.update(
            speculative_widths=config.speculative_widths, speculative_fixed_width=config.speculative_fixed_width,
            speculative_token_capacity=speculative_token_capacity(
                config.max_active, max_width, config.speculative_token_capacity))
    free, total = torch.cuda.mem_get_info(device)
    backed_rows = int(pool.memory_capacity[0].item())
    memory = dict(
        rank=rank, world_size=shard.world_size, device=config.devices[rank], weights_bytes=weights.allocated_bytes,
        expert_scale_compression=config.expert_scale_compression, mapped_host_bytes=0, offloaded_bytes=0,
        continuation_bytes=pool.backing.nbytes, state_rows=state_rows, preparation_state_rows=backed_rows,
        preparation_state_bytes=backed_rows * layout.row_bytes, pages=pages, page_bytes=page_size,
        page_tokens=config.page_tokens, context_parallel_size=dcp_size, kv_bytes=pages * page_size,
        speculative_shapes=shapes,
        completion_output_bytes=completion.nbytes, operator_scratch_bytes=arena.nbytes, graphs=len(graphs),
        prefill_capacities=prefill_sizes, free_device_bytes=free, total_device_bytes=total,
        headroom_bytes=config.headroom_bytes, tuning=tuning, compiled_decoder=config.compile_decoder)
    return PreparedModel(
        rebuild_weights=declare_weights(
            weights, components=("embedding", "norm", "head", *(("draft",) if config.mtp else ()))),
        device=config.devices[rank], graphs=graphs, buffers=buffers, signatures=signatures,
        max_active=config.max_active,
        session=session, server_config=server_config, memory_report=memory, export_zero_ranges=completion.zero_ranges(),
        resources=(weights, pool, requests, inputs, admission, commands, forwards, compiled, stream, graph_pool,
                   session, arena, coordinator, collective, prefill_collective, vocabulary_collective,
                   result_collective, context, speculation),
        close_resources=context_resources +
                        tuple(c for c in (result_collective, vocabulary_collective, prefill_collective, collective)
                              if c is not None))
