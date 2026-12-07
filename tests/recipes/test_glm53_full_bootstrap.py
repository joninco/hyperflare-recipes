# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM 5.3 preparation geometry, page and state layout, contract codec, and declared costs."""

from dataclasses import replace
import os
from pathlib import Path

import pytest
import torch

from ignition import planning
from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.parameters import PromptLogprobsParameters, SpeculationParameters
from ignition.preparation import contract as c
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from hyperflare_recipes.parameters import DraftQuantizationParameters, ExpertScaleCompressionParameters
from hyperflare_recipes.recipes.glm53_full.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.glm53_full.contract import FRONTEND, checkpoint_encoding
from hyperflare_recipes.recipes.glm53_full.frontend import chat_template_asset, chat_template_patch
from hyperflare_recipes.recipes.glm53_full.recipe import RECIPE, Glm53FullParameters

SNAPSHOT = os.environ.get("FLARE_GLM53_FULL_SNAPSHOT")
requires_snapshot = pytest.mark.skipif(not SNAPSHOT, reason="requires FLARE_GLM53_FULL_SNAPSHOT")
WORLD = 8


@pytest.fixture(scope="module")
def manifest():
    return inspect_indexed_checkpoint(Path(SNAPSHOT))


@pytest.fixture(scope="module")
def config(manifest):
    from hyperflare_recipes.recipes.glm53_full.config import ModelConfig

    return ModelConfig.load(manifest.metadata_path)


def test_default_preparation_backs_one_chunk_and_two_pages_per_request():
    config = PreparationConfig()
    assert len(config.devices) == WORLD
    assert config.page_tokens == 2048
    assert config.preparation_pages == 4096 // 2048 + 2 * 8
    dcp4 = PreparationConfig(
        parameters=replace(
            config.parameters,
            context_parallel=replace(config.parameters.context_parallel, size=4),
        )
    )
    assert dcp4.page_tokens == 1024
    assert dcp4.preparation_pages == 4096 // 1024 + 2 * 8
    no_dcp = PreparationConfig(
        parameters=replace(
            config.parameters,
            context_parallel=replace(config.parameters.context_parallel, enabled=False),
        )
    )
    assert no_dcp.page_tokens == 256
    assert no_dcp.preparation_pages == 4096 // 256 + 2 * 8
    narrow = PreparationConfig(
        parameters=Glm53FullParameters(
            max_concurrency=3,
            prefill_chunk=512,
            context_parallel=replace(Glm53FullParameters().context_parallel, enabled=False),
        )
    )
    assert narrow.preparation_pages == 2 + 2 * 4
    assert config.tuning_state_rows == 9
    assert PreparationConfig(parameters=Glm53FullParameters(max_concurrency=1)).tuning_state_rows == 3


@pytest.mark.parametrize("values", [
    {"devices": ()},
    {"devices": tuple(range(4))},
    {"devices": (0,) * 8},
    {"devices": (-1, *range(1, 8))},
    {"context": 513},
    {"context": 2097152},
    {"parameters": Glm53FullParameters(prefill_chunk=4097)},
    {"context": 256, "parameters": Glm53FullParameters(prefill_chunk=512)},
    {"parameters": Glm53FullParameters(max_concurrency=65)},
    {"snapshot_budget_bytes": 0},
    {"headroom_bytes": -1},
    {"parameters": Glm53FullParameters(prompt_logprobs=PromptLogprobsParameters(enabled=True))},
])
def test_invalid_prepared_geometry_rejects_before_gpu_use(values):
    with pytest.raises((ValueError, TypeError)):
        PreparationConfig(**values)


def test_recipe_declares_csf_and_plain_checkpoints_and_fits_both():
    aliases = [ckpt.alias for ckpt in RECIPE.checkpoints]
    assert aliases == ["glm-5.3", "glm-5.3-nvfp4"]
    csf, plain = RECIPE.checkpoints
    assert csf.repository == "local-inference-lab/GLM-5.3-NVFP4-CSF"
    assert csf.stored_bytes == 442_830_659_868
    assert csf.device_bytes == 442_793_998_244
    assert csf.draft_bytes == 19_905_841_664
    assert csf.expansion_bytes == 22_001_268_828
    assert csf.scale_compressed_device_bytes == {"csf": 442_793_998_244 - 22_001_268_828}
    assert RECIPE.weights_bytes(csf, WORLD) == -(-442_793_998_244 // WORLD)
    native_params = replace(
        RECIPE.parameters,
        expert_scale_compression=ExpertScaleCompressionParameters(encoding=None),
    )
    assert RECIPE.weights_bytes(csf, WORLD, native_params) == -(-464_795_267_072 // WORLD)
    assert plain.repository == "local-inference-lab/GLM-5.3-NVFP4"
    assert plain.stored_bytes == 464_823_066_832
    assert plain.device_bytes == 464_795_267_072
    assert plain.draft_bytes == 19_905_841_664
    assert plain.scale_compressed_device_bytes == {"csf": 442_793_998_244}
    assert RECIPE.weights_bytes(plain, WORLD) == -(-442_793_998_244 // WORLD)
    assert RECIPE.weights_bytes(plain, WORLD, native_params) == -(-464_795_267_072 // WORLD)

    devices = tuple(
        planning.Gpu(index, "NVIDIA RTX PRO 6000 Blackwell", f"GPU-{index}", 96 << 30, 95 << 30, (12, 0))
        for index in range(WORLD)
    )
    for checkpoint in RECIPE.checkpoints:
        plan = planning.fit(RECIPE, checkpoint, devices)
        assert plan.world_size == WORLD
        assert plan.parameters.expert_scale_compression.encoding == "csf"
        assert plan.speculation is not None and plan.speculation.draft_tokens == 5
        native_params = replace(
            RECIPE.parameters,
            expert_scale_compression=ExpertScaleCompressionParameters(encoding=None),
        )
        native_plan = planning.fit(RECIPE, checkpoint, devices, parameters=native_params)
        assert native_plan.parameters.expert_scale_compression.encoding is None

    optin_params = replace(
        RECIPE.parameters,
        draft_quantization=DraftQuantizationParameters(
            draft_head_quantization="nvfp4",
            draft_experts_quantization="nvfp4",
            draft_head_choices=("nvfp4",),
            draft_experts_choices=("nvfp4",),
        ),
    )
    optin_plan = planning.fit(RECIPE, csf, devices, parameters=optin_params)
    assert optin_plan.parameters.draft_quantization.draft_head_quantization == "nvfp4"
    assert optin_plan.parameters.draft_quantization.draft_experts_quantization == "nvfp4"


def test_checkpoint_encoding_uses_index_132_for_indexer_and_bytes_for_latent():
    from ignition.preparation import runtime_core_pb2 as p
    from hyperflare_recipes.recipes.glm53_full.config import ARCHITECTURE, ModelConfig, _REQUIRED
    from hyperflare_recipes.recipes.glm53_full.pool import ContinuationPool

    assert checkpoint_encoding("cache.layer0.indexer", torch.uint8, (4, 64, 132)) == c.CodecEncoding.INDEX_132
    assert checkpoint_encoding("cache.draft.indexer", torch.uint8, (256 * 132,)) == c.CodecEncoding.INDEX_132
    assert checkpoint_encoding("draft.indexer", torch.uint8, (2, 256 * 132)) == c.CodecEncoding.INDEX_132
    # Rejection control: 656-byte GLM_NSA latent records must remain raw BYTES, never LATENT_528.
    assert checkpoint_encoding("cache.layer0.latent", torch.uint8, (4, 64, 656)) == c.CodecEncoding.BYTES
    assert checkpoint_encoding("cache.layer0.latent", torch.uint8, (256 * 656,)) == c.CodecEncoding.BYTES
    assert checkpoint_encoding("draft.latent", torch.uint8, (2, 256 * 656)) == c.CodecEncoding.BYTES

    # Exercise ignition.preparation.contract.codec_layout end-to-end with real torch.dtype values.
    cfg = ModelConfig.from_dict({
        **_REQUIRED,
        "architectures": [ARCHITECTURE],
        "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
        "num_hidden_layers": 2,
        "indexer_types": ["full", "shared"],
        "mlp_layer_types": ["dense", "sparse"],
        "rms_norm_eps": 1e-5,
        "routed_scaling_factor": 2.5,
        "quantization_config": {
            "quant_method": "modelopt", "quant_algo": "NVFP4", "kv_cache_quant_algo": None,
            "ignore": ["lm_head"],
            "config_groups": {"group_0": {
                "targets": ["Linear"],
                "weights": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16},
                "input_activations": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16},
            }},
        },
    })
    pool = ContinuationPool.for_model(cfg, 2, 1, "cpu", draft=True)
    buffers = {"state_pool": pool.backing, **{f"cache.{name}": tensor for name, tensor in pool.pages.items()}}
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    regions = [
        dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0),
        *(c.history_region(buffers, f"cache.{name}", tensor, p.PAGED_LATENT) for name, tensor in pool.pages.items()),
    ]
    layout = c.codec_layout(pool, regions, buffers, field_encoding=checkpoint_encoding)
    assert layout is not None
    by_buffer = {entry["buffer"]: entry["encoding"] for entry in layout["fields"] if entry["buffer"] != "state_pool"}
    assert by_buffer["cache.layer0.indexer"] == c.CodecEncoding.INDEX_132
    assert by_buffer["cache.draft.indexer"] == c.CodecEncoding.INDEX_132
    assert by_buffer["cache.layer0.latent"] == c.CodecEncoding.BYTES
    assert by_buffer["cache.layer1.latent"] == c.CodecEncoding.BYTES
    assert by_buffer["cache.draft.latent"] == c.CodecEncoding.BYTES
    assert c.CodecEncoding.LATENT_528 not in by_buffer.values()


def test_chat_template_patch_rejects_unrecognized_template_bytes(tmp_path):
    with pytest.raises(ValueError, match="no bundled chat template patch"):
        chat_template_patch(b"{{ 'modified' }}")
    (tmp_path / "chat_template.jinja").write_bytes(b"{{ 'modified' }}")
    with pytest.raises(ValueError, match="no bundled chat template patch"):
        chat_template_asset(tmp_path)


@requires_snapshot
def test_chat_template_asset_annotates_snapshot(manifest):
    asset = chat_template_asset(manifest.metadata_path)
    assert asset["sha256"] and "{%- mark -%}" in asset["text"]


@requires_snapshot
def test_pages_hold_a_latent_record_in_every_layer_and_an_index_key_in_selecting_layers(config):
    from hyperflare_recipes.recipes.glm53_full.pool import ContinuationPool, page_bytes, page_specs

    specs = dict(page_specs(config))
    selecting = [layer for layer in range(config.layers) if config.selects(layer)]
    assert len(selecting) == 21 and len(specs) == config.layers + len(selecting)
    assert page_bytes(config) == 256 * (78 * 656 + 21 * 132)
    pool = ContinuationPool.for_model(config, 3, 2, "cpu")
    assert pool.latent(5).shape == (8, 64, 656) and pool.index(5) is None
    assert pool.latent(6).shape == (8, 64, 656) and pool.index(6).shape == (8, 64 * 132)
    # A continuation row holds one partial page of every region beside the hidden state and token count.
    for name, (nbytes,) in specs.items():
        assert pool.region(name).shape == (3, nbytes)
    assert pool.last_hidden.shape == (3, 6144) and pool.last_hidden.dtype == torch.bfloat16
    assert pool.region("consumed_tokens").shape == (3, 1)
    for value in pool.pages.values():
        value.fill_(1)
    pool.backing.fill_(1)
    pool.clear_for_preparation()
    assert not pool.backing.count_nonzero() and not any(value.count_nonzero() for value in pool.pages.values())


@requires_snapshot
def test_declared_costs_equal_the_prepared_layout(manifest, config):
    from hyperflare_recipes.recipes.glm53_full.pool import continuation_layout, page_bytes

    plain_costs = RECIPE.costs(WORLD, None)
    draft_costs = RECIPE.costs(WORLD, SpeculationParameters(draft_tokens=5, max_draft_tokens=7))
    plain_layout = continuation_layout(config, draft=False)
    draft_layout = continuation_layout(config, draft=True)
    assert plain_costs.page_bytes == page_bytes(config, draft=False)
    assert plain_costs.state_row_bytes == plain_layout.row_bytes and plain_layout.row_bytes % 256 == 0
    assert draft_costs.page_bytes == page_bytes(config, draft=True)
    assert draft_costs.state_row_bytes == draft_layout.row_bytes and draft_layout.row_bytes % 256 == 0
    assert RECIPE.page_tokens == 256 and RECIPE.tensor_parallel == (WORLD,)
    if not getattr(manifest, "compressed_scales", frozenset()):
        plain = RECIPE.checkpoints[1]
        assert plain.stored_bytes == sum((Path(SNAPSHOT) / shard.path).stat().st_size for shard in manifest.shards)
        assert plain.device_bytes == sum(tensor.nbytes for tensor in manifest.tensors.values())
        assert plain.draft_bytes == sum(
            tensor.nbytes for name, tensor in manifest.tensors.items()
            if name.startswith(f"model.layers.{config.draft_layer}.")
        )


def test_frontend_syntax_matches_glm53_with_rejected_media_delimiters():
    from hyperflare_recipes.recipes.glm53.contract import FRONTEND as flash

    # GLM 5.3 Flash rejects ordinary `<|image|>` / `<|video|>` placeholders (154854, 154855) when
    # vision is disabled; text-only GLM 5.3 rejects only the six special media-delimiter tokens.
    assert {k: v for k, v in FRONTEND.items() if k != "rejected_tokens"} == {
        k: v for k, v in flash.items() if k != "rejected_tokens"
    }
    assert FRONTEND["rejected_tokens"] == [154830, 154831, 154832, 154833, 154834, 154835]


def test_model_config_validates_attention_scale_and_positive_scalars():
    from hyperflare_recipes.recipes.glm53_full.config import ARCHITECTURE, ModelConfig, _REQUIRED

    valid = {
        **_REQUIRED,
        "architectures": [ARCHITECTURE],
        "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
        "num_hidden_layers": 2,
        "indexer_types": ["full", "shared"],
        "mlp_layer_types": ["dense", "sparse"],
        "rms_norm_eps": 1e-5,
        "routed_scaling_factor": 2.5,
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "kv_cache_quant_algo": None,
            "ignore": ["lm_head"],
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16},
                    "input_activations": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16},
                }
            },
        },
    }
    parsed = ModelConfig.from_dict(valid)
    assert parsed.qk_head_dim == 256 and parsed.norm_eps == 1e-5 and parsed.routed_scale == 2.5
    for bad in (
        {**valid, "qk_head_dim": 128},
        {k: v for k, v in valid.items() if k != "qk_head_dim"},
        {**valid, "rms_norm_eps": 0.0},
        {**valid, "rms_norm_eps": True},
        {**valid, "routed_scaling_factor": -1.0},
        {**valid, "routed_scaling_factor": None},
    ):
        with pytest.raises(ValueError):
            ModelConfig.from_dict(bad)


def test_prefill_rows_share_one_index_page_table_without_storage():
    from hyperflare_recipes.recipes.glm53_full.indexer import index_tables, selected_records, selection_pages

    block_table = torch.tensor([[2, -1, 5]], dtype=torch.int32)
    requests = torch.zeros(4096, dtype=torch.int64)
    tables, row_pages = index_tables(block_table, requests, mode="prefill")
    assert row_pages.shape == (4096, 12) and row_pages.stride(0) == 0
    assert row_pages.untyped_storage().data_ptr() == tables.untyped_storage().data_ptr()
    # One selection call reads a block of prefill rows through the same table.
    pages = selection_pages(tables, row_pages[:128], "prefill")
    assert pages.shape == (128, 12) and pages.stride(0) == 0
    assert pages.untyped_storage().data_ptr() == tables.untyped_storage().data_ptr()
    logical = torch.tensor([[65, 2, 260]], dtype=torch.int32)
    positions = torch.tensor([400], dtype=torch.int64)
    selection = selected_records(logical, positions, row_pages[:1])
    assert selection.records.tolist() == [[8 * 64 + 2, 9 * 64 + 1, -1]]
    assert selection.lengths.tolist() == [2]
    with pytest.raises(ValueError):
        index_tables(torch.tensor([[2, -1, 5], [3, 4, -1]], dtype=torch.int32), requests, mode="prefill")


@pytest.mark.parametrize("rows", [1, 4, 8])
def test_decode_rows_of_one_request_read_one_contiguous_index_page_table(rows):
    """A verification round packs several rows of one request; no selecting layer copies their table."""
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.glm53_full.decoder import attention_metadata

    packed = Metadata.allocate(rows, 1, 3, torch.device("cpu"))
    packed.page_table.copy_(torch.tensor([[2, -1, 5]], dtype=torch.int32))
    packed.positions.copy_(torch.arange(520, 520 + rows))
    tables, row_pages = attention_metadata(packed).index_tables
    expected = torch.tensor([[8, 9, 10, 11, -1, -1, -1, -1, 20, 21, 22, 23]], dtype=torch.int32)
    assert torch.equal(tables, expected) and torch.equal(row_pages, expected.expand(rows, -1))
    assert row_pages.is_contiguous()
    if rows == 1:
        assert row_pages.untyped_storage().data_ptr() == tables.untyped_storage().data_ptr()


def test_decode_selection_reads_its_page_table_in_place_and_rejects_strided_views():
    from hyperflare_recipes.recipes.glm53_full.indexer import index_tables, selection_pages

    block_table = torch.tensor([[2, -1, 5]], dtype=torch.int32)
    tables, row_pages = index_tables(block_table, torch.zeros(4, dtype=torch.int64))
    # Each selecting layer passes its selector this tensor itself.
    assert selection_pages(tables, row_pages, "decode") is row_pages
    with pytest.raises(ValueError):
        selection_pages(tables, tables.expand(4, -1), "decode")


def test_draft_page_tables_isolate_branching_requests_at_page_boundary():
    from ignition.preparation.execution import GraphSignature
    from hyperflare_recipes.recipes.glm53_full.config import ARCHITECTURE, ModelConfig, _REQUIRED
    from hyperflare_recipes.recipes.glm53_full.contract import prepare as prepare_contract
    from hyperflare_recipes.recipes.glm53_full.mtp import draft_placement
    from hyperflare_recipes.recipes.glm53_full.pool import ContinuationPool

    cfg = ModelConfig.from_dict({
        **_REQUIRED,
        "architectures": [ARCHITECTURE],
        "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
        "num_hidden_layers": 2,
        "indexer_types": ["full", "shared"],
        "mlp_layer_types": ["dense", "sparse"],
        "rms_norm_eps": 1e-5,
        "routed_scaling_factor": 2.5,
        "quantization_config": {
            "quant_method": "modelopt", "quant_algo": "NVFP4", "kv_cache_quant_algo": None,
            "ignore": ["lm_head"],
            "config_groups": {"group_0": {
                "targets": ["Linear"],
                "weights": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16},
                "input_activations": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16},
            }},
        },
    })
    pool = ContinuationPool.for_model(cfg, 2, 1, "cpu", draft=True)
    assert dict(pool.partial_pages()).keys() == {"layer0.latent", "layer0.indexer", "layer1.latent"}
    assert dict(pool.draft_pages()).keys() == {"draft.latent", "draft.indexer"}
    assert pool.region("draft.latent").shape == (2, 2, 256 * 656)
    assert pool.region("draft.indexer").shape == (2, 2, 256 * 132)

    # At 256 consumed target tokens, two requests share target page 3 and own private pages 5 and 9.
    # Shifted by page_offset=1, draft_page_tables maps logical draft page 0 to each request's private page.
    target_tables = torch.tensor([[3, 5, 6], [3, 9, 10]], dtype=torch.int32)
    draft_tables = torch.tensor([[5, 6, -1], [9, 10, -1]], dtype=torch.int32)
    positions = torch.tensor([255, 255], dtype=torch.int64)
    requests = torch.tensor([0, 1], dtype=torch.int64)
    # Rejection control: using unshifted target_tables collides both requests on physical slot 3 * 256 + 255 = 1023.
    colliding = draft_placement(positions, requests, target_tables)
    assert colliding.token_slots.tolist() == [1023, 1023]
    isolated = draft_placement(positions, requests, draft_tables)
    assert isolated.token_slots.tolist() == [5 * 256 + 255, 9 * 256 + 255]
    # Unmapped negative page entries must resolve to slot -1.
    unmapped = draft_placement(torch.tensor([512, 255], dtype=torch.int64), requests, draft_tables)
    assert unmapped.token_slots.tolist() == [-1, 9 * 256 + 255]

    signatures = {
        "speculative1x2": GraphSignature(
            "speculative", 1, 2,
            ("request_state_rows", "row_slot_ids", "row_generations", "live_rows", "page_tables", "draft_page_tables"),
            speculation_enabled=True,
        ),
    }
    buffers = {"state_pool": pool.backing, "draft_page_tables": draft_tables}
    with_draft = prepare_contract(signatures, buffers, pool, vocabulary=cfg.vocabulary, draft_lag=1)
    assert with_draft["cache"]["page_tables"] == [
        {"buffer": "page_tables", "page_offset": 0},
        {"buffer": "draft_page_tables", "page_offset": 1},
    ]
    without_draft = prepare_contract(signatures, {"state_pool": pool.backing}, pool, vocabulary=cfg.vocabulary)
    assert without_draft["cache"]["page_tables"] == [{"buffer": "page_tables", "page_offset": 0}]


def test_inspect_replacement_preserves_plain_device_bytes_and_handles_legacy_csf_module(tmp_path, monkeypatch):
    from ignition.declaration import Checkpoint
    from ignition.preparation import csf_checkpoint
    from hyperflare_recipes.recipes.glm53_full.recipe import _is_csf_metadata_dir, inspect_replacement

    plain = RECIPE.checkpoints[1]
    replacement = Checkpoint(
        alias="",
        repository=str(tmp_path),
        revision="local",
        architecture=plain.architecture,
        stored_bytes=plain.stored_bytes,
        device_bytes=plain.stored_bytes,
    )
    inspected = inspect_replacement(tmp_path, replacement)
    assert inspected is not None
    assert inspected.stored_bytes == plain.stored_bytes
    assert inspected.device_bytes == plain.device_bytes
    assert inspected.scale_compressed_device_bytes == plain.scale_compressed_device_bytes

    # An ignition build without NVFP4-CSF reader support has no FORMATS mapping; verify CSF detection
    # works without raising, and passing the container root (what an older registry does) raises
    # UsageError rather than silently misclassifying the CSF container as plain NVFP4.
    from ignition.errors import UsageError

    meta = tmp_path / "metadata"
    meta.mkdir()
    (tmp_path / "manifest.json").write_text('{"schema": "lil-nvfp4-csf-checkpoint/1"}\n')
    monkeypatch.delattr(csf_checkpoint, "FORMATS", raising=False)
    assert _is_csf_metadata_dir(meta) is True
    assert inspect_replacement(meta, replacement) is None
    with pytest.raises(UsageError, match="NVFP4-CSF checkpoint reader support"):
        inspect_replacement(tmp_path, replacement)


def test_glm53_full_parameters_validate_chunk_gpu_and_adjust_draft_weight_bytes(monkeypatch):
    from dataclasses import replace

    from ignition.errors import UsageError
    from ignition.planning import Gpu, plan
    from ignition.preparation import csf_checkpoint
    from hyperflare_recipes.recipes.glm53_full.recipe import (
        _DRAFT_EXPERTS_BF16_BYTES,
        _DRAFT_EXPERTS_NVFP4_BYTES,
        _DRAFT_HEAD_NVFP4_RANK_BYTES,
    )

    sm120 = tuple(Gpu(i, "RTX PRO 6000", f"GPU-{i}", 96 << 30, 96 << 30, (12, 0)) for i in range(8))
    sm103 = tuple(Gpu(i, "B300", f"GPU-{i}", 192 << 30, 192 << 30, (10, 3)) for i in range(8))
    checkpoint = RECIPE.checkpoints[0]
    plain_checkpoint = RECIPE.checkpoints[1]
    base_params = RECIPE.parameters

    # Without an NVFP4-CSF-capable ignition reader, planning the primary glm-5.3 alias fails before download
    # while plain glm-5.3-nvfp4 continues to plan cleanly.
    with monkeypatch.context() as legacy:
        legacy.delattr(csf_checkpoint, "FORMATS", raising=False)
        with pytest.raises(UsageError, match="NVFP4-CSF checkpoint reader support"):
            plan(RECIPE, checkpoint, sm120, parameters=base_params)
        plain_plan = plan(RECIPE, plain_checkpoint, sm120, parameters=base_params)
        assert plain_plan.fits

    # Prefill chunk must be a multiple of 128 in the planner as well as PreparationConfig.
    for bad_chunk in (64, 192):
        bad_params = replace(base_params, prefill_chunk=bad_chunk)
        with pytest.raises(UsageError, match="multiple of 128"):
            plan(RECIPE, checkpoint, sm120, parameters=bad_params)

    # SM103 GPUs are rejected at planning time rather than failing later during A4 prefill loading.
    with pytest.raises(UsageError, match="SM120 or SM121"):
        plan(RECIPE, checkpoint, sm103, parameters=base_params)

    # Draft quantization adjusts per-rank planned weight bytes in opposite directions.
    base_plan = plan(RECIPE, checkpoint, sm120, parameters=base_params)
    head_params = replace(
        base_params,
        draft_quantization=replace(base_params.draft_quantization, draft_head_quantization="nvfp4"),
    )
    head_plan = plan(RECIPE, checkpoint, sm120, parameters=head_params)
    assert head_plan.weights_bytes - base_plan.weights_bytes == _DRAFT_HEAD_NVFP4_RANK_BYTES

    experts_params = replace(
        base_params,
        draft_quantization=replace(base_params.draft_quantization, draft_experts_quantization="nvfp4"),
    )
    experts_plan = plan(RECIPE, checkpoint, sm120, parameters=experts_params)
    expected_savings = (_DRAFT_EXPERTS_BF16_BYTES - _DRAFT_EXPERTS_NVFP4_BYTES) // 8
    assert base_plan.weights_bytes - experts_plan.weights_bytes == expected_savings

    # Disabling speculation ignores draft quantization byte deltas.
    no_mtp_plan = plan(RECIPE, checkpoint, sm120, parameters=base_params.without_speculation())
    assert no_mtp_plan.weights_bytes < base_plan.weights_bytes


