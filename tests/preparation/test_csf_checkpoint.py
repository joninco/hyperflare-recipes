# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Inspect the logical source inventory and physical lossless scale container."""

import hashlib
import json

import pytest

from ignition.preparation.checkpoint import CheckpointError, inspect_indexed_checkpoint


def container(root, *, change=None):
    metadata, tensors = root / "metadata", root / "tensors"
    metadata.mkdir()
    tensors.mkdir()
    file = "weights.safetensors"
    index = {"weight_map": {"experts.0.w1.weight": file, "experts.0.w1.scale": file}}
    assets = {"config.json": {"architectures": ["DeepseekV41ForCausalLM"]}, "tokenizer.json": {}, "tokenizer_config.json": {},
              "model.safetensors.index.json": index}
    hashes = {}
    for name, value in assets.items():
        data = json.dumps(value).encode()
        (metadata / name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    header = {
        "experts.0.w1.weight": {"dtype": "I8", "shape": [32, 64], "data_offsets": [0, 2048]},
        "experts.0.w1.scale.mxfp4_csf_fixed": {"dtype": "U8", "shape": [64], "data_offsets": [2048, 2112]},
        "experts.0.w1.scale.mxfp4_csf_exceptions": {"dtype": "U32", "shape": [1], "data_offsets": [2112, 2116]},
    }
    if change is not None:
        change(header)
    raw = json.dumps(header).encode()
    (tensors / file).write_bytes(len(raw).to_bytes(8, "little") + raw + bytes(2116))
    manifest = dict(schema="lil-mxfp4-csf-checkpoint/1", codec="row-base-offset1-u24-exceptions/1",
        compressed_scale_count=1, metadata_sha256=hashes,
        compressed_weight_file_bytes=(tensors / file).stat().st_size,
        shards=[dict(file=file, target_file_bytes=(tensors / file).stat().st_size)])
    (root / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def test_container_keeps_physical_paths_and_logical_scale_identity(tmp_path):
    container(tmp_path)
    result = inspect_indexed_checkpoint(tmp_path)
    assert result.compressed_scales == {"experts.0.w1.scale"}
    assert result.metadata_path == tmp_path / "metadata"
    assert result.index_path is None
    assert result.shard_paths == (tmp_path / "tensors/weights.safetensors",)
    assert result.tensors["experts.0.w1.scale.mxfp4_csf_fixed"].shape == (64,)


@pytest.mark.parametrize("field,value", [("compressed_scale_count", 2), ("codec", "unknown")])
def test_container_rejects_manifest_inconsistency(tmp_path, field, value):
    manifest = container(tmp_path)
    manifest[field] = value
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(CheckpointError):
        inspect_indexed_checkpoint(tmp_path)


def test_container_rejects_changed_source_metadata(tmp_path):
    container(tmp_path)
    (tmp_path / "metadata/config.json").write_text('{"changed": true}')
    with pytest.raises(CheckpointError, match="metadata differs"):
        inspect_indexed_checkpoint(tmp_path)


def test_container_rejects_scale_geometry(tmp_path):
    container(tmp_path, change=lambda h: h["experts.0.w1.scale.mxfp4_csf_fixed"].update(shape=[32, 2]))
    with pytest.raises(CheckpointError, match="scale plane geometry"):
        inspect_indexed_checkpoint(tmp_path)


def test_container_rejects_unmapped_physical_tensor(tmp_path):
    def rename(header):
        header["unexpected"] = header.pop("experts.0.w1.scale.mxfp4_csf_exceptions")
    container(tmp_path, change=rename)
    with pytest.raises(CheckpointError, match="encoded pair|source inventory"):
        inspect_indexed_checkpoint(tmp_path)


def test_local_model_resolution_uses_container_metadata_and_checks_missing_shards(tmp_path):
    from hyperflare_recipes.recipes import resolve

    declared = container(tmp_path)
    model = resolve(str(tmp_path))
    assert model.recipe.name == "deepseek41"
    assert model.checkpoint.stored_bytes == declared["compressed_weight_file_bytes"]
    model.verify(tmp_path)
    assert model.cached(tmp_path)
    (tmp_path / "tensors/weights.safetensors").unlink()
    assert not model.cached(tmp_path)
    # Metadata verification precedes downloading missing tensors.
    model.verify(tmp_path)


def test_manifest_with_an_object_schema_reads_as_a_plain_checkpoint(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"schema": {"name": "lil-nvfp4-csf-checkpoint/1"}}))
    header = json.dumps({"w": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}}).encode()
    (tmp_path / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + bytes(4))
    assert inspect_indexed_checkpoint(tmp_path).shard_paths == (tmp_path / "model.safetensors",)


def nvfp4_container(root, *, fixed_shape=(32 * 3,)):
    """A 32x64 NVFP4 projection whose packed weight and scale planes lie in different shards."""
    metadata, tensors = root / "metadata", root / "tensors"
    metadata.mkdir()
    tensors.mkdir()
    index = {"weight_map": {"experts.0.up_proj.weight": "a.safetensors", "experts.0.up_proj.weight_scale": "b.safetensors",
                            "experts.0.up_proj.weight_scale_2": "b.safetensors"}}
    assets = {"config.json": {"architectures": ["GlmMoeDsaForCausalLM"]}, "tokenizer.json": {}, "tokenizer_config.json": {},
              "model.safetensors.index.json": index}
    hashes = {}
    for name, value in assets.items():
        data = json.dumps(value).encode()
        (metadata / name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    fixed = 1
    for extent in fixed_shape:
        fixed *= extent
    headers = {
        "a.safetensors": {"experts.0.up_proj.weight": {"dtype": "U8", "shape": [32, 32], "data_offsets": [0, 1024]}},
        "b.safetensors": {
            "experts.0.up_proj.weight_scale.nvfp4_csf_fixed": {"dtype": "U8", "shape": list(fixed_shape), "data_offsets": [0, fixed]},
            "experts.0.up_proj.weight_scale.nvfp4_csf_exceptions": {"dtype": "U32", "shape": [2], "data_offsets": [fixed, fixed + 8]},
            "experts.0.up_proj.weight_scale_2": {"dtype": "F32", "shape": [], "data_offsets": [fixed + 8, fixed + 12]}},
    }
    shards = []
    for file, header in headers.items():
        raw = json.dumps(header).encode()
        payload = max(entry["data_offsets"][1] for entry in header.values())
        (tensors / file).write_bytes(len(raw).to_bytes(8, "little") + raw + bytes(payload))
        shards.append(dict(file=file, target_file_bytes=(tensors / file).stat().st_size))
    manifest = dict(schema="lil-nvfp4-csf-checkpoint/1", codec="byte-window4-fixed-stream-u24-exceptions/1",
        compressed_scale_count=1, metadata_sha256=hashes,
        compressed_weight_file_bytes=sum(shard["target_file_bytes"] for shard in shards), shards=shards)
    (root / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def test_nvfp4_container_pairs_scale_planes_with_a_weight_in_another_shard(tmp_path):
    nvfp4_container(tmp_path)
    result = inspect_indexed_checkpoint(tmp_path)
    # Four scale columns of four bits each occupy two bytes beside every row's base.
    assert result.compressed_scales == {"experts.0.up_proj.weight_scale"}


def test_nvfp4_container_rejects_mxfp4_plane_geometry(tmp_path):
    # An MXFP4 plane of the same matrix would hold one bit per scale.
    nvfp4_container(tmp_path, fixed_shape=(32 * 2,))
    with pytest.raises(CheckpointError, match="scale plane geometry"):
        inspect_indexed_checkpoint(tmp_path)


def test_nvfp4_container_rejects_another_codec(tmp_path):
    manifest = nvfp4_container(tmp_path)
    manifest["codec"] = "row-base-offset1-u24-exceptions/1"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(CheckpointError, match="scale codec"):
        inspect_indexed_checkpoint(tmp_path)


def test_queue_csf_sources_reshapes_flat_nvfp4_fixed_planes(monkeypatch):
    import torch
    from types import SimpleNamespace
    import b12x.loader
    from hyperflare_recipes.components.weights import DirectWeightLoader

    seen = {}

    def fake_stage(components, *, rows, columns, quantization, device, encoding, copy, allocate, **selection):
        seen["shapes"] = [tuple(fixed.shape) for fixed, _ in components]
        seen["quantization"] = quantization
        seen["encoding"] = encoding
        return SimpleNamespace(components=(), starts=torch.zeros(1, dtype=torch.int32))

    monkeypatch.setattr(b12x.loader, "stage_csf_sources", fake_stage)
    loader = DirectWeightLoader.__new__(DirectWeightLoader)
    loader.device = torch.device("cpu")
    loader._session = SimpleNamespace(concatenate=lambda dst, srcs: None)
    # 32 rows, 4 scale columns -> 2 slabs of 16 * (1 + ceil(16/8)) = 48 bytes each -> 96 bytes flat.
    loader._sources = {
        "e.0.weight_scale.nvfp4_csf_fixed": torch.zeros((96,), dtype=torch.uint8),
        "e.0.weight_scale.nvfp4_csf_exceptions": torch.zeros((2,), dtype=torch.uint32),
    }
    loader._queue_csf_sources(("e.0.weight_scale",), rows=32, columns=4, quantization="nvfp4")
    assert seen == {"shapes": [(2, 48)], "quantization": "nvfp4", "encoding": "csf"}


def test_nvfp4_expert_scale_vectors_collects_and_validates():
    import torch
    from hyperflare_recipes.components.weights import nvfp4_expert_scale_vectors

    def make_sources(gate_w2=2.0, up_w2=2.0, gate_in=0.5, up_in=0.25, down_w2=4.0, down_in=0.125):
        return {
            "e.0.gate_proj.weight_scale_2": torch.tensor(gate_w2, dtype=torch.float32),
            "e.0.gate_proj.input_scale": torch.tensor(gate_in, dtype=torch.float32),
            "e.0.up_proj.weight_scale_2": torch.tensor(up_w2, dtype=torch.float32),
            "e.0.up_proj.input_scale": torch.tensor(up_in, dtype=torch.float32),
            "e.0.down_proj.weight_scale_2": torch.tensor(down_w2, dtype=torch.float32),
            "e.0.down_proj.input_scale": torch.tensor(down_in, dtype=torch.float32),
        }

    w13, w2, a1, a2 = nvfp4_expert_scale_vectors(make_sources(), ("e.0",))
    assert w13.tolist() == [2.0] and w2.tolist() == [4.0]
    assert a1.tolist() == [2.0] and a2.tolist() == [8.0]

    with pytest.raises(ValueError, match="gate/up weight global scales differ"):
        nvfp4_expert_scale_vectors(make_sources(gate_w2=2.0, up_w2=3.0), ("e.0",))

    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite positive FP32 scalar"):
            nvfp4_expert_scale_vectors(make_sources(down_in=bad), ("e.0",))

    with pytest.raises(ValueError, match="reciprocal scales must remain finite"):
        nvfp4_expert_scale_vectors(make_sources(down_in=1e-40), ("e.0",))


def test_draft_experts_quantization_parameter_validation_and_reproduction():
    from dataclasses import dataclass
    from types import SimpleNamespace
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext, RecipeParameters, SpeculationParameters
    from hyperflare_recipes.parameters import DraftQuantizationParameters

    @dataclass(frozen=True)
    class Root(RecipeParameters):
        draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
            draft_head_choices=("nvfp4",), draft_experts_choices=("nvfp4",),
        )

    spec_on = SpeculationParameters(draft_tokens=5, max_draft_tokens=7)
    spec_off = SpeculationParameters(draft_tokens=0, max_draft_tokens=7)
    defaults = Root(speculation=spec_on)
    active = DraftQuantizationParameters(
        draft_head_quantization="nvfp4",
        draft_experts_quantization="nvfp4",
        draft_head_choices=("nvfp4",),
        draft_experts_choices=("nvfp4",),
    )
    ckpt = SimpleNamespace(alias="glm-5.3")

    ctx_on = ParameterContext(checkpoint=ckpt, root=Root(speculation=spec_on, draft_quantization=active), defaults=defaults)
    active.validate(ctx_on)
    assert "--draft-experts-quantization" in active.reproduction_args(ctx_on)
    assert active.to_dict(ctx_on)["speculation"]["draft_experts_quantization"] == "nvfp4"
    assert "draft experts NVFP4" in active.status_parts(ctx_on)[0]

    bad_choice = DraftQuantizationParameters(
        draft_experts_quantization="fp8", draft_experts_choices=("nvfp4",),
    )
    with pytest.raises(UsageError, match="--draft-experts-quantization fp8"):
        bad_choice.validate(ParameterContext(checkpoint=ckpt, root=Root(speculation=spec_on, draft_quantization=bad_choice), defaults=defaults))

    experts_only = DraftQuantizationParameters(
        draft_experts_quantization="nvfp4", draft_experts_choices=("nvfp4",),
    )
    with pytest.raises(UsageError, match="draft experts quantization requires positive learned draft depth"):
        experts_only.validate(ParameterContext(checkpoint=ckpt, root=Root(speculation=spec_off, draft_quantization=experts_only), defaults=defaults))
