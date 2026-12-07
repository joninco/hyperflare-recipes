# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM 5.3 (`GlmMoeDsaForCausalLM`) checkpoints, parameters, serving range, and memory costs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults, SamplingRange
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, RecipeParameters, SpeculationParameters
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    ExpertScaleCompressionParameters,
    HybridContextParallelParameters,
    NativeDenseActivationsParameters,
    StreamOverlapParameters,
)

# Each 256-token page holds a 656-byte latent record for every decoder layer and a 132-byte
# index key for each of the 21 selecting layers. The draft layer adds one latent and one index region.
_PAGE_BYTES = 256 * (78 * 656 + 21 * 132)
_DRAFT_PAGE_BYTES = 256 * (656 + 132)
# Continuation row: partial page of every target region, two saved pages of each draft region for the
# one-page-shifted draft table, BF16 last_hidden[6144], and int64 consumed_tokens[1], 256-aligned.
_STATE_ROW_BYTES = 13_821_184
_DRAFT_STATE_ROW_BYTES = 14_224_640
# Replicated weights (embeddings, norms, low-rank inputs, indexers, routers) plus graphs, scratch, and collectives.
_REPLICATED_BYTES = 5_050_590_720
_GRAPH_BYTES = (6 << 30) + _REPLICATED_BYTES * 7 // 8
# TP8 padded vocabulary shard: ceil(154880 / 8 / 64) * 64 = 19,392 rows x 6144 cols.
# nvfp4_draft_head retains the BF16 head and adds packed FP4 weights, swizzled FP8 scales (128-row aligned), and FP32 gain.
_DRAFT_HEAD_NVFP4_RANK_BYTES = 19_392 * (6144 // 2) + 19_456 * (6144 // 16) + 4
# 256 draft routed experts: 3 projections x 6144 x 2048 elements, sharded across 8 ranks.
# Converting BF16 (2 B/elem) to NVFP4 W4A16 (9/16 B/elem, uncompressed scales) replaces the BF16 storage.
_DRAFT_EXPERTS_BF16_BYTES = 256 * 3 * 6144 * 2048 * 2
_DRAFT_EXPERTS_NVFP4_BYTES = 256 * 3 * 6144 * 2048 * 9 // 16
_SUPPORTED_CAPABILITIES = ((12, 0), (12, 1))


@dataclass(frozen=True)
class Glm53FullParameters(RecipeParameters):
    """Preparation parameters for GLM 5.3 (`GlmMoeDsaForCausalLM`)."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    context_parallel: HybridContextParallelParameters = HybridContextParallelParameters(
        allow_disable=True,
        supported_sizes=(4, 8),
        hybrid_topologies=((8, 4),),
        graph_credits=(),
    )
    expert_scale_compression: ExpertScaleCompressionParameters = ExpertScaleCompressionParameters(encoding="csf")
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("nvfp4",),
        draft_experts_choices=("nvfp4",),
    )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if context.checkpoint is not None and context.checkpoint.expansion_bytes > 0:
            from ignition.preparation import csf_checkpoint

            if "lil-nvfp4-csf-checkpoint/1" not in getattr(csf_checkpoint, "FORMATS", ()):
                raise UsageError(
                    f"{context.alias} uses an NVFP4-CSF container (lil-nvfp4-csf-checkpoint/1) and requires"
                    " an ignition build with NVFP4-CSF checkpoint reader support"
                )
        if self.prefill_chunk < 128 or self.prefill_chunk % 128:
            raise UsageError(f"--prefill-chunk-size for {context.alias} must be a multiple of 128")
        if any(gpu.capability not in _SUPPORTED_CAPABILITIES for gpu in context.gpus):
            raise UsageError(
                f"{context.alias} requires SM120 or SM121 GPUs; select SM120/SM121 devices with --gpus"
            )

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        if self.speculation is not None and context.world_size:
            if self.draft_quantization.draft_head_quantization == "nvfp4":
                weights_bytes += _DRAFT_HEAD_NVFP4_RANK_BYTES
            if self.draft_quantization.draft_experts_quantization == "nvfp4":
                delta = (_DRAFT_EXPERTS_BF16_BYTES - _DRAFT_EXPERTS_NVFP4_BYTES) // context.world_size
                weights_bytes = max(1, weights_bytes - delta)
        return weights_bytes


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs=False,
    core_storage=None,
    ranks=None,
):
    """Prepare the plan's serving catalog on eight process-local GPUs of one host."""
    from ignition.preparation.rank_group import prepare_group

    from .bootstrap import PreparationConfig, prepare_rank

    if ranks is not None:
        raise ValueError("GLM 5.3 preparation requires eight GPUs on one host")
    if plan.prompt_logprobs:
        raise ValueError("GLM 5.3 preparation does not capture prompt-scoring graphs")
    config = PreparationConfig(
        **common_preparation_kwargs(
            plan,
            compile_forwards=compile_forwards,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
        devices=tuple(range(plan.world_size)),
        minimum_pages=plan.minimum_pages,
        sampling_defaults=RECIPE.sampling_defaults.as_dict(),
    )
    return prepare_group(
        snapshot,
        config,
        prepare_rank,
        progress=progress,
        core_storage=core_storage,
        checkpoint=plan.checkpoint,
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


def _manifest_csf_schema(directory: Path) -> str | None:
    import json

    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        schema = json.loads(manifest_path.read_text()).get("schema")
    except (OSError, ValueError, AttributeError):
        return None
    return schema if isinstance(schema, str) else None


def _is_csf_metadata_dir(metadata_dir: Path) -> bool:
    from ignition.preparation import csf_checkpoint

    if metadata_dir.name != "metadata":
        return False
    schema = _manifest_csf_schema(metadata_dir.parent)
    formats = getattr(csf_checkpoint, "FORMATS", ("lil-mxfp4-csf-checkpoint/1", "lil-nvfp4-csf-checkpoint/1"))
    return schema in formats


def inspect_replacement(metadata_dir: Path, replacement: Checkpoint) -> Checkpoint | None:
    """Distinguish plain NVFP4 local/Hub checkpoints from CSF-compressed containers."""
    if _is_csf_metadata_dir(metadata_dir):
        return None
    schema = _manifest_csf_schema(metadata_dir)
    if schema == "lil-nvfp4-csf-checkpoint/1":
        raise UsageError(
            f"{metadata_dir} is an NVFP4-CSF container ({schema}) and requires an ignition build"
            " with NVFP4-CSF checkpoint reader support"
        )
    plain = RECIPE.checkpoints[1]
    scale = replacement.stored_bytes / plain.stored_bytes
    return replace(
        plain,
        repository=replacement.repository,
        revision=replacement.revision,
        stored_bytes=replacement.stored_bytes,
        device_bytes=round(plain.device_bytes * scale),
        scale_compressed_device_bytes={
            encoding: round(size * scale) for encoding, size in plain.scale_compressed_device_bytes.items()
        },
    )


RECIPE = Recipe(
    name="glm53_full",
    served_model_name="GLM-5.3",
    prepare=prepare,
    usage=usage,
    inspect_replacement=inspect_replacement,
    sampling_defaults=SamplingDefaults(
        temperature=1.0,
        top_p=0.95,
        top_k=-1,
        ranges={"temperature": SamplingRange(0.95, 1.0), "top_p": SamplingRange(0.95, 1.0)},
    ),
    checkpoints=(
        Checkpoint(
            alias="glm-5.3",
            repository="local-inference-lab/GLM-5.3-NVFP4-CSF",
            revision="a4d406932f2db96db8e852867c7939f448e0cd6f",
            architecture="GlmMoeDsaForCausalLM",
            stored_bytes=442_830_659_868,
            device_bytes=442_793_998_244,
            draft_bytes=19_905_841_664,
            # Expanding compressed NVFP4-CSF block scales to native FP8 scales adds 22,001,268,828 bytes.
            expansion_bytes=22_001_268_828,
            scale_compressed_device_bytes={"csf": 442_793_998_244 - 22_001_268_828},
        ),
        Checkpoint(
            alias="glm-5.3-nvfp4",
            repository="local-inference-lab/GLM-5.3-NVFP4",
            revision="cca10d1586255195d3279785fc85577bfc1e9227",
            architecture="GlmMoeDsaForCausalLM",
            stored_bytes=464_823_066_832,
            device_bytes=464_795_267_072,
            draft_bytes=19_905_841_664,
            scale_compressed_device_bytes={"csf": 442_793_998_244},
        ),
    ),
    context=1048576,
    page_tokens=256,
    parameters=Glm53FullParameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(draft_tokens=5, max_draft_tokens=7, token_capacity=128),
    ),
    verification_rows=0,
    b12x_environment=MappingProxyType({
        "B12X_W4A16_A4_PREFILL": "1",
    }),
    ranks=MappingProxyType({
        8: RankCosts(_DRAFT_STATE_ROW_BYTES, _PAGE_BYTES + _DRAFT_PAGE_BYTES, _GRAPH_BYTES, page_tokens=256 * 8),
    }),
    plain_ranks=MappingProxyType({
        8: RankCosts(_STATE_ROW_BYTES, _PAGE_BYTES, _GRAPH_BYTES, page_tokens=256 * 8),
    }),
)
