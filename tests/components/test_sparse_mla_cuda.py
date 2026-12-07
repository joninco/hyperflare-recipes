# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sparse latent attention survives arena replacement and native graph replay."""

import os

import pytest
import torch
from b12x.attention import sparse_mla
from b12x.attention._shared.mla.reference import pack_mla_kv_cache_reference, sparse_mla_reference

from hyperflare_recipes.components import sparse_mla as sparse_component
from ignition.preparation.compilation import compile_forward
from ignition.preparation.graphs import PreparedGraphBundle
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="explicit CUDA assignment required")


def _head_major_decode_records(source, query, token_ids, offset):
    # Each live row/head scores two keys at 256. Their mean is exact in BF16 and identifies the pair.
    source.zero_()
    source.scatter_(1, (token_ids + offset)[:, None], 64)
    keys, rotary = source, None
    if query.shape[-1] == 576:
        # Put all nonzero GLM_NSA query elements in the 64 BF16 rotary lanes.
        rotary = source[:, offset:offset + 64]
        keys = torch.cat((torch.zeros_like(source), rotary), dim=1)
    query.copy_((keys + keys.roll(-1, 0)).view_as(query))
    return pack_mla_kv_cache_reference(source, rotary).squeeze(1)


@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize("mode,rows,heads,head_major,model_type", [
    ("decode", 2, 32, False, sparse_mla.ModelType.GLM_NEXT),
    ("decode", 4, 8, True, sparse_mla.ModelType.GLM_NEXT),
    pytest.param("decode", 4, 8, True, sparse_mla.ModelType.GLM_NSA, id="glm-nsa-head-major-decode"),
    ("extend", 4096, 16, False, sparse_mla.ModelType.GLM_NEXT),
])
@torch.no_grad()
def test_native_sparse_attention_rebinds_selected_arena(mode, rows, heads, head_major, model_type, functional):
    device = torch.device("cuda:0")
    tokens = rows * heads if head_major else rows
    records = ((tokens + 192 + 63) // 64) * 64
    has_rotary = model_type == sparse_mla.ModelType.GLM_NSA
    caps = sparse_mla.Caps(device=device, num_q_heads=heads, max_q_rows=rows, max_width=2048 if has_rotary else 2051,
        softmax_scale=256**-.5, max_batch=rows, max_kv_rows=records, kv_dtype=torch.uint8,
        head_dim=576 if has_rotary else 512, v_head_dim=512, page_size=64, model_type=model_type,
        cache_record_bytes=656 if has_rotary else 528, head_major_output=head_major, mode=mode)
    source = torch.zeros((tokens, 512), dtype=torch.bfloat16, device=device)
    query = torch.zeros((rows, heads, caps.head_dim), dtype=torch.bfloat16, device=device)
    cache = torch.zeros((records // 64, 64, caps.cache_record_bytes), dtype=torch.uint8, device=device)
    token_ids = torch.arange(tokens, dtype=torch.int64, device=device)
    slots = token_ids.clone()
    selected = torch.full((rows, caps.max_width), -1, dtype=torch.int32, device=device)
    visible = min(tokens, caps.max_width)
    selected[:, :visible] = slots[:visible].to(torch.int32)
    lengths = torch.arange(1, rows + 1, dtype=torch.int32, device=device).clamp_max(caps.max_width)
    observed = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device=device)
    output = (torch.empty((heads, rows, 512), dtype=torch.bfloat16, device=device).transpose(0, 1)
              if head_major else torch.empty_like(observed))
    arena = ScratchArena(device)
    worker = None
    graph = torch.cuda.CUDAGraph()
    with RecordedPreparationSession(device=device, checkpoint="sparse-mla-component",
            workload_schema="glm-latent-v1", numerical_policy="default") as session:
        try:
            session.register_scratch(arena)
            writer = None if has_rotary else sparse_component.PreparedLatentCacheWriter(
                source, cache, slots, session=session, name="cache-write")
            attention = sparse_component.PreparedSparseMLA(query, cache, selected, lengths, lengths, output,
                caps=caps, session=session, name="attention", workspace=arena)
            previous = arena.tensor
            arena.reserve(arena.nbytes + 1024)
            if functional:
                if writer is not None:
                    writer.functional(session=session)
                attention.functional(session=session)
            session.tune()
            assert attention.direct_output is (sparse_component._SUPPORTS_BOUND_OUT and mode == "decode")
            if functional:
                assert attention.binding is attention.output is None
            else:
                assert attention.binding.runtime.scratch.shared_scratch.data_ptr() == arena.tensor.data_ptr()
            assert arena.tensor.data_ptr() != previous.data_ptr()
            del previous
            if functional:
                arena.release_preparation()

            writer_args = (source, slots) if functional else ()

            def forward():
                if writer is not None:
                    writer(*writer_args)
                result = attention(query, selected, lengths, lengths) if functional else attention()
                arena.tensor.fill_(255)
                observed.copy_(result)

            compiled = compile_forward(forward)
            compiled()
            torch.cuda.synchronize(device)
            with session.capture(), torch.cuda.graph(graph):
                compiled()
            session.freeze()
            bundle = PreparedGraphBundle(device=0, graphs={mode: graph},
                buffers={"source": source, "query": query, "cache": cache, "output": observed},
                resources=(writer, attention, compiled, arena, session))
            worker = bundle.start_worker()
            for offset in (0, 64, 192):
                if head_major:
                    source_records = _head_major_decode_records(source, query, token_ids, offset)
                    lengths.fill_(visible - 1)
                else:
                    source.normal_(std=.1)
                    query.normal_(std=.1)
                slots.copy_(token_ids + offset)
                if mode == "decode":
                    slots[-1] = -1
                    lengths[-1] = 0
                selected[:, :visible] = slots[:visible].to(torch.int32)
                if head_major:
                    expected_cache = torch.zeros_like(cache)
                    packed = expected_cache.view(-1, caps.cache_record_bytes)
                    packed[slots[:-1]] = source_records[:-1]
                    expected_output = sparse_mla_reference(q_all=query, kv_cache=packed,
                        page_table_1=selected[:, :visible], active_token_counts=lengths,
                        sm_scale=caps.softmax_scale, v_head_dim=caps.v_head_dim)
                else:
                    cache.zero_()
                    forward()
                    expected_output, expected_cache = observed.clone(), cache.clone()
                observed.fill_(42)
                if writer is None:
                    cache.copy_(expected_cache)
                else:
                    cache.zero_()
                torch.cuda.synchronize(device)
                before = torch.cuda.memory_stats(device)
                ticket = worker.submit(0, repetitions=3)
                completion = worker.poll(timeout_ms=120000)
                assert completion is not None and completion.ticket == ticket and completion.error is None
                after = torch.cuda.memory_stats(device)
                for key in ("allocation.all.allocated", "allocation.all.freed",
                            "segment.all.allocated", "segment.all.freed"):
                    assert before[key] == after[key]
                torch.testing.assert_close(observed, expected_output, rtol=0, atol=0)
                torch.testing.assert_close(cache, expected_cache, rtol=0, atol=0)
                if mode == "decode":
                    assert not observed[-1].count_nonzero()
        finally:
            if worker is not None:
                worker.close()
            graph.reset()
