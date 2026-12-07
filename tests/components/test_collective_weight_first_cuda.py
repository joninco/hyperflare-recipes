# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""TP8 graph replay of shard-ordered RMSNorm and its dependent router and shared projections."""

import os
from datetime import timedelta
from functools import partial
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F


def _split_k_weights(output_rows, leading):
    # Each dot product has two terms. Consecutive weight rows exercise all eight K splits.
    weight = torch.zeros((output_rows, 6144), dtype=torch.float32)
    row = torch.arange(output_rows)
    weight[row, (row % 8) * 768 + 1] = leading
    weight[row, ((row + 1) % 8) * 768 + 1] = (row % 13 + 1) / 64
    return weight


def _projection_weights(dense):
    if not dense:
        return _split_k_weights(256, 1), _split_k_weights(512, 2)
    generator = torch.Generator().manual_seed(5306)
    samples = torch.randint(-64, 64, (256 + 512, 6144), dtype=torch.int16, generator=generator)
    # Odd multiples of 1/128 give every column a nonzero, BF16-exact coefficient.
    return ((2 * samples + 1).bfloat16() / 128).split((256, 512))


def _rank(rank, world, rendezvous, dense_weights, mode):
    from b12x.comm.pcie import CollectiveConfig, _twoshot_preparation as twoshot
    from b12x.preparation import CollectiveRequirement
    from b12x.preparation.types import require_prepared
    from hyperflare_recipes.components.collectives import PreparedAllReduceRMSNorm, create_all_reduce_runtime
    from hyperflare_recipes.components.weight_first_projection import PreparedWeightFirstProjection
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.tuning import RecordedPreparationSession, declare
    from hyperflare_recipes.reference.glm_moe_dsa_bounds import projection_interval, rms_norm_interval

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world,
                            timeout=timedelta(minutes=8))
    try:
        with CoreStorage(rank=rank, world=world, device=rank) as storage:
            coordinator = CollectivePreparation(dist.group.WORLD)
            runtime = create_all_reduce_runtime(dist.group.WORLD, device, max_tokens=4096,
                                                hidden_size=6144, ipc=storage.peer_storage)
            graphs = []
            try:
                with RecordedPreparationSession(device=device, checkpoint="shard-ordered-norm",
                        workload_schema="tp8-bf16-residual", numerical_policy="round-before-scale",
                        coordinator=coordinator, compile_workers=8, autotune_effort="off") as session:
                    weight = torch.linspace(.37, 1.31, 6144, dtype=torch.bfloat16, device=device)
                    router_weight, shared_weight = _projection_weights(dense_weights)
                    router, shared = (w.to(device=device, dtype=torch.bfloat16) for w in (router_weight, shared_weight))
                    calls = []
                    transport = getattr(runtime, "_bf16_twoshot", None)
                    for rows in (1, 2, 3, 6, 8, 13, 16):
                        src = torch.zeros((rows, 6144), device=device, dtype=torch.bfloat16)
                        residual, normalized = torch.zeros_like(src), torch.zeros_like(src)
                        plain = summed = None
                        if transport is not None:
                            summed = torch.zeros_like(src)
                            query = twoshot.query_from_runtime(transport, surface="PCIeTwoShotBF16.all_reduce",
                                                               call={"inp": src, "out": summed})
                            plain = twoshot.plan(query, runtime=transport)
                            name = f"two-shot.{rows}"
                            declare(session, (plain.request(name=name, collective=CollectiveRequirement(
                                key=name, ranks=tuple(range(world))), prepare_call=lambda state, src=src, summed=summed:
                                twoshot.prepared_call(state, payload=src, out=summed)),), coordinator=coordinator)
                        override = None
                        if mode == "stage_scatter_gather_packed":
                            override = CollectiveConfig(implementation=mode, threads=768, blocks=rows)
                        with patch.object(runtime, "plan", partial(runtime.plan, override=override)):
                            fused = PreparedAllReduceRMSNorm(src, residual, weight, normalized, eps=1e-5,
                                runtime=runtime, session=session, coordinator=coordinator, name=f"fused.{rows}",
                                reduction_dtype=torch.bfloat16, round_before_weight=True,
                                reduction_order="shard_owner", trigger_dependents=True)
                        projection = PreparedWeightFirstProjection(normalized, router, shared, session=session,
                                                                   name=f"input-projections.{rows}")
                        calls.append((src, summed, residual, normalized, plain, fused, projection))
                    session.tune(show_progress=False)
                    if rank == 0:
                        print("Prepared TP8 reductions and dependent projections", flush=True)
                    stream = torch.cuda.Stream(device=device)
                    for src, summed, residual, normalized, plain, fused, projection in calls:
                        state = require_prepared(fused.plan, "comm.pcie", device)
                        assert state.query.call["trigger_dependents"] and state.query.call["mode"] == mode
                        if transport is not None:
                            transport.all_reduce(src, summed, plan=plain)
                        projection(fused(src, residual))
                        torch.cuda.synchronize()
                        graph = torch.cuda.CUDAGraph()
                        stream.wait_stream(torch.cuda.current_stream())
                        with runtime.capture(stream=stream), session.capture(), torch.cuda.graph(graph, stream=stream):
                            if transport is not None:
                                transport.all_reduce(src, summed, plan=plain)
                            router_logits, shared_gate_up = projection(fused(src, residual))
                        graphs.append((graph, router_logits, shared_gate_up))
                        if rank == 0:
                            print(f"Captured {src.shape[0]} rows", flush=True)
                    session.freeze()
                    failures = []
                    for iteration in range(3):
                        for capture, call in zip(graphs, calls, strict=True):
                            graph, router_logits, shared_gate_up = capture
                            src, summed, residual, normalized, _, _, projection = call
                            generator = torch.Generator().manual_seed(1740 + src.shape[0] + 3 * iteration)
                            inputs = torch.randn((world, *src.shape), generator=generator).bfloat16()
                            pattern = (2.**24, 1., -(2.**24), 1., 1., 1., 1., 1.)
                            for peer in range(world):
                                inputs[peer, :, ::4] = pattern[(peer + iteration) % world]
                            initial = torch.randn(src.shape, generator=generator).bfloat16()
                            src.copy_(inputs[rank])
                            residual.copy_(initial)
                            normalized.fill_(float("nan"))
                            router_logits.fill_(float("nan"))
                            shared_gate_up.fill_(float("nan"))
                            expected = torch.empty_like(initial).flatten()
                            shard_size = ((src.numel() // 8 + world - 1) // world) * 8
                            for owner in range(world):
                                start, stop = owner * shard_size, min((owner + 1) * shard_size, src.numel())
                                value = torch.zeros(stop - start, dtype=torch.float32)
                                for step in range(world):
                                    value += inputs[(owner + step) % world].flatten()[start:stop].float()
                                expected[start:stop] = value
                            expected = expected.view_as(initial)
                            graph.replay()
                            torch.cuda.synchronize()
                            try:
                                if summed is not None:
                                    torch.testing.assert_close(summed.cpu(), expected, rtol=0, atol=0)
                                expected_residual = initial + expected
                                torch.testing.assert_close(residual.cpu(), expected_residual, rtol=0, atol=0)
                                lower, upper = rms_norm_interval(expected_residual, weight.cpu(), 1e-5)
                                actual = normalized.cpu().float()
                                assert bool(((actual >= lower) & (actual <= upper)).all())
                                for result, matrix, dtype in ((router_logits, router_weight, torch.float32),
                                                              (shared_gate_up, shared_weight, torch.bfloat16)):
                                    projected = result.cpu()
                                    assert projected.dtype == dtype
                                    if dense_weights:
                                        lo, hi = projection_interval(actual, matrix, bf16_output=dtype == torch.bfloat16)
                                    else:
                                        # Nonnegative weights preserve the RMSNorm interval at both endpoints.
                                        lo = F.linear(lower.float(), matrix).to(dtype)
                                        hi = F.linear(upper.float(), matrix).to(dtype)
                                        torch.testing.assert_close(projected, F.linear(actual, matrix).to(dtype),
                                                                   rtol=0, atol=0)
                                    assert bool(((lo <= projected) & (projected <= hi)).all())
                                assert bool((router_logits != router_logits.bfloat16().float()).any())
                                assert projection.counters.count_nonzero().item() == 0
                            except AssertionError as exc:
                                failures.append(f"{src.shape[0]} rows, replay {iteration}: {exc}")
                    assert not failures, "\n".join(failures)
            finally:
                for graph, _, _ in graphs:
                    graph.reset()
                runtime.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(os.getenv("FLARE_RUN_TP_CUDA_TESTS") != "1" or torch.cuda.device_count() < 8,
                    reason="requires eight assigned PCIe GPUs")
@pytest.mark.parametrize("dense_weights, mode", [
    pytest.param(False, "stage_pull", id="two-term-split-k"),
    pytest.param(True, "stage_pull", id="signed-dense"),
    pytest.param(True, "stage_scatter_gather_packed", id="packed-scatter-gather-signed-dense"),
])
def test_shard_ordered_rmsnorm_and_dependent_projections(tmp_path, dense_weights, mode):
    import inspect
    from b12x import gemm
    from b12x.comm.pcie._oneshot_preparation import _fused_semantics

    if ("reduction_order" not in inspect.signature(_fused_semantics).parameters
            or not hasattr(gemm, "weight_first_projection")):
        pytest.skip("requires b12x shard-owner fused RMSNorm and weight-first projection")
    if mode == "stage_scatter_gather_packed":
        from b12x.comm.pcie._oneshot_cute import _FusedOneshotLaunch

        if "reg_packs" not in inspect.signature(_FusedOneshotLaunch.__init__).parameters:
            pytest.skip("requires b12x packed scatter-gather RMSNorm")
    mp.spawn(_rank, args=(8, (tmp_path / "collective").as_uri(), dense_weights, mode), nprocs=8, join=True)
