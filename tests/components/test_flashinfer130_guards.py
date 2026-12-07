# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Check optional decode operators, sparse MLA bindings, and GLM 5.3 compiled forwards."""

from __future__ import annotations

import gc
import inspect
import os
import subprocess
import sys
import tracemalloc
import weakref
from functools import partial
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from b12x import gemm
from b12x.attention import sparse_mla
from b12x.attention.sparse_mla import _preparation as sparse_preparation, api as sparse_api
from b12x.attention.sparse_mla._scratch import plan_sparse_mla_scratch
from b12x.comm import pcie
from b12x.comm.pcie import _oneshot_preparation
from b12x.preparation import Plan
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from hyperflare_recipes.components import sparse_mla as sparse_component
from hyperflare_recipes.components import weight_first_projection
from hyperflare_recipes.components.collectives import (
    PreparedAllReduceAdd, PreparedAllReduceRMSNorm, WeightedGroupSource, validate_fused_all_reduce,
)
from hyperflare_recipes.components.weight_first_projection import PreparedWeightFirstProjection
from hyperflare_recipes.components.weights import MLPWeights
from hyperflare_recipes.recipes.glm53_full import attention as glm_attention, decoder
from ignition.preparation.tuning import RecordedPreparationSession


class _FakeOneshotRuntime(pcie.AllReduce):
    def __init__(self, max_size: int = 1 << 20):
        self.algorithm = "oneshot"
        self.single_channel = True
        self.max_size = max_size
        self.device = torch.device("cpu")
        self.eager_tables = True

    def prepared_channel_for_stream(self, stream, channel_id):
        return SimpleNamespace(_ext=SimpleNamespace(_state=lambda ptr: self), _ptr=0)


def _cpu_collective_runtime(monkeypatch):
    runtime = _FakeOneshotRuntime()
    runtime.world_size, runtime.exchange_group = 2, object()
    runtime.for_stream = Mock()
    runtime.plan = Mock()
    runtime.plan.return_value.request.side_effect = lambda **fields: SimpleNamespace(**fields)

    def write_residual(source, residual, *, input_addend=None, **kwargs):
        residual.add_(source)
        if input_addend is not None:
            residual.add_(input_addend)

    def write_both_results(source, residual, weight, eps, *, out, **kwargs):
        write_residual(source, residual, **kwargs)
        out.fill_(7)

    runtime.all_reduce_fused_add_rms_norm = Mock(side_effect=write_both_results)
    runtime.all_reduce_fused_add = Mock(side_effect=write_residual)
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda group: [0, 1])
    return runtime


def test_sparse_mla_bound_out_flag_matches_installed_b12x():
    expected = "out" in inspect.signature(sparse_mla.run).parameters
    assert sparse_component._SUPPORTS_BOUND_OUT is expected


@pytest.mark.parametrize("supports_out, case", [
    (False, "disjoint"), (True, "disjoint"), (False, "head_major"), (True, "head_major"),
    (True, "workspace"), (True, "planned_scratch"), (True, "query"), (True, "strided_output"),
    (True, "disjoint_strided_output"), (True, "selected"), (True, "cache_lengths"), (True, "selected_lengths"),
])
def test_sparse_mla_bound_output_dispatch(monkeypatch, supports_out, case):
    rows, heads, width = 4, 8, 512
    slab = torch.empty((2 * rows + 1, heads, width), dtype=torch.bfloat16)
    query = slab[:rows]
    output = slab[1:rows + 1] if case == "query" else slab[rows:2 * rows]
    max_rows = rows
    if case in ("strided_output", "disjoint_strided_output"):
        max_rows = rows + rows * heads
        backing = torch.empty((heads, max_rows, width), dtype=query.dtype)
        output = backing[:, :rows].transpose(0, 1)
        # The packed query occupies the gap between output heads or overlaps head 0 by 16 bytes.
        start = rows * width - (8 if case == "strided_output" else 0)
        query = backing[0].flatten().narrow(0, start, query.numel()).view_as(query)
    query.copy_(torch.arange(1, rows * heads + 1).view(rows, heads, 1))
    expected = -query
    inputs = dict(cache=torch.empty((1, 64, 528), dtype=torch.uint8),
                  selected=torch.empty((rows, 64), dtype=torch.int32),
                  cache_lengths=torch.empty(rows, dtype=torch.int32),
                  selected_lengths=torch.empty(rows, dtype=torch.int32),
                  attention_sink=torch.empty(heads, dtype=torch.float32))
    if case in inputs:
        tensor = inputs[case]
        inputs[case] = slab[rows:].view(tensor.dtype).flatten()[:tensor.numel()].view_as(tensor)

    # The merge reads partials and writes the result into a separate region of the same workspace.
    workspace = torch.empty(2 * query.nbytes, dtype=torch.uint8)
    result_scratch, partials = workspace.view(query.dtype).view(2, rows, heads, width)
    if case == "head_major":
        output = torch.empty((heads, rows, width), dtype=torch.bfloat16).transpose(0, 1)
        assert not output.is_contiguous()
    elif case in ("workspace", "planned_scratch"):
        output = partials
    backend = Mock()
    plan = backend.plan.return_value
    plan.scratch_specs.return_value = (workspace,)
    bound_scratch = workspace
    if case == "planned_scratch":
        workspace = None
        bound_scratch = {"result": result_scratch, "partials": [(partials,)]}
        monkeypatch.setattr(sparse_component, "planned_scratch", lambda specs, workspace: bound_scratch)

    def bind(plan, *, scratch, q, **kwargs):
        assert scratch is bound_scratch
        return SimpleNamespace(runtime=SimpleNamespace(q=q, scratch=SimpleNamespace(output_buffer=result_scratch)))

    def run(binding, *, out=None):
        return torch.neg(binding.runtime.q, out=binding.runtime.scratch.output_buffer if out is None else out)

    backend.bind.side_effect = bind
    backend.run.side_effect = run
    monkeypatch.setattr(sparse_component, "sparse_mla", backend)
    monkeypatch.setattr(sparse_component, "_SUPPORTS_BOUND_OUT", supports_out)
    caps = SimpleNamespace(v_head_dim=width, max_q_rows=max_rows, head_major_output=True, mode="decode", return_lse=False,
                           page_size=64, cache_record_bytes=528, kv_dtype=torch.uint8, device=query.device)
    session = Mock(spec=RecordedPreparationSession)
    attention = sparse_component.PreparedSparseMLA(query, output=output, **inputs, caps=caps,
                                                   session=session, name="decode", workspace=workspace)
    direct = supports_out and case in ("disjoint", "head_major", "disjoint_strided_output")
    assert attention.direct_output is (supports_out if case == "planned_scratch" else direct)

    state = Mock(scratch_specs=plan.scratch_specs)
    prepare = plan.request.call_args.kwargs["prepare_call"]
    prepare(state).run()
    assert state.bind.call_args.kwargs["scratch"] is bound_scratch
    out = {"out": output} if direct else {}
    state.run.assert_called_once_with(state.bind.return_value, kv_cache=inputs["cache"],
                                      attention_sink=inputs["attention_sink"], **out)

    session.register_finalizer.call_args.args[0]()
    assert attention.direct_output is direct
    assert attention() is output
    if direct:
        backend.run.assert_called_once_with(attention.binding, out=output)
    else:
        backend.run.assert_called_once_with(attention.binding)
    result_scratch.fill_(float("nan"))
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    if case in ("workspace", "planned_scratch"):
        attention.rebind_cache(torch.empty_like(inputs["cache"]))
        assert not attention.direct_output


def _cpu_sparse_decode(monkeypatch, *, head_major=False, return_lse=False, has_attention_sink=False, glm_nsa=False):
    head_dim = 576 if glm_nsa else 512
    caps = sparse_mla.Caps(device="cpu", num_q_heads=8, max_q_rows=8 if head_major else 4, max_width=64,
        softmax_scale=1/16, kv_dtype=torch.uint8, head_dim=head_dim,
        model_type=sparse_mla.ModelType.GLM_NSA if glm_nsa else sparse_mla.ModelType.GLM_NEXT,
        max_chunks_per_row=1, head_major_output=head_major, return_lse=return_lse, has_attention_sink=has_attention_sink)
    layout = plan_sparse_mla_scratch(caps)
    spec, = layout.scratch_specs()
    query = (torch.arange(4 * 8 * head_dim) % 127).view(4, 8, head_dim).bfloat16()
    workspace = torch.empty(spec.nbytes + (query.nbytes if return_lse else 0), dtype=spec.dtype)
    cache = torch.zeros((1, caps.page_size, caps.cache_record_bytes), dtype=torch.uint8)
    selected = torch.zeros((4, 64), dtype=torch.int32)
    lengths = torch.ones(4, dtype=torch.int32)
    session = Mock(spec=RecordedPreparationSession)
    # CPU binding uses the b12x scratch layout. Only device preparation and the launch are stubbed.
    monkeypatch.setattr(Plan, "scratch_specs", lambda plan: layout.scratch_specs())
    monkeypatch.setattr(sparse_api, "_state", lambda plan, device: layout)

    def run(binding, *, out=None):
        rows, heads, _ = binding.runtime.q.shape
        destination = binding.runtime.scratch.output_buffer[:rows, :heads] if out is None else out
        if has_attention_sink:
            # A unit-valued key with logit zero competes with the sink for each head.
            sink = binding.attention_sink
            values = destination.copy_((-sink).sigmoid().view(1, heads, 1))
            logsumexp = torch.log2(1 + sink.exp())
        else:
            values = torch.neg(binding.runtime.q[..., :caps.v_head_dim], out=destination)
            logsumexp = binding.runtime.q[..., 0]
        if return_lse:
            lse = binding.runtime.scratch.final_lse[:rows, :heads]
            return values, lse.copy_(logsumexp)
        return values

    launch = Mock(side_effect=run)
    monkeypatch.setattr(sparse_mla, "run", launch)
    inputs = dict(query=query, cache=cache, selected=selected, cache_lengths=lengths, selected_lengths=lengths,
                  workspace=workspace)

    def declare(output, **overrides):
        return sparse_component.PreparedSparseMLA(output=output, caps=caps, session=session, name="decode",
                                                  **(inputs | overrides))

    return SimpleNamespace(declare=declare, session=session, query=query, workspace=workspace, cache=cache, layout=layout,
                           selected=selected, lengths=lengths, launch=launch)


def _view_at_byte(storage, offset, like):
    return storage.flatten().narrow(0, offset, like.nbytes).view(like.dtype).view_as(like)


def _misaligned_like(tensor, offset):
    # A buffer starting inside the allocation preserves storage_offset=0 across compiled calls.
    view = torch.frombuffer(bytearray(tensor.nbytes + offset), dtype=tensor.dtype, offset=offset).view_as(tensor)
    assert view.data_ptr() % 16 == offset
    return view


def _misaligned_glm_caches():
    shape = (2, 64, 656)
    storage = torch.empty(2 * 64 * 656 + 1, dtype=torch.uint8)
    return storage[1:].view(shape), storage.as_strided(shape, (41985, 656, 1))


def _prepare_sparse_decode(case):
    def prime(runtime, *, kv_cache, attention_sink, **kwargs):
        assert runtime.kv_cache is kv_cache is case.cache
        return case.launch(SimpleNamespace(runtime=runtime, attention_sink=attention_sink), **kwargs)

    request, = case.session.declare.call_args.args[0]
    return request.prepare_call(Mock(wraps=case.layout, run=prime))


def _install_sparse_cpu_launch(monkeypatch, case, attention):
    # Keep b12x's public run and bound custom operator in the compiled forward.
    def launch(runtime, *, kv_cache, attention_sink, **kwargs):
        return case.launch(SimpleNamespace(runtime=runtime, attention_sink=attention_sink), **kwargs)

    state = SimpleNamespace(layout=case.layout, caps=attention.caps, bind=case.layout.bind, run=launch)
    monkeypatch.setattr(sparse_api, "_state", lambda plan, device: state)
    monkeypatch.setattr(sparse_preparation, "state", lambda plan, device: state)
    monkeypatch.setattr(sparse_mla, "run", sparse_api.run)


def test_sparse_mla_preparation_uses_declared_cache_after_rebind(monkeypatch):
    case = _cpu_sparse_decode(monkeypatch, glm_nsa=True)
    original = case.cache.clone()
    expected = -case.query[..., :512]
    output = _view_at_byte(case.cache, 0, expected)
    attention = case.declare(output)
    layer_attention = decoder.PreparedAttention.__new__(decoder.PreparedAttention)
    layer_attention.device = case.query.device
    layer_attention.cache, layer_attention.attention = case.cache, attention
    replacement = torch.full_like(case.cache, 73)
    layer_attention.rebind_pages(replacement)

    _prepare_sparse_decode(case).run()
    assert case.launch.call_args.args[0].attention_sink is None
    assert "out" not in case.launch.call_args.kwargs
    case.session.register_finalizer.call_args.args[0]()
    assert layer_attention.cache is attention.binding.kv_cache is replacement
    assert attention.direct_output is sparse_component._SUPPORTS_BOUND_OUT
    assert torch.equal(case.cache, original)
    with pytest.raises(ValueError, match="KV cache"):
        layer_attention.rebind_pages(case.cache)
    assert layer_attention.cache is attention.inputs["kv_cache"] is attention.binding.kv_cache is replacement
    for _ in range(2):
        assert attention() is output
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        assert (replacement == 73).all()


@pytest.mark.parametrize("mode", ["fixed", "functional", "cache_only"])
def test_glm_attention_validates_latent_cache_before_binding(monkeypatch, mode):
    heads = 8
    source = torch.empty((1, decoder.HIDDEN), dtype=torch.bfloat16)
    shapes = dict(input_proj=(glm_attention.INPUT_WIDTH, decoder.HIDDEN),
                  q_b_proj=(heads * (glm_attention.NOPE + glm_attention.ROTARY), glm_attention.QUERY_RANK),
                  key=(heads, glm_attention.NOPE, glm_attention.LATENT),
                  value=(heads, glm_attention.LATENT, glm_attention.VALUE),
                  o_proj=(decoder.HIDDEN, heads * glm_attention.VALUE))
    weights = {name: torch.empty(shape, device="meta") for name, shape in shapes.items()}
    monkeypatch.setattr(glm_attention, "prepare_projection", Mock())
    monkeypatch.setattr(glm_attention, "BatchedUnquantizedProjection", Mock())
    session = Mock(spec=RecordedPreparationSession)
    prepare = partial(glm_attention.PreparedAttention, weights, source, None, angles=None, heads=heads, selects=False,
                      eps=1e-6, softmax_scale=1/16, mode="decode", session=session, name="attention",
                      workspace=None, cache_only=mode == "cache_only")
    cache = torch.empty((2, 64, 656), dtype=torch.uint8)
    attention = prepare(cache)
    reader = attention.attention
    if mode == "cache_only":
        assert reader is None
    else:
        layout = plan_sparse_mla_scratch(reader.caps)
        monkeypatch.setattr(Plan, "scratch_specs", lambda plan: layout.scratch_specs())
        monkeypatch.setattr(sparse_api, "_state", lambda plan, device: layout)
        if mode == "functional":
            attention.functional(session=session)
        for call in session.register_finalizer.call_args_list:
            call.args[0]()
    replacement = torch.empty_strided(cache.shape, (64 * 656 + 32, 656, 1), dtype=cache.dtype)
    attention.rebind_pages(replacement)
    if reader is not None:
        assert reader.inputs["kv_cache"] is replacement
        binding = reader.binding
        if mode == "fixed":
            assert binding.kv_cache is replacement
        else:
            assert binding is None
    for invalid in (*_misaligned_glm_caches(), None, cache[0], cache[:1, :1], cache.float(), cache.to("meta"),
                    torch._neg_view(cache),
                    torch.empty((1, 656, 64), dtype=cache.dtype).transpose(1, 2),
                    torch.empty_strided(cache.shape, (64 * 672, 672, 1), dtype=cache.dtype),
                    cache.as_strided(cache.shape, (63 * 656, 656, 1))):
        with pytest.raises(ValueError, match="GLM 5.3 latent cache"):
            prepare(invalid)
        with pytest.raises(ValueError, match="GLM 5.3 latent cache"):
            attention.rebind_pages(invalid)
        assert attention.cache is replacement and attention.attention is reader
        if reader is not None:
            assert reader.inputs["kv_cache"] is replacement and reader.binding is binding

    writer = Mock()
    monkeypatch.setattr(glm_attention, "store_glm_latent", writer)
    attention.projections["input_proj"] = lambda source: source[:, :glm_attention.INPUT_WIDTH]
    replacement.set_(replacement.as_strided(replacement.shape, (0, 656, 1)))
    write = attention.store if mode == "cache_only" else attention.project
    with pytest.raises(ValueError, match="non-overlapping"):
        write(source, SimpleNamespace(token_slots=torch.zeros(1, dtype=torch.int64)), None)
    writer.assert_not_called()


@pytest.mark.parametrize("backend", ["eager", "inductor"])
def test_compiled_glm_latent_store_checks_live_cache(monkeypatch, backend):
    cache = torch.zeros((2, 64, 656), dtype=torch.uint8)
    attention = glm_attention.PreparedAttention.__new__(glm_attention.PreparedAttention)
    attention.cache, attention.device, attention.eps = cache, cache.device, 1e-6
    attention.weights = {"kv_a_layernorm.weight": torch.ones(512)}
    metadata = SimpleNamespace(token_slots=torch.zeros(1, dtype=torch.int64))
    projected = torch.zeros((1, glm_attention.INPUT_WIDTH), dtype=torch.bfloat16)

    def write(projected, q_gain, kv_gain, angles, slots, cache, eps, *, query):
        cache[0, 0, 0].fill_(73)

    monkeypatch.setattr(glm_attention, "store_glm_latent", write)
    store = torch.compile(attention._store, backend=backend, fullgraph=True)
    store(projected, metadata, None)
    assert cache[0, 0, 0] == 73
    # The byte-offset buffer has the same shape, strides and storage_offset as the aligned warmup.
    misaligned = torch.frombuffer(bytearray(cache.nbytes + 1), dtype=cache.dtype, offset=1).view_as(cache)
    cache.set_(misaligned)
    with torch.compiler.set_stance("fail_on_recompile"), pytest.raises(ValueError, match="16-byte-aligned"):
        store(projected, metadata, None)
    packed = torch.zeros_like(cache)
    cache.set_(packed.as_strided(cache.shape, (0, 656, 1)))
    with pytest.raises(ValueError, match="non-overlapping"):
        store(projected, metadata, None)
    assert not misaligned.any() and not packed.any()
    cache.set_(packed)
    with pytest.raises(ValueError, match="reference tensor's device"):
        store(projected.to("meta"), metadata, None)
    assert not packed.any()


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "fullgraph"])
def test_glm_latent_cache_device_contract(compiled):
    op = torch.ops.flare.validate_glm_latent_cache.default
    assert [(arg.name, str(arg.type)) for arg in op._schema.arguments] == [
        ("cache", "Tensor"), ("reference", "Optional[Tensor]")]
    cache = torch.zeros((2, 64, 656), dtype=torch.uint8)
    reference = torch.ones(1)

    def validate(cache, reference, device):
        glm_attention._validate_latent_cache(cache, device=device, reference=reference)
        return reference

    run = torch.compile(validate, backend="eager", fullgraph=True) if compiled else validate
    assert run(cache, reference, cache.device) is reference
    with pytest.raises(ValueError, match="must be on meta"):
        run(cache, reference, torch.device("meta"))
    with pytest.raises(ValueError, match="reference tensor's device"):
        run(cache, reference.to("meta"), cache.device)


def test_traced_glm_cache_validation_uses_the_invocation_device():
    def forward(cache, x):
        glm_attention._validate_latent_cache(cache, device=x.device, reference=x)
        return x

    with FakeTensorMode():
        cache = torch.empty((2, 64, 656), dtype=torch.uint8, device="cuda:0")
        x = torch.empty(1, device=cache.device)
        graph = make_fx(forward)(cache, x)
        peer_cache, peer_x = torch.empty_like(cache, device="cuda:1"), torch.empty_like(x, device="cuda:1")
        assert graph(peer_cache, peer_x) is peer_x
        with pytest.raises(ValueError, match="reference tensor's device"):
            graph(cache, peer_x)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="CUDA ordinal relocation requires two devices")
def test_glm_latent_cache_relocates_with_compiled_forward():
    from ignition.preparation.aot import BindingMismatch, StorageBackend
    from ignition.preparation.device_binding import bind_device

    def forward(cache, x):
        glm_attention._validate_latent_cache(cache, device=x.device, reference=x)
        return (x,)

    with torch.cuda.device(0):
        cache = torch.zeros((2, 64, 656), dtype=torch.uint8, device="cuda:0")
        reference = torch.ones(1, device=cache.device)
        backend = StorageBackend(forward, (cache, reference), options={"compile_threads": 1})
        torch.testing.assert_close(backend(cache, reference)[0], reference)
        payload = StorageBackend.serialize_compile_artifacts(backend)
    with torch.cuda.device(1), bind_device("cuda:1"):
        restored = StorageBackend.deserialize_compile_artifacts(payload)
        cache1, reference1 = cache.to("cuda:1"), reference.to("cuda:1")
        torch.testing.assert_close(restored(cache1, reference1)[0], reference1)
        with pytest.raises(BindingMismatch):
            restored(cache, reference1)
        # Exercise the loaded operator's device check independently of the backend's input signature.
        with pytest.raises(ValueError, match="reference tensor's device"):
            restored.artifact(*(item.bind((cache, reference1)) for item in restored.inputs))


@pytest.mark.parametrize("rebind_after_prepare", [False, True], ids=["before-prepare", "before-launch"])
def test_functional_sparse_mla_priming_preserves_rebound_cache(monkeypatch, rebind_after_prepare):
    case = _cpu_sparse_decode(monkeypatch)
    replacement = torch.full_like(case.cache, 73)
    original = replacement.clone()
    output = _view_at_byte(replacement, 0, case.query)
    attention = case.declare(output).functional(session=case.session)
    prime = _prepare_sparse_decode(case) if rebind_after_prepare else None
    attention.rebind_cache(replacement)
    if prime is None:
        prime = _prepare_sparse_decode(case)
    torch.testing.assert_close(prime.run(), -case.query, rtol=0, atol=0)
    case.launch.assert_called_once()
    assert "out" not in case.launch.call_args.kwargs
    assert torch.equal(replacement, original)


def test_sparse_mla_priming_preserves_cache_on_retained_scratch(monkeypatch):
    case = _cpu_sparse_decode(monkeypatch, return_lse=True)
    case.declare(torch.empty_like(case.query), lse=torch.empty(case.query.shape[:2]))

    def launch(runtime, **kwargs):
        return case.launch(SimpleNamespace(runtime=runtime))

    state = Mock(wraps=case.layout, run=Mock(side_effect=launch))
    request, = case.session.declare.call_args.args[0]
    prime = request.prepare_call(state)
    former_workspace = case.workspace.detach().fill_(73)
    case.workspace.set_(torch.empty_like(case.workspace))
    case.cache.set_(_view_at_byte(former_workspace, 0, case.cache))
    original = case.cache.clone()
    with pytest.raises(ValueError, match="scratch must be disjoint"):
        prime.run()
    state.run.assert_not_called()
    assert torch.equal(case.cache, original)


@pytest.mark.parametrize("declared,bound", [
    ("query", "q"), ("selected", "selected_indices"), ("cache_lengths", "cache_seqlens_int32"),
    ("selected_lengths", "nsa_cache_seqlens_int32"), ("cache", "kv_cache"),
])
def test_sparse_mla_priming_protects_retained_inputs(monkeypatch, declared, bound):
    case = _cpu_sparse_decode(monkeypatch)
    backing = torch.full_like(case.workspace, 73)
    template = {"query": case.query, "selected": case.selected, "cache": case.cache}.get(declared, case.lengths)
    view = _view_at_byte(backing, 0, template)
    case.declare(torch.empty_like(case.query), **{declared: view})

    def bind(**kwargs):
        runtime = SimpleNamespace(**vars(case.layout.bind(**kwargs)))
        setattr(runtime, bound, view.detach())
        runtime.scratch.owner = runtime
        return runtime

    state = Mock(wraps=case.layout, bind=bind, run=Mock())
    request, = case.session.declare.call_args.args[0]
    prime = request.prepare_call(state)
    view.set_(view.clone())
    case.workspace.set_(backing)
    with pytest.raises(ValueError, match="scratch must be disjoint"):
        prime.run()
    state.run.assert_not_called()
    assert (backing == 73).all()


@pytest.mark.parametrize("retained", ["query", "scratch"])
def test_sparse_mla_priming_avoids_output_over_retained_views(monkeypatch, retained):
    case = _cpu_sparse_decode(monkeypatch)
    monkeypatch.setattr(sparse_component, "_SUPPORTS_BOUND_OUT", True)
    output = case.query.detach() if retained == "query" else _view_at_byte(case.workspace, 16, case.query)
    case.declare(output)
    prime = _prepare_sparse_decode(case)
    moved = case.query if retained == "query" else case.workspace
    moved.set_(moved.clone())
    torch.testing.assert_close(prime.run(), -case.query)
    assert "out" not in case.launch.call_args.kwargs


@pytest.mark.parametrize("operand,offset", [("query", 2), ("workspace", 4)])
@pytest.mark.parametrize("stage", ["declare", "bind", "prime", "finalize", "refresh"])
def test_sparse_mla_rechecks_aligned_storage(monkeypatch, operand, offset, stage):
    case = _cpu_sparse_decode(monkeypatch)
    declare = partial(case.declare, torch.empty_like(case.query))
    action = declare
    if stage != "declare":
        attention = declare()
        if stage == "bind":
            action = partial(_prepare_sparse_decode, case)
        elif stage == "prime":
            action = _prepare_sparse_decode(case).run
        else:
            action = case.session.register_finalizer.call_args.args[0]
            if stage == "refresh":
                action()
                action = attention
    tensor = getattr(case, operand)
    tensor.set_(_misaligned_like(tensor, offset))
    with pytest.raises(ValueError, match="(query|scratch).*16-byte-aligned"):
        action()
    case.launch.assert_not_called()


@pytest.mark.parametrize("operand", ["q", "output_buffer", "sm_scale_tensor"])
def test_sparse_mla_priming_validates_retained_addresses(monkeypatch, operand):
    case = _cpu_sparse_decode(monkeypatch)
    case.declare(torch.empty_like(case.query))
    prime = _prepare_sparse_decode(case)
    runtime = prime.owners[-1]
    runtime.scratch.owner = runtime
    if operand == "sm_scale_tensor":
        # The kernel loads each split or scale control as a single 32-bit value.
        runtime.scratch.sm_scale_tensor = _misaligned_like(runtime.scratch.sm_scale_tensor, 4)
        torch.testing.assert_close(prime.run(), -case.query)
        case.launch.reset_mock()
    tensor = runtime.q if operand == "q" else getattr(runtime.scratch, operand)
    tensor.set_(_misaligned_like(tensor, 1 if operand == "sm_scale_tensor" else 2))
    with pytest.raises(ValueError, match="(query|scratch).*byte-aligned"):
        prime.run()
    case.launch.assert_not_called()


@pytest.mark.parametrize("functional", [False, True], ids=["fixed", "functional"])
def test_sparse_mla_finalization_validates_materialized_scratch(monkeypatch, functional):
    case = _cpu_sparse_decode(monkeypatch)
    attention = case.declare(torch.empty_like(case.query))
    if functional:
        attention.functional(session=case.session)
    bind = sparse_mla.bind

    def bind_misaligned(*args, **kwargs):
        binding = bind(*args, **kwargs)
        views = binding.runtime.scratch
        views.output_buffer = _misaligned_like(views.output_buffer, 2)
        return binding

    monkeypatch.setattr(sparse_mla, "bind", bind_misaligned)
    with pytest.raises(ValueError, match="scratch.*16-byte-aligned"):
        case.session.register_finalizer.call_args_list[0].args[0]()
    case.launch.assert_not_called()


def test_sparse_mla_requires_packed_queries_and_clear_view_bits(monkeypatch):
    case = _cpu_sparse_decode(monkeypatch)
    output = torch.empty_like(case.query)
    for invalid in (case.query[0], case.query.transpose(0, 1), torch._neg_view(case.query),
                    case.query.to(torch.complex64).conj(),
                    case.query[:1].as_strided((1, 8, 512), (1, 512, 1)),
                    case.query[:, :1].as_strided((4, 1, 512), (512, 1, 1))):
        with pytest.raises(ValueError, match="sparse MLA .*query"):
            case.declare(output, query=invalid)
    with pytest.raises(ValueError, match="scratch.*view bits"):
        case.declare(output, workspace=torch._neg_view(case.workspace))
    case.session.declare.assert_not_called()


@pytest.mark.parametrize("expand", [False, True], ids=["attend", "attend-and-expand"])
def test_functional_sparse_mla_rejects_misaligned_storage(monkeypatch, expand):
    case = _cpu_sparse_decode(monkeypatch)
    attention = case.declare(torch.empty_like(case.query)).functional(session=case.session)
    for call in case.session.register_finalizer.call_args_list:
        call.args[0]()
    args = (case.selected, case.lengths, case.lengths)
    run = attention
    if expand:
        run = attention.attend_and_expand
        args += (torch.ones((8, 512, 1), dtype=case.query.dtype),)
    for query in (_misaligned_like(case.query, 2), torch._neg_view(case.query)):
        with pytest.raises(ValueError, match="query"):
            run(query, *args)
    allocate = torch.empty
    scratch = _misaligned_like(case.workspace, 4)

    def allocate_scratch(shape, *, dtype, device):
        if dtype == scratch.dtype and shape == scratch.shape:
            return scratch
        return allocate(shape, dtype=dtype, device=device)

    monkeypatch.setattr(torch, "empty", allocate_scratch)
    with pytest.raises(ValueError, match="scratch.*16-byte-aligned"):
        run(case.query, *args)
    case.launch.assert_not_called()


@pytest.mark.parametrize("expand", [False, True], ids=["attend", "attend-and-expand"])
@pytest.mark.parametrize("backend", ["eager", "inductor"])
def test_compiled_sparse_mla_operators_check_live_alignment(monkeypatch, expand, backend):
    torch.compiler.reset()
    case = _cpu_sparse_decode(monkeypatch)
    output = torch.empty_like(case.query)
    attention = case.declare(output)
    weight = torch.ones((8, 512, 1), dtype=case.query.dtype)
    expanded = torch.empty((4, 8, 1), dtype=case.query.dtype)

    def forward(q, scratch):
        args = (q, case.cache, case.selected, case.lengths, case.lengths, None)
        if expand:
            sparse_component._attend_and_expand(*args, weight, expanded, scratch, attention.plan.handle)
            return expanded
        sparse_component._attend(*args, output, None, scratch, attention.plan.handle)
        return output

    run = torch.compile(forward, backend=backend, fullgraph=True)
    run(case.query, case.workspace)
    case.launch.assert_called_once()
    with torch.compiler.set_stance("fail_on_recompile"):
        with pytest.raises(ValueError, match="query.*16-byte-aligned"):
            run(_misaligned_like(case.query, 2), case.workspace)
        with pytest.raises(ValueError, match="scratch.*16-byte-aligned"):
            run(case.query, _misaligned_like(case.workspace, 4))
    for q, scratch in ((torch._neg_view(case.query), case.workspace), (case.query, torch._neg_view(case.workspace))):
        with pytest.raises(ValueError, match="view bits"):
            run(q, scratch)
    case.launch.assert_called_once()


def test_sparse_mla_rejects_scratch_over_attention_sink(monkeypatch):
    case = _cpu_sparse_decode(monkeypatch, return_lse=True, has_attention_sink=True)
    rows, heads, _ = case.query.shape
    original = torch.linspace(-1, 1, heads)
    sink = _view_at_byte(case.workspace, case.layout.layout.output_offset_bytes, original).copy_(original)
    case.declare(torch.empty_like(case.query), lse=torch.empty((rows, heads)), attention_sink=sink)
    with pytest.raises(ValueError, match="scratch"):
        _prepare_sparse_decode(case)
    with pytest.raises(ValueError, match="scratch"):
        case.session.register_finalizer.call_args.args[0]()
    case.launch.assert_not_called()
    assert torch.equal(sink, original)


@pytest.mark.parametrize("operand", ["query", "selected", "cache_lengths", "selected_lengths"])
def test_sparse_mla_rejects_scratch_over_live_inputs(monkeypatch, operand):
    case = _cpu_sparse_decode(monkeypatch, return_lse=True)
    tensors = dict(query=case.query, selected=case.selected, cache_lengths=case.lengths, selected_lengths=case.lengths)
    original = tensors[operand]
    overlap = _view_at_byte(case.workspace, case.layout.layout.output_offset_bytes + 16, original).copy_(original)
    case.declare(torch.empty_like(case.query), lse=torch.empty(case.query.shape[:2]), **{operand: overlap})
    with pytest.raises(ValueError, match="scratch.*disjoint"):
        _prepare_sparse_decode(case)
    with pytest.raises(ValueError, match="scratch.*disjoint"):
        case.session.register_finalizer.call_args.args[0]()
    case.launch.assert_not_called()
    assert torch.equal(overlap, original)


def test_sparse_mla_accepts_scratch_between_strided_cache_pages(monkeypatch):
    case = _cpu_sparse_decode(monkeypatch)
    page_bytes, scratch_bytes = case.cache.nbytes, case.workspace.nbytes
    storage = torch.zeros((2, page_bytes + scratch_bytes + case.query.nbytes), dtype=torch.uint8)
    case.cache = storage[:, :page_bytes].view(2, *case.cache.shape[1:])
    scratch = storage[0, page_bytes:page_bytes + scratch_bytes]
    query = _view_at_byte(storage[0], page_bytes + scratch_bytes, case.query).copy_(case.query)
    attention = case.declare(torch.empty_like(query), cache=case.cache, workspace=scratch, query=query)
    torch.testing.assert_close(_prepare_sparse_decode(case).run(), -case.query)
    case.session.register_finalizer.call_args.args[0]()
    torch.testing.assert_close(attention(), -case.query)
    assert torch.equal(query, case.query)
    assert not case.cache.any()


def test_sparse_mla_requires_aligned_page_addresses(monkeypatch):
    case = _cpu_sparse_decode(monkeypatch, glm_nsa=True)
    output = torch.empty_like(case.query[..., :512])
    padded = torch.empty_strided((2, 64, 656), (42000, 656, 1), dtype=torch.uint8)
    attention = case.declare(output, cache=padded)
    case.session.register_finalizer.call_args.args[0]()
    for invalid in _misaligned_glm_caches():
        with pytest.raises(ValueError, match="KV cache.*16-byte-aligned"):
            case.declare(output, cache=invalid)
        with pytest.raises(ValueError, match="KV cache.*16-byte-aligned"):
            attention.rebind_cache(invalid)
    assert attention.binding.kv_cache is padded
    torch.testing.assert_close(attention(), -case.query[..., :512])


def test_sparse_mla_flat_cache_alignment_uses_logical_page_stride():
    cache = torch.empty((4, 1, 584), dtype=torch.uint8)
    validate = partial(sparse_component._validate_kv_cache_layout, record_bytes=584,
                       dtype=cache.dtype, device=cache.device, flat_contiguous=True)
    validate(cache, page_size=2)
    validate(cache[:1], page_size=1)
    with pytest.raises(ValueError, match="16-byte-aligned page stride"):
        validate(cache.view(1, 4, 584), page_size=1)


def test_sparse_mla_dsv4_requires_physical_cache_pages():
    caps = sparse_mla.Caps(device="cpu", num_q_heads=8, max_q_rows=4, max_width=64, softmax_scale=1/16,
                           kv_dtype=torch.uint8, head_dim=512, page_size=64, model_type=sparse_mla.ModelType.DSV4)
    pages = torch.empty((2, 64, 584), dtype=torch.uint8)
    sparse_component._validate_kv_cache(pages, caps)
    with pytest.raises(ValueError, match="64 packed records"):
        sparse_component._validate_kv_cache(pages.view(1, 128, 584), caps)


@pytest.mark.parametrize("operand", ["declared", "rebound"])
@pytest.mark.parametrize("prepared", [False, True], ids=["before-bind", "before-launch"])
def test_sparse_mla_priming_rejects_mutated_cache(monkeypatch, operand, prepared):
    case = _cpu_sparse_decode(monkeypatch)
    storage = torch.full((64 * 40000,), 73, dtype=torch.uint8)
    output = _view_at_byte(storage, 528, case.query)
    attention = case.declare(output).functional(session=case.session)
    rebound = torch.empty_like(case.cache)
    attention.rebind_cache(rebound)
    prime = _prepare_sparse_decode(case) if prepared else None
    cache = case.cache if operand == "declared" else rebound
    cache.set_(storage.as_strided((1, 64, 528), (2560000, 40000, 1)))
    with pytest.raises(ValueError, match="KV cache.*packed"):
        if prepared:
            prime.run()
        else:
            _prepare_sparse_decode(case)
    case.launch.assert_not_called()
    assert (output.view(torch.uint8) == 73).all()


@pytest.mark.parametrize("functional", [False, True], ids=["fixed", "functional"])
def test_sparse_mla_rejects_unpacked_cache_records_before_launch(monkeypatch, functional):
    case = _cpu_sparse_decode(monkeypatch)
    storage = torch.full((64 * 40000,), 73, dtype=torch.uint8)
    unpacked = storage.as_strided((1, 64, 528), (2560000, 40000, 1))
    # Native attention reads byte 528 as the start of the second record.
    output = _view_at_byte(storage, 528, case.query)
    with pytest.raises(ValueError, match="KV cache.*packed"):
        case.declare(output, cache=unpacked)

    declared = case.cache.clone()
    attention = case.declare(output, cache=declared)
    if functional:
        attention.functional(session=case.session)
    finalize = case.session.register_finalizer.call_args_list[0].args[0]
    declared.set_(unpacked)
    with pytest.raises(ValueError, match="KV cache.*packed"):
        finalize()
    declared.set_(case.cache)
    for call in case.session.register_finalizer.call_args_list:
        call.args[0]()

    binding = attention.binding
    with pytest.raises(ValueError, match="KV cache.*packed"):
        attention.rebind_cache(unpacked)
    assert attention.inputs["kv_cache"] is declared and attention.binding is binding
    args = case.query, case.selected, case.lengths, case.lengths
    with pytest.raises(ValueError, match="KV cache.*packed"):
        attention(*args, cache=unpacked)
    if functional:
        with pytest.raises(ValueError, match="KV cache.*packed"):
            attention.attend_and_expand(*args, torch.empty((8, 512, 1)), cache=unpacked)
    declared.set_(unpacked)
    with pytest.raises(ValueError, match="KV cache.*packed"):
        attention(*args)
    if functional:
        with pytest.raises(ValueError, match="KV cache.*packed"):
            attention.attend_and_expand(*args, torch.empty((8, 512, 1)))
    else:
        with pytest.raises(ValueError, match="KV cache.*packed"):
            attention.attend_in_scratch()
    case.launch.assert_not_called()
    assert (output.view(torch.uint8) == 73).all()


def test_sparse_mla_refreshes_fixed_binding_after_cache_set(monkeypatch):
    case = _cpu_sparse_decode(monkeypatch)
    page_bytes = case.cache.nbytes
    storage = torch.full((2, page_bytes + case.query.nbytes), 73, dtype=torch.uint8)
    cache = storage[:, :page_bytes].view(2, 64, 528)
    output = _view_at_byte(storage, page_bytes, case.query)
    attention = case.declare(output, cache=cache)
    case.session.register_finalizer.call_args.args[0]()
    binding = attention.binding
    # Packing the pages at the same base address moves page 1 into the output.
    packed = storage.flatten()[:2 * page_bytes].view_as(cache)
    cache.set_(packed)
    with pytest.raises(ValueError, match="disjoint from the KV cache"):
        attention()
    case.launch.assert_not_called()
    assert (output.view(torch.uint8) == 73).all()
    cache.set_(torch.empty_like(packed))
    torch.testing.assert_close(attention(), -case.query)
    assert attention.binding is not binding and attention.binding.kv_cache is cache


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "fullgraph"])
@pytest.mark.parametrize("in_scratch", [False, True], ids=["fixed-output", "scratch-result"])
def test_fixed_sparse_mla_rejects_output_rebound_over_cache(monkeypatch, compiled, in_scratch):
    case = _cpu_sparse_decode(monkeypatch)
    output = torch.empty_like(case.query)
    attention = case.declare(output)
    case.session.register_finalizer.call_args.args[0]()
    assert attention.direct_output is sparse_component._SUPPORTS_BOUND_OUT

    _install_sparse_cpu_launch(monkeypatch, case, attention)
    run = attention.attend_in_scratch if in_scratch else attention
    if compiled:
        run = torch.compile(run, backend="eager", fullgraph=True)
    result = run()
    torch.testing.assert_close(result[0] if in_scratch else result, -case.query)
    case.launch.assert_called_once()
    assert ("out" in case.launch.call_args.kwargs) is (attention.direct_output and not in_scratch)

    saved = case.cache.clone()
    output.set_(_view_at_byte(case.cache, 0, output))
    with torch.compiler.set_stance("fail_on_recompile"), pytest.raises(ValueError, match="fixed sparse MLA"):
        run()
    case.launch.assert_called_once()
    assert torch.equal(case.cache, saved)


@pytest.mark.parametrize("operand", ["output", "lse", "q", "kv_cache", "scratch"])
@pytest.mark.parametrize("grow", [False, True], ids=["shrink", "grow"])
def test_compiled_fixed_sparse_mla_detects_storage_resize(monkeypatch, operand, grow):
    case = _cpu_sparse_decode(monkeypatch, return_lse=True)
    output, lse = torch.empty_like(case.query), torch.empty(case.query.shape[:2])
    tensor = dict(output=output, lse=lse, q=case.query, kv_cache=case.cache, scratch=case.workspace)[operand]
    storage = tensor.untyped_storage()
    # Shrinking only the unused tail changes the allocation size without invalidating any live element.
    size = storage.nbytes()
    storage.resize_(size + 256)
    attention = case.declare(output, lse=lse)
    case.session.register_finalizer.call_args.args[0]()
    _install_sparse_cpu_launch(monkeypatch, case, attention)
    run = torch.compile(attention, backend="eager", fullgraph=True)
    torch.testing.assert_close(run(), -case.query)
    case.launch.assert_called_once()
    case.launch.side_effect = AssertionError("sparse MLA launched after a finalized storage resize")
    for nbytes in ((size + 8192,) if grow else (size, 0)):
        storage.resize_(nbytes)
        with torch.compiler.set_stance("fail_on_recompile"), pytest.raises(ValueError, match="fixed sparse MLA"):
            run()
    case.launch.assert_called_once()


def test_sparse_mla_fixed_snapshot_lifetime(monkeypatch):
    case = _cpu_sparse_decode(monkeypatch)
    attention = case.declare(torch.empty_like(case.query))
    finalize = case.session.register_finalizer.call_args.args[0]
    finalize()
    previous = attention._fixed_handle
    finalize()
    handle = attention._fixed_handle
    assert handle != previous and previous not in sparse_component._FIXED_BINDINGS
    for invalid in (previous, handle):
        with pytest.raises(ValueError, match="fixed sparse MLA"):
            sparse_component._validate_sparse_mla_fixed([attention.output], invalid)
    owner = weakref.ref(attention)
    case.session.reset_mock()
    del attention, finalize
    gc.collect()
    assert owner() is None and handle not in sparse_component._FIXED_BINDINGS


@pytest.mark.parametrize("backend", ["inductor", "storage"])
def test_fixed_sparse_mla_compiler_checks_serializable_snapshot(monkeypatch, backend):
    from ignition.preparation.aot import StorageBackend, aot_forward

    case = _cpu_sparse_decode(monkeypatch)
    rows, heads, width = case.query.shape
    output = torch.empty((rows + 2, heads, width), dtype=case.query.dtype)[1:-1]
    attention = case.declare(output)
    case.session.register_finalizer.call_args.args[0]()
    _install_sparse_cpu_launch(monkeypatch, case, attention)
    if backend == "storage":
        compiled = aot_forward(attention, options={"compile_threads": 1})
        assert StorageBackend.serialize_compile_artifacts(compiled._artifacts.compiled_fn)
        attention.rebind_cache(case.cache.clone())
        run = partial(compiled, attention)
    else:
        run = torch.compile(attention, backend=backend, fullgraph=True, dynamic=False)
    torch.testing.assert_close(run(), -case.query)
    case.launch.side_effect = AssertionError("sparse MLA launched after its output storage moved")
    storage = output.untyped_storage()
    storage.resize_(storage.nbytes() + 256)
    with torch.compiler.set_stance("fail_on_recompile"), pytest.raises(ValueError, match="fixed sparse MLA"):
        run()
    case.launch.assert_called_once()


def test_fixed_sparse_mla_reselects_copy_target_after_output_set(monkeypatch):
    case = _cpu_sparse_decode(monkeypatch)
    output = torch.empty_like(case.query)
    attention = case.declare(output)
    case.session.register_finalizer.call_args.args[0]()
    output.set_(_view_at_byte(case.workspace, case.layout.layout.output_offset_bytes + 16, output))
    torch.testing.assert_close(attention(), -case.query)
    assert not attention.direct_output and attention._copy_target is not output
    output.set_(torch.empty_like(output))
    torch.testing.assert_close(attention(), -case.query)
    assert attention.direct_output is sparse_component._SUPPORTS_BOUND_OUT and attention._copy_target is output


def test_sparse_mla_rejects_incompatible_cache_geometry(monkeypatch):
    case = _cpu_sparse_decode(monkeypatch)
    cache = case.cache
    for invalid in (None, cache.flatten(), cache[0], cache[:, :0], cache[..., :-1], cache.float(), cache.to("meta"),
                    torch._neg_view(cache), cache.expand(2, -1, -1)):
        with pytest.raises(ValueError, match="KV cache"):
            case.declare(torch.empty_like(case.query), cache=invalid)
    case.session.declare.assert_not_called()


@pytest.mark.parametrize("operand", ["q", "selected_indices", "cache_lengths", "selected_lengths", "attention_sink",
                                     "lse"])
def test_fixed_sparse_mla_rechecks_rebound_operands(monkeypatch, operand):
    case = _cpu_sparse_decode(monkeypatch, return_lse=True, has_attention_sink=True)
    lse = torch.empty(case.query.shape[:2], dtype=torch.float32)
    attention = case.declare(torch.empty_like(case.query), lse=lse, selected_lengths=case.lengths.clone(),
                             attention_sink=torch.ones(case.query.shape[1]))
    case.session.register_finalizer.call_args.args[0]()
    if operand == "lse":
        lse.set_(lse.as_strided(lse.shape, (0, 1)))
        message = "LSE has internal overlap"
    else:
        tensor = attention.inputs[operand]
        tensor.set_(_view_at_byte(case.workspace, 0, tensor))
        message = "scratch must be disjoint"
    with pytest.raises(ValueError, match=message):
        attention()
    case.launch.assert_not_called()


def test_sparse_mla_accepts_flat_records_and_rejects_split_record_axes(monkeypatch):
    case = _cpu_sparse_decode(monkeypatch)
    flat = torch.empty((128, 1, 528), dtype=torch.uint8)
    split = case.cache.view(1, 64, 2, 264)
    output = torch.empty_like(case.query)
    with pytest.raises(ValueError, match="KV cache.*rank-3"):
        case.declare(output, cache=split)
    attention = case.declare(output, cache=flat).functional(session=case.session)
    for call in case.session.register_finalizer.call_args_list:
        call.args[0]()
    args = case.query, case.selected, case.lengths, case.lengths
    torch.testing.assert_close(attention(*args), -case.query)
    case.launch.reset_mock()
    for invalid in (case.cache[0], split):
        with pytest.raises(ValueError, match="KV cache.*rank-3"):
            attention.rebind_cache(invalid)
        with pytest.raises(ValueError, match="KV cache.*rank-3"):
            attention(*args, cache=invalid)
        with pytest.raises(ValueError, match="KV cache.*rank-3"):
            attention.attend_and_expand(*args, torch.empty((8, 512, 1)), cache=invalid)
    assert attention.inputs["kv_cache"] is flat
    case.launch.assert_not_called()


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("expand", [False, True], ids=["attend", "attend-and-expand"])
def test_compiled_sparse_mla_validates_explicit_cache(monkeypatch, backend, expand):
    case = _cpu_sparse_decode(monkeypatch)
    attention = case.declare(torch.empty_like(case.query)).functional(session=case.session)
    for call in case.session.register_finalizer.call_args_list:
        call.args[0]()
    args = case.query, case.selected, case.lengths, case.lengths
    expected = -case.query
    if expand:
        weight = torch.zeros((8, 512, 1), dtype=case.query.dtype)
        weight[:, 0] = 1
        args += (weight,)
        expected = expected[..., :1]
    run = torch.compile(attention.attend_and_expand if expand else attention.__call__, backend=backend, fullgraph=True)
    cache = torch.empty_strided((2, 64, 528), (64 * 528 + 32, 528, 1), dtype=torch.uint8)
    torch.testing.assert_close(run(*args, cache=cache), expected)
    case.launch.assert_called_once()
    case.launch.reset_mock()
    misaligned = torch.empty(cache.untyped_storage().nbytes() + 1, dtype=cache.dtype).as_strided(
        cache.shape, cache.stride(), 1)
    for invalid in (misaligned, torch._neg_view(cache), cache.as_strided(cache.shape, (64 * 528, 527, 1))):
        with pytest.raises(ValueError, match="KV cache"):
            run(*args, cache=invalid)
    case.launch.assert_not_called()


def test_sparse_mla_priming_rechecks_scratch_after_cache_rebind(monkeypatch):
    case = _cpu_sparse_decode(monkeypatch, return_lse=True)
    original = torch.full_like(case.cache, 73)
    replacement = _view_at_byte(case.workspace, 0, case.cache).copy_(original)
    attention = case.declare(torch.empty_like(case.query), lse=torch.empty(case.query.shape[:2]))
    attention.functional(session=case.session)
    prime = _prepare_sparse_decode(case)
    attention.rebind_cache(replacement)
    with pytest.raises(ValueError, match="scratch"):
        prime.run()
    case.launch.assert_not_called()
    assert torch.equal(replacement, original)


@pytest.mark.parametrize("alias", ["output", "lse"])
@pytest.mark.parametrize("functional", [False, True], ids=["fixed", "functional"])
def test_sparse_mla_protects_bound_cache(monkeypatch, alias, functional):
    case = _cpu_sparse_decode(monkeypatch, return_lse=alias == "lse")
    original = case.cache.clone()
    output = torch.empty_like(case.query)
    lse = None
    if alias == "output":
        output = _view_at_byte(case.cache, 0, output)
    else:
        lse = _view_at_byte(case.cache, 0, torch.empty(case.query.shape[:2], dtype=torch.float32))
    attention = case.declare(output, lse=lse)
    if functional:
        attention.functional(session=case.session)
        for call in case.session.register_finalizer.call_args_list:
            call.args[0]()
        for _ in range(2):
            values = attention(case.query, case.selected, case.lengths, case.lengths)
            if lse is not None:
                values, logsumexp = values
                torch.testing.assert_close(logsumexp, case.query[..., 0].float(), rtol=0, atol=0)
            torch.testing.assert_close(values, -case.query, rtol=0, atol=0)
    else:
        with pytest.raises(ValueError, match="KV cache"):
            case.session.register_finalizer.call_args.args[0]()
    assert torch.equal(case.cache, original)


@pytest.mark.parametrize("destination", ["output", "lse"])
def test_sparse_mla_rejects_fixed_result_over_attention_sink(monkeypatch, destination):
    case = _cpu_sparse_decode(monkeypatch, return_lse=destination == "lse", has_attention_sink=True)
    rows, heads, _ = case.query.shape
    output = torch.empty_like(case.query)
    lse = torch.empty((rows, heads), dtype=torch.float32) if destination == "lse" else None
    backing = output if destination == "output" else lse
    sink = backing.view(torch.float32).flatten()[1:1 + heads].fill_(0.25)
    case.declare(output, lse=lse, attention_sink=sink)
    with pytest.raises(ValueError, match="attention sink"):
        case.session.register_finalizer.call_args.args[0]()
    case.launch.assert_not_called()
    assert (sink == 0.25).all()


def test_sparse_mla_reads_persistent_sink_on_repeated_calls(monkeypatch):
    case = _cpu_sparse_decode(monkeypatch, return_lse=True, has_attention_sink=True)
    rows, heads, _ = case.query.shape
    sink = torch.linspace(-1, 1, heads)
    output = torch.empty_like(case.query)
    lse = torch.empty((rows, heads), dtype=torch.float32)
    attention = case.declare(output, lse=lse, attention_sink=sink)
    case.session.register_finalizer.call_args.args[0]()
    original = sink.clone()
    expected = (1 / (1 + original.exp())).bfloat16().view(1, heads, 1).expand_as(output)
    for _ in range(2):
        assert attention() is output
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        torch.testing.assert_close(lse, torch.log2(1 + original.exp()).expand_as(lse), rtol=0, atol=0)
        assert torch.equal(sink, original)


def test_sparse_mla_negative_output_uses_copy(monkeypatch):
    case = _cpu_sparse_decode(monkeypatch)
    backing = torch.empty_like(case.query)
    output = torch._neg_view(backing)
    attention = case.declare(output)
    case.session.register_finalizer.call_args.args[0]()
    assert attention() is output
    case.launch.assert_called_once_with(attention.binding)
    torch.testing.assert_close(output, -case.query, rtol=0, atol=0)
    torch.testing.assert_close(backing, case.query, rtol=0, atol=0)


@pytest.mark.parametrize("alias", ["same_view", "partial_overlap", "unused_head_major_rows"])
def test_sparse_mla_staged_output_scratch_result_overlap(monkeypatch, alias):
    case = _cpu_sparse_decode(monkeypatch, head_major=alias == "unused_head_major_rows")
    if alias == "unused_head_major_rows":
        rows, heads, width = case.query.shape
        storage = case.workspace[:2 * case.query.nbytes].view(case.query.dtype).view(heads, 2 * rows, width)
        output = storage[:, rows:].transpose(0, 1)
    else:
        offset = 16 if alias == "partial_overlap" else 0
        output = _view_at_byte(case.workspace, offset, case.query)
    attention = case.declare(output)
    case.session.register_finalizer.call_args.args[0]()
    assert not attention.direct_output
    assert (attention._copy_target is output) is (alias != "partial_overlap")
    assert attention() is output
    torch.testing.assert_close(output, -case.query, rtol=0, atol=0)


@pytest.mark.parametrize("alias", ["output_over_lse", "lse_over_values", "crossed", "partial_lse", "same_lse"])
def test_sparse_mla_preserves_both_scratch_results(monkeypatch, alias):
    case = _cpu_sparse_decode(monkeypatch, return_lse=True)
    layout = case.layout.layout
    output = torch.empty_like(case.query)
    lse = torch.empty(case.query.shape[:2], dtype=torch.float32)
    if alias in ("output_over_lse", "crossed"):
        output = _view_at_byte(case.workspace, layout.final_lse_offset_bytes, output)
    if alias in ("lse_over_values", "crossed"):
        lse = _view_at_byte(case.workspace, layout.output_offset_bytes, lse)
    elif alias in ("partial_lse", "same_lse"):
        offset = lse.element_size() if alias == "partial_lse" else 0
        lse = _view_at_byte(case.workspace, layout.final_lse_offset_bytes + offset, lse)
    attention = case.declare(output, lse=lse)
    case.session.register_finalizer.call_args.args[0]()
    assert attention() is output
    torch.testing.assert_close(output, -case.query, rtol=0, atol=0)
    torch.testing.assert_close(lse, case.query[..., 0].float(), rtol=0, atol=0)


def test_sparse_mla_rejects_overlapping_fixed_destinations(monkeypatch):
    case = _cpu_sparse_decode(monkeypatch, return_lse=True)
    output = torch.empty_like(case.query)
    lse = output.view(torch.float32)[..., 0]
    case.declare(output, lse=lse)
    with pytest.raises(ValueError, match="output and LSE must have disjoint storage"):
        case.session.register_finalizer.call_args.args[0]()


@pytest.mark.parametrize("destination,strides", [
    ("output", (512, 512, 1)), ("output", (0, 512, 1)), ("LSE", (2, 4)),
])
def test_sparse_mla_rejects_internal_destination_overlap(monkeypatch, destination, strides):
    case = _cpu_sparse_decode(monkeypatch, return_lse=destination == "LSE")
    output, lse = torch.empty_like(case.query), None
    if destination == "output":
        output = torch.empty_strided(output.shape, strides, dtype=output.dtype)
    else:
        lse = torch.empty_strided(output.shape[:2], strides, dtype=torch.float32)
    with pytest.raises(ValueError, match=rf"{destination}.*internal overlap"):
        case.declare(output, lse=lse)
    case.session.declare.assert_not_called()
    case.launch.assert_not_called()


@pytest.mark.parametrize("strides", [(512, 4 * 512, 1), (8 * 520, 520, 1)], ids=["head-major", "padded-records"])
def test_functional_sparse_mla_preserves_strided_destinations(monkeypatch, strides):
    case = _cpu_sparse_decode(monkeypatch, return_lse=True)
    output = torch.empty_strided(case.query.shape, strides, dtype=case.query.dtype)
    lse = torch.empty_strided(case.query.shape[:2], (2, 5), dtype=torch.float32)
    attention = case.declare(output, lse=lse).functional(session=case.session)
    for call in case.session.register_finalizer.call_args_list:
        call.args[0]()
    values, logsumexp = attention(case.query, case.selected, case.lengths, case.lengths)
    assert values.stride() == strides
    assert logsumexp.stride() == lse.stride()
    torch.testing.assert_close(values, -case.query, rtol=0, atol=0)
    torch.testing.assert_close(logsumexp, case.query[..., 0].float(), rtol=0, atol=0)


@pytest.mark.parametrize("value_offset", [0, 2], ids=["adjacent-fields", "two-byte-overlap"])
def test_sparse_mla_fixed_results_in_strided_records(monkeypatch, value_offset):
    case = _cpu_sparse_decode(monkeypatch, return_lse=True)
    rows, heads, _ = case.query.shape
    records = torch.full((rows, heads, 1040), 0xA5, dtype=torch.uint8)
    output = records[..., value_offset:value_offset + 1024].view(torch.bfloat16)
    lse = records[..., 1024:1028].view(torch.float32).squeeze(-1)
    attention = case.declare(output, lse=lse)
    finalize = case.session.register_finalizer.call_args.args[0]
    if value_offset:
        with pytest.raises(ValueError, match="output and LSE must have disjoint storage"):
            finalize()
        return
    finalize()
    for _ in range(2):
        case.query.add_(1)
        assert attention() is output
        torch.testing.assert_close(output, -case.query, rtol=0, atol=0)
        torch.testing.assert_close(lse, case.query[..., 0].float(), rtol=0, atol=0)
        assert (records[..., 1028:] == 0xA5).all()


def test_sparse_mla_overlap_with_broadcast_and_interleaved_strides():
    storage = torch.empty(20, dtype=torch.uint8)
    view = storage.view(torch.int16).as_strided((2, 3, 1000), (3, 2, 0), storage_offset=1)
    # Each element occupies two bytes. The two rows interleave and the broadcast axis repeats them.
    occupied = {start + byte for start in (2, 6, 10, 8, 12, 16) for byte in (0, 1)}
    buffers = {"scratch": [view, storage[:0]]}
    for offset in range(storage.numel()):
        destination = storage[offset:offset + 1]
        assert sparse_component._overlaps_buffers(destination, buffers) is (offset in occupied)
        assert sparse_component._overlaps_buffers(view, [destination]) is (offset in occupied)


def test_sparse_mla_overlap_with_equal_nonzero_strides():
    storage = torch.empty(2 * (4096 + 16 + 512), dtype=torch.bfloat16)
    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start()
    try:
        for shape in ((128, 16, 128), (4096, 16, 512)):
            view = storage.as_strided(shape, (2, 2, 2))
            gap = storage.as_strided(shape, (2, 2, 2), storage_offset=1)
            last = 2 * sum(size - 1 for size in shape)
            tracemalloc.reset_peak()
            baseline, _ = tracemalloc.get_traced_memory()
            assert sparse_component._has_internal_overlap(view)
            assert not sparse_component._storage_spans_overlap(view, gap)
            assert sparse_component._storage_spans_overlap(view, storage[last:last + 1])
            assert tracemalloc.get_traced_memory()[1] - baseline < 1024 * 1024
        # The two inner axes exceed their span even with ample space between outer slices.
        view = torch.empty_strided((2, 512, 512), (1_000_000, 2, 3), dtype=storage.dtype)
        tracemalloc.reset_peak()
        baseline, _ = tracemalloc.get_traced_memory()
        assert sparse_component._has_internal_overlap(view)
        assert tracemalloc.get_traced_memory()[1] - baseline < 1024 * 1024
    finally:
        if not already_tracing:
            tracemalloc.stop()


def test_sparse_mla_strided_overlap_matches_exact_bytes():
    rng = np.random.default_rng(53)
    storage = torch.empty(512, dtype=torch.uint8)

    def sample():
        ndim = int(rng.integers(1, 5))
        shape = tuple(map(int, rng.integers(0, 5, size=ndim)))
        strides = tuple(map(int, rng.integers(0, 8, size=ndim)))
        dtype = (torch.uint8, torch.bfloat16, torch.int32)[int(rng.integers(3))]
        offset = int(rng.integers(8))
        view = storage.view(dtype).as_strided(shape, strides, offset)
        itemsize = view.element_size()
        starts = (offset + sum(i * stride for i, stride in zip(index, strides)) for index in np.ndindex(shape))
        occupied = {start * itemsize + byte for start in starts for byte in range(itemsize)}
        return view, occupied

    for _ in range(4096):
        left, left_bytes = sample()
        right, right_bytes = sample()
        assert sparse_component._has_internal_overlap(left) is (len(left_bytes) < left.nbytes)
        assert sparse_component._storage_spans_overlap(left, right) is bool(left_bytes & right_bytes)
        intervals = list(sparse_component._occupied_byte_intervals(left))
        assert all(end < start for (_, end), (start, _) in zip(intervals, intervals[1:]))
        base = storage.data_ptr()
        assert {address - base for lo, hi in intervals for address in range(lo, hi)} == left_bytes


def test_sparse_mla_interleaved_values_and_lse_have_disjoint_stride_residues(record_property):
    rows, heads, width = 4096, 16, 512
    storage = torch.empty(rows * 32768, dtype=torch.bfloat16)
    values = storage.as_strided((rows, heads, width), (32768, 2048, 4))
    lse = storage.view(torch.float32).as_strided((rows, heads), (16384, 1024), storage_offset=1)
    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        baseline, _ = tracemalloc.get_traced_memory()
        start = perf_counter()
        overlaps = sparse_component._storage_spans_overlap(values, lse)
        elapsed = perf_counter() - start
        peak = tracemalloc.get_traced_memory()[1] - baseline
    finally:
        if not already_tracing:
            tracemalloc.stop()
    record_property("wall_seconds", elapsed)
    record_property("tracemalloc_peak_bytes", peak)
    assert not overlaps
    assert elapsed < 0.05
    assert peak < 64 * 1024


def test_sparse_mla_overlap_in_separated_rows_with_interleaved_heads():
    storage = torch.empty(4096 * 9000, dtype=torch.bfloat16)
    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start()
    try:
        # Sixteen rows already exceed the heap budget if every element's address is sorted.
        for rows in (16, 4096):
            shape = (rows, 16, 512)
            view = storage.as_strided(shape, (9000, 513, 2))
            tracemalloc.reset_peak()
            baseline, _ = tracemalloc.get_traced_memory()
            assert not sparse_component._has_internal_overlap(view)
            assert sparse_component._has_internal_overlap(storage.as_strided(shape, (9000, 512, 2)))
            assert sparse_component._storage_spans_overlap(view, storage[9000 + 513:9000 + 514])
            assert not sparse_component._storage_spans_overlap(view, storage[9000 + 511:9000 + 512])
            assert tracemalloc.get_traced_memory()[1] - baseline < 2 * 1024 * 1024
    finally:
        if not already_tracing:
            tracemalloc.stop()


@pytest.mark.parametrize("row_stride,overlap", [(8704, False), (8702, False), (8703, True)])
def test_sparse_mla_overlap_in_interleaved_outer_rows(row_stride, overlap):
    shape = (4096, 16, 512)
    storage = torch.empty(shape[0] * row_stride + 16, dtype=torch.bfloat16)
    view = storage.as_strided(shape, (row_stride, 513, 2))
    last_row = (shape[0] - 1) * row_stride
    hit, gap = storage[last_row + 513:last_row + 514], storage[last_row + 511:last_row + 512]
    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        baseline, _ = tracemalloc.get_traced_memory()
        assert sparse_component._has_internal_overlap(view) is overlap
        assert sparse_component._storage_spans_overlap(view[0], view[1]) is overlap
        assert sparse_component._storage_spans_overlap(view, hit)
        assert not sparse_component._storage_spans_overlap(view, gap)
        assert tracemalloc.get_traced_memory()[1] - baseline < 2 * 1024 * 1024
    finally:
        if not already_tracing:
            tracemalloc.stop()


@pytest.mark.parametrize("alias", ["query", "partial_scratch_result", "unplanned_head_major"])
def test_functional_sparse_mla_uses_output_layout_for_aliased_declaration(monkeypatch, alias):
    case = _cpu_sparse_decode(monkeypatch)
    declared = case.query
    if alias == "partial_scratch_result":
        declared = _view_at_byte(case.workspace, 2, case.query)
    elif alias == "unplanned_head_major":
        rows, heads, width = case.query.shape
        declared = case.query.view(heads, rows, width).transpose(0, 1)
    attention = case.declare(declared)
    assert not attention.direct_output
    attention.functional(session=case.session)
    for call in case.session.register_finalizer.call_args_list:
        call.args[0]()
    result = attention(case.query, case.selected, case.lengths, case.lengths)
    assert attention.direct_output is (sparse_component._SUPPORTS_BOUND_OUT and alias != "unplanned_head_major")
    if attention.direct_output:
        assert case.launch.call_args.kwargs["out"].is_set_to(result)
    else:
        assert "out" not in case.launch.call_args.kwargs
    torch.testing.assert_close(result, -case.query, rtol=0, atol=0)


@pytest.mark.parametrize("options", [
    {"reduction_order": "other"}, {"reduction_order": np.array(["shard_owner"])},
    {"reduction_order": np.array(["local", "shard_owner"])}, {"round_before_weight": 0}, {"trigger_dependents": 0},
])
def test_all_reduce_rmsnorm_rejects_invalid_semantics(options):
    source = torch.empty((4, 6144), dtype=torch.bfloat16)
    assert not PreparedAllReduceRMSNorm.fits(_FakeOneshotRuntime(), source, **options)


@pytest.mark.parametrize("misaligned", ["source", "residual", "weight", "output", "input_addend"])
def test_all_reduce_rmsnorm_requires_aligned_operands(misaligned):
    runtime = _FakeOneshotRuntime()
    operands = {name: torch.empty((4, 6144), dtype=torch.bfloat16)
                for name in ("source", "residual", "output", "input_addend")}
    operands["weight"] = torch.empty(6144, dtype=torch.bfloat16)
    assert PreparedAllReduceRMSNorm.fits(runtime, **operands)
    tensor = operands[misaligned]
    storage = torch.empty(tensor.numel() + 1, dtype=tensor.dtype)
    operands[misaligned] = storage[1:].view_as(tensor)
    assert not PreparedAllReduceRMSNorm.fits(runtime, **operands)
    assert not PreparedAllReduceRMSNorm.fits(runtime, **operands, reduction_order="shard_owner")
    with pytest.raises(ValueError, match="16-byte-aligned"):
        PreparedAllReduceRMSNorm(**operands, eps=1e-5, runtime=runtime, session=None, coordinator=None, name="norm")


@pytest.mark.parametrize("operand", ["source", "residual", "weight", "output", "input_addend"])
@pytest.mark.parametrize("invalid", ["stride", "shape", "dtype", "device", "negative"])
def test_fused_collective_operand_metadata(operand, invalid):
    runtime = _FakeOneshotRuntime()
    operands = {name: torch.empty((4, 6144), dtype=torch.bfloat16)
                for name in ("source", "residual", "output", "input_addend")}
    operands["weight"] = torch.empty(6144, dtype=torch.float32)
    tensor = operands[operand]
    if invalid == "stride":
        stride = (6145, 1) if tensor.ndim == 2 else (2,)
        tensor = torch.empty_strided(tensor.shape, stride, dtype=tensor.dtype)
        assert tensor.data_ptr() % 16 == 0
    elif invalid == "shape":
        tensor = tensor.view(1, -1)
    elif invalid == "dtype":
        tensor = tensor.float() if operand == "input_addend" else tensor.int()
    elif invalid == "negative":
        tensor = torch._neg_view(tensor)
    else:
        tensor = tensor.to("meta")
    operands[operand] = tensor
    assert not PreparedAllReduceRMSNorm.fits(runtime, **operands)
    if operand in ("source", "residual", "input_addend"):
        assert not PreparedAllReduceAdd.fits(runtime, operands["source"], operands["residual"],
                                             input_addend=operands["input_addend"])


def test_fused_collective_mixed_dtypes_and_in_place_residual():
    runtime = _FakeOneshotRuntime()
    source = torch.empty((4, 6144), dtype=torch.bfloat16)
    residual = torch.empty_like(source, dtype=torch.float32)
    weight = torch.empty(6144, dtype=torch.float32)
    output, addend = torch.empty_like(source), torch.empty_like(source)
    assert PreparedAllReduceRMSNorm.fits(runtime, source, residual, weight, output, input_addend=addend)
    assert PreparedAllReduceRMSNorm.fits(runtime, source, residual, weight, output, input_addend=source)
    assert PreparedAllReduceAdd.fits(runtime, source, residual, input_addend=addend)
    assert not PreparedAllReduceRMSNorm.fits(runtime, source, residual, weight, residual)
    assert not PreparedAllReduceRMSNorm.fits(runtime, source, residual, weight, residual.view_as(residual))
    assert not PreparedAllReduceAdd.fits(runtime, source, source)
    runtime.eager_tables = False
    assert not PreparedAllReduceAdd.fits(runtime, source, residual, input_addend=addend)


def test_grouped_reductions_reject_lazy_negative_metadata():
    runtime = _FakeOneshotRuntime()
    values = torch.empty((4, 2, 64), dtype=torch.bfloat16)
    weights, ids = torch.ones((4, 2)), torch.zeros((4, 2), dtype=torch.int32)
    residual = torch.zeros((4, 64), dtype=values.dtype)
    assert PreparedAllReduceAdd.fits(runtime, WeightedGroupSource(values, weights, ids, 128), residual)
    for weight_view, id_view in ((torch._neg_view(weights), ids), (weights, torch._neg_view(ids))):
        assert not PreparedAllReduceAdd.fits(runtime, WeightedGroupSource(values, weight_view, id_view, 128), residual)


@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
def test_fused_reduction_checks_live_group_metadata_alignment(monkeypatch, id_dtype):
    runtime = _cpu_collective_runtime(monkeypatch)
    values = torch.ones((4, 2, 64), dtype=torch.bfloat16)
    weights = torch.ones(9, dtype=torch.float32)[1:].view(4, 2)
    ids = torch.zeros(9, dtype=id_dtype)[1:].view(4, 2)
    residual = torch.zeros((4, 64), dtype=values.dtype)
    add = PreparedAllReduceAdd(WeightedGroupSource(values, weights, ids, 128), residual, runtime=runtime,
                               session=Mock(spec=RecordedPreparationSession), coordinator=None, name="groups")
    runtime.all_reduce_fused_add.side_effect = lambda source, residual, **kwargs: residual.add_(source.sum(dim=1))
    add(values, residual)
    assert torch.equal(residual, torch.full_like(residual, 2))
    runtime.all_reduce_fused_add.reset_mock()
    for tensor in (weights, ids):
        original = tensor.detach()
        tensor.set_(torch.frombuffer(bytearray(tensor.nbytes + 1), dtype=tensor.dtype, offset=1).view_as(tensor))
        with pytest.raises(ValueError, match=f"{tensor.element_size()}-byte-aligned"):
            add(values, residual)
        tensor.set_(original)
    runtime.all_reduce_fused_add.assert_not_called()
    assert torch.equal(residual, torch.full_like(residual, 2))


@pytest.mark.parametrize("backend", [None, "aot_eager", "inductor"], ids=["eager", "aot_eager", "inductor"])
def test_fused_norm_rejects_lazy_output_override_before_launch(monkeypatch, backend):
    runtime = _cpu_collective_runtime(monkeypatch)
    source = torch.ones((1, 64), dtype=torch.bfloat16)
    residual, bound, explicit = torch.zeros_like(source), torch.zeros_like(source), torch.zeros_like(source)
    norm = PreparedAllReduceRMSNorm(source, residual, source[0], bound, eps=1e-5, runtime=runtime,
                                    session=Mock(spec=RecordedPreparationSession), coordinator=None, name="norm")
    run = torch.compile(norm.__call__, backend=backend, fullgraph=True) if backend else norm
    assert run(source, residual, output=explicit) is explicit
    runtime.all_reduce_fused_add_rms_norm.assert_called_once()
    runtime.all_reduce_fused_add_rms_norm.reset_mock()
    saved_residual, saved_output = residual.clone(), explicit.clone()
    with pytest.raises(ValueError, match="lazy-negative"):
        run(source, residual, output=torch._neg_view(explicit))
    runtime.all_reduce_fused_add_rms_norm.assert_not_called()
    assert torch.equal(residual, saved_residual) and torch.equal(explicit, saved_output)
    assert not bound.count_nonzero()


def test_fused_collective_checks_conjugate_view_bits_on_all_operands():
    operands = [torch.ones((1, 8), dtype=torch.complex64) for _ in range(3)]
    for index in range(len(operands)):
        residual, source, output = [t.conj() if i == index else t for i, t in enumerate(operands)]
        with pytest.raises(ValueError, match="conjugate"):
            validate_fused_all_reduce(residual, [source], output)


def test_all_reduce_rmsnorm_disjoint_result_ranges():
    runtime = _FakeOneshotRuntime()
    source = torch.empty((4, 64), dtype=torch.bfloat16)
    weight = torch.ones(64, dtype=source.dtype)
    storage = torch.empty(2 * source.nbytes, dtype=torch.uint8)
    first = _view_at_byte(storage, 0, source)
    for offset, fits in ((16, False), (source.nbytes, True)):
        second = _view_at_byte(storage, offset, source)
        assert PreparedAllReduceRMSNorm.fits(runtime, source, first, weight, second) is fits
        assert PreparedAllReduceRMSNorm.fits(runtime, source, second, weight, first) is fits


@pytest.mark.parametrize("operand", ["source", "input_addend", "values", "weights", "ids", "norm_weight"])
def test_fused_collective_results_disjoint_from_read_operands(operand):
    runtime = _FakeOneshotRuntime()
    rows, groups, hidden = 4, 2, 64
    operands = {
        "source": torch.empty((rows, hidden), dtype=torch.bfloat16),
        "input_addend": torch.empty((rows, hidden), dtype=torch.bfloat16),
        "values": torch.empty((rows, groups, hidden), dtype=torch.bfloat16),
        "weights": torch.empty((rows, groups), dtype=torch.float32),
        "ids": torch.empty((rows, groups), dtype=torch.int32),
        "norm_weight": torch.empty(hidden, dtype=torch.float32),
    }
    result = torch.empty((rows, hidden), dtype=torch.float32)
    size = operands[operand].nbytes
    storage = torch.empty(size + result.nbytes, dtype=torch.uint8)
    operands[operand] = _view_at_byte(storage, 0, operands[operand])
    source = operands["source"]
    if operand in ("values", "weights", "ids"):
        source = WeightedGroupSource(operands["values"], operands["weights"], operands["ids"], 128)
    norm_fits = partial(PreparedAllReduceRMSNorm.fits, runtime, source, weight=operands["norm_weight"],
                        input_addend=operands["input_addend"])
    for offset, fits in ((size, True), (size - 16, False)):
        destination = _view_at_byte(storage, offset, result)
        assert norm_fits(residual=destination, output=result) is fits
        assert norm_fits(residual=result, output=destination) is fits
        if operand != "norm_weight":
            assert PreparedAllReduceAdd.fits(runtime, source, destination, input_addend=operands["input_addend"]) is fits


def test_fused_collective_symbolic_byte_ranges():
    shapes = ShapeEnv()
    with FakeTensorMode(shape_env=shapes):
        rows = shapes.create_unbacked_symint()
        torch._check(rows >= 1)
        storage = torch.empty(2 * rows, dtype=torch.bfloat16)
        first = storage.as_strided((rows,), (1,), 0)
        second = storage.as_strided((rows,), (1,), rows)
        validate_fused_all_reduce(second, [first])
        with pytest.raises(ValueError, match="disjoint"):
            validate_fused_all_reduce(second, [second.view_as(second)])


def test_fused_collective_traces_symbolic_contiguity_and_checks_live_strides():
    def check(source, residual):
        validate_fused_all_reduce(residual, [source])
        return residual

    shapes = ShapeEnv()
    with FakeTensorMode(shape_env=shapes):
        rows = shapes.create_unbacked_symint()
        torch._check(rows >= 1)
        traced = make_fx(check)(torch.empty_strided((rows, 8), (16, 1)), torch.empty((rows, 8)))
        with pytest.raises(ValueError, match="contiguous"):
            make_fx(check)(torch.empty_strided((2, 8), (16, 1)), torch.empty((2, 8)))
    residual = torch.empty((1, 8))
    assert traced(torch.empty_strided((1, 8), (16, 1)), residual) is residual
    with pytest.raises(ValueError, match="contiguous"):
        traced(torch.empty_strided((2, 8), (16, 1)), torch.empty((2, 8)))


@pytest.mark.parametrize("backend,warmup", [
    ("eager", False), ("aot_eager", False), ("inductor", False), ("eager", True), ("inductor", True),
], ids=["trace-eager", "trace-aot-eager", "trace-inductor", "runtime-eager", "runtime-inductor"])
def test_composed_reductions_reject_alias_after_residual_update(monkeypatch, backend, warmup):
    runtime = _cpu_collective_runtime(monkeypatch)
    common = dict(runtime=runtime, session=Mock(spec=RecordedPreparationSession), coordinator=None)
    first = torch.ones((1, 64), dtype=torch.bfloat16)
    # The first update changes the residual prefix while preserving the suffix shared with the second source.
    first[:, 32:] = 0
    storage = torch.full((96,), 3, dtype=first.dtype)
    residual, second = storage[:64].view_as(first), storage[32:].view_as(first)
    weight, output = torch.ones(64, dtype=first.dtype), torch.zeros_like(first)
    add = PreparedAllReduceAdd(first, residual, name="add", **common)
    norm = PreparedAllReduceRMSNorm(first, residual, weight, output, eps=1e-5, name="norm", **common)

    def reduce_twice(first, second, residual, output):
        residual = add(first, residual)
        return norm(second, residual, output=output)

    run = torch.compile(reduce_twice, backend=backend, fullgraph=True)
    if warmup:
        assert run(first, second.clone(), residual, output) is output
        for launch in (runtime.all_reduce_fused_add, runtime.all_reduce_fused_add_rms_norm):
            launch.assert_called_once()
            launch.reset_mock()
        output.zero_()
        # A distinct Storage at the same address makes the overlap observable only on live tensors.
        second = torch.from_numpy(second.view(torch.uint8).numpy()).view(first.dtype)

    saved_reads = [t.clone() for t in (first, second, weight)]
    expected_residual = residual + first if warmup else residual.clone()
    with torch.compiler.set_stance("fail_on_recompile" if warmup else "default"):
        with pytest.raises(ValueError, match="disjoint"):
            run(first, second, residual, output)
    assert runtime.all_reduce_fused_add.call_count == int(warmup)
    runtime.all_reduce_fused_add_rms_norm.assert_not_called()
    assert torch.equal(residual, expected_residual) and not output.count_nonzero()
    for tensor, saved in zip((first, second, weight), saved_reads, strict=True):
        assert torch.equal(tensor, saved)


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_composed_reductions_with_shared_storage_after_disjoint_warmup(monkeypatch, backend):
    runtime = _cpu_collective_runtime(monkeypatch)
    source = torch.ones((1, 64), dtype=torch.bfloat16)
    storage = torch.zeros(96, dtype=source.dtype)
    residual, second = storage[:64].view_as(source), storage[32:].view_as(source)
    add = PreparedAllReduceAdd(source, residual, runtime=runtime, session=Mock(spec=RecordedPreparationSession),
                               coordinator=None, name="add")

    def reduce_twice(first, second, residual):
        return add(second, add(first, residual))

    run = torch.compile(reduce_twice, backend=backend, fullgraph=True)
    run(source, second.clone(), residual)
    launch = runtime.all_reduce_fused_add
    launch.reset_mock()
    with pytest.raises(ValueError, match="disjoint"):
        run(source, residual, residual)
    launch.assert_not_called()
    with torch.compiler.set_stance("fail_on_recompile"):
        if backend == "aot_eager":
            run(source, second, residual)
            assert launch.call_count == 2
        else:
            with pytest.raises(ValueError, match="disjoint"):
                run(source, second, residual)
            launch.assert_called_once()


@pytest.mark.parametrize("backend", [None, "aot_eager", "inductor"], ids=["eager", "aot_eager", "inductor"])
def test_functional_collectives_validate_call_operands_before_launch(monkeypatch, backend):
    runtime = _cpu_collective_runtime(monkeypatch)
    session = Mock(spec=RecordedPreparationSession)
    common = dict(runtime=runtime, session=session, coordinator=None)
    source = torch.full((1, 64), 2, dtype=torch.bfloat16)
    weight, addend = torch.ones(64, dtype=source.dtype), torch.ones_like(source)
    residual, output = torch.ones_like(source), torch.zeros_like(source)
    norm = PreparedAllReduceRMSNorm(source, residual, weight, output, eps=1e-5, name="norm", **common)
    add = PreparedAllReduceAdd(source, residual, input_addend=addend, name="add", **common)
    norm.functional(session=session)
    add.functional(session=session)
    with FakeTensorMode(allow_non_fake_inputs=True) as mode:
        fake_storage = torch.empty((2, 64), dtype=source.dtype)
        fake_source, fake_residual = fake_storage[:1], fake_storage[1:]
        norm(fake_source, fake_residual)
        add(fake_source, fake_residual, input_addend=fake_source)
        with pytest.raises(ValueError, match="disjoint"):
            norm(fake_source, fake_residual, output=mode.from_tensor(weight).view_as(fake_source))
        with pytest.raises(ValueError, match="disjoint"):
            add(fake_source, fake_storage.flatten()[8:72].view_as(fake_source))

    def norm_into_weight(source, residual):
        return norm(source, residual, output=weight.view_as(source))

    call_norm, call_add = norm.__call__, add.__call__
    if backend:
        call_norm = torch.compile(call_norm, backend=backend, fullgraph=True)
        call_add = torch.compile(call_add, backend=backend, fullgraph=True)
        norm_into_weight = torch.compile(norm_into_weight, backend=backend, fullgraph=True)

    assert call_norm(source, residual, output=output) is output
    assert torch.equal(output, torch.full_like(output, 7))
    assert call_add(source, residual, input_addend=addend) is residual
    assert torch.equal(residual, torch.full_like(residual, 6))
    for launch in (runtime.all_reduce_fused_add_rms_norm, runtime.all_reduce_fused_add):
        launch.assert_called_once()
        launch.reset_mock()

    storage = torch.ones((2, 64), dtype=source.dtype)
    overlap = storage.flatten()[8:72].view_as(source)
    strided = storage.flatten()[::2].view_as(source)
    # Separate Storage objects at the same address can only be recognized on real operands.
    external_alias = torch.from_numpy(source.view(torch.uint8).numpy()).view(source.dtype)
    weight_alias = torch.from_numpy(weight.view(torch.uint8).numpy()).view(weight.dtype).view_as(source)
    protected = (source, residual, weight, output, addend, storage)
    saved_bytes = [tensor.view(torch.uint8).clone() for tensor in protected]
    with pytest.raises(ValueError, match="disjoint"):
        norm_into_weight(source, residual)
    for dest, out in ((residual, weight.view_as(source)), (residual, weight_alias),
                      (storage[:1], overlap), (source, output)):
        with pytest.raises(ValueError, match="disjoint"):
            call_norm(source, dest, output=out)
    with pytest.raises(ValueError, match="contiguous"):
        call_norm(source, residual, output=strided)
    for src, dest in ((source, source), (source, external_alias), (storage[:1], overlap), (source, addend)):
        with pytest.raises(ValueError, match="disjoint"):
            call_add(src, dest, input_addend=addend)
    with pytest.raises(ValueError, match="contiguous"):
        call_add(source, strided, input_addend=addend)
    runtime.all_reduce_fused_add_rms_norm.assert_not_called()
    runtime.all_reduce_fused_add.assert_not_called()
    for tensor, saved in zip(protected, saved_bytes, strict=True):
        assert torch.equal(tensor.view(torch.uint8), saved)


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "fullgraph"])
@pytest.mark.parametrize("rows", [1, 9])
def test_sliced_rmsnorm_uses_prepared_output_dtype(monkeypatch, rows, compiled):
    runtime = _cpu_collective_runtime(monkeypatch)
    session = Mock(spec=RecordedPreparationSession)
    source = torch.arange(1, rows + 1, dtype=torch.bfloat16)[:, None].repeat(1, 64)
    residual, weight = torch.zeros_like(source), torch.ones(64, dtype=source.dtype)
    output = torch.empty_like(source, dtype=torch.float32)

    def write(source, residual, weight, eps, *, out, **kwargs):
        residual.add_(source)
        out.copy_(residual.float() + 1 / 1024)

    def prepare(length, suffix):
        op = PreparedAllReduceRMSNorm(source[:length], residual[:length], weight, output[:length],
            eps=1e-5, runtime=runtime, session=session, coordinator=None, name=f"norm{suffix}")
        return op.functional(session=session)

    runtime.all_reduce_fused_add_rms_norm.side_effect = write
    reduction = decoder.SlicedReduction(rows, prepare, normalizes=True)

    def reduce_rows(source, residual):
        return reduction(source, residual)

    run = torch.compile(reduce_rows, backend="eager", fullgraph=True) if compiled else reduce_rows
    torch.testing.assert_close(run(source, residual), source.float() + 1 / 1024, rtol=0, atol=0)
    torch.testing.assert_close(residual, source)
    assert runtime.all_reduce_fused_add_rms_norm.call_count == len(reduction.bounds)


def test_sliced_rmsnorm_rejects_inconsistent_output_dtypes(monkeypatch):
    runtime = _cpu_collective_runtime(monkeypatch)
    source = torch.ones((9, 64), dtype=torch.bfloat16)
    residual, weight = torch.zeros_like(source), torch.ones(64, dtype=source.dtype)

    def prepare(length, suffix):
        output = torch.empty_like(source[:length], dtype=torch.float32 if length == 5 else source.dtype)
        return PreparedAllReduceRMSNorm(source[:length], residual[:length], weight, output, eps=1e-5,
            runtime=runtime, session=Mock(spec=RecordedPreparationSession), coordinator=None, name=f"norm{suffix}")

    reduction = decoder.SlicedReduction(9, prepare, normalizes=True)
    with pytest.raises(ValueError, match="same output dtype"):
        reduction(source, residual)
    runtime.all_reduce_fused_add_rms_norm.assert_not_called()
    assert not residual.count_nonzero()


@pytest.mark.parametrize("normalizes", [False, True], ids=["add", "rmsnorm"])
@pytest.mark.parametrize("backend", [None, "aot_eager", "inductor"], ids=["eager", "aot_eager", "inductor"])
def test_sliced_reduction_validates_whole_operands_before_launch(monkeypatch, normalizes, backend):
    runtime = _cpu_collective_runtime(monkeypatch)
    common = dict(runtime=runtime, session=Mock(spec=RecordedPreparationSession), coordinator=None)
    source = torch.ones((16, 64), dtype=torch.bfloat16)
    residual, output = torch.ones_like(source), torch.empty_like(source)
    weight_storage = torch.full_like(source, 3)
    weight = weight_storage[-1]

    def prepare(length, suffix):
        if normalizes:
            return PreparedAllReduceRMSNorm(source[:length], residual[:length], weight, output[:length],
                                            eps=1e-5, name=f"norm{suffix}", **common)
        return PreparedAllReduceAdd(source[:length], residual[:length], name=f"add{suffix}", **common)

    reduction = decoder.SlicedReduction(16, prepare, normalizes=normalizes)
    run = torch.compile(reduction.__call__, backend=backend, fullgraph=True) if backend else reduction
    result = run(source, residual)
    assert torch.equal(residual, torch.full_like(residual, 2))
    assert torch.equal(result, torch.full_like(residual, 7) if normalizes else residual)
    launch = runtime.all_reduce_fused_add_rms_norm if normalizes else runtime.all_reduce_fused_add
    assert launch.call_count == 2
    launch.reset_mock()

    storage = torch.ones((24, 64), dtype=source.dtype)
    saved_bytes = storage.view(torch.uint8).clone()
    with pytest.raises(ValueError, match="matching.*16 rows"):
        run(storage[:17], torch.zeros_like(storage[:17]))
    with pytest.raises(ValueError, match="disjoint"):
        run(storage[:16], storage[8:24])
    if normalizes:
        saved_weight = weight_storage.view(torch.uint8).clone()
        with pytest.raises(ValueError, match="disjoint"):
            run(source, weight_storage)
        assert torch.equal(weight_storage.view(torch.uint8), saved_weight)
    launch.assert_not_called()
    assert torch.equal(storage.view(torch.uint8), saved_bytes)


@pytest.mark.parametrize("rows", [8, 16], ids=["single-slice", "two-slices"])
@pytest.mark.parametrize("normalizes", [False, True], ids=["add", "rmsnorm"])
def test_sliced_reduction_rejects_full_shape_mismatch_before_slice_zero(rows, normalizes):
    operation = Mock()
    reduction = decoder.SlicedReduction(rows, lambda length, suffix: operation, normalizes=normalizes)
    source = torch.ones((rows + 1, 64), dtype=torch.bfloat16)
    residual = torch.zeros_like(source)
    for src, dest in ((source, residual), (source[:rows], residual), (source[:rows], residual[:rows, :32]),
                      (source[:rows, None], residual[:rows]), (source[:rows], residual[:rows, None])):
        with pytest.raises(ValueError, match="matching.*rows"):
            reduction(src, dest)
    operation.assert_not_called()
    assert not residual.count_nonzero()


@pytest.mark.parametrize("normalizes", [False, True], ids=["add", "rmsnorm"])
def test_sliced_reduction_protects_bound_addend_of_later_slice(monkeypatch, normalizes):
    runtime = _cpu_collective_runtime(monkeypatch)
    common = dict(runtime=runtime, session=Mock(spec=RecordedPreparationSession), coordinator=None)
    source = torch.ones((9, 64), dtype=torch.bfloat16)
    residual = torch.arange(source.numel(), dtype=source.dtype).view_as(source)
    addend = residual[:4]
    output, weight = torch.empty_like(source), torch.ones(64, dtype=source.dtype)

    def prepare(length, suffix):
        dest = residual[:5] if length == 5 else residual[5:]
        options = dict(input_addend=addend if length == 4 else None, name=f"reduce{suffix}", **common)
        if normalizes:
            return PreparedAllReduceRMSNorm(source[:length], dest, weight, output[:length], eps=1e-5, **options)
        return PreparedAllReduceAdd(source[:length], dest, **options)

    reduction = decoder.SlicedReduction(9, prepare, normalizes=normalizes)
    saved_residual, saved_addend = residual.clone(), addend.clone()
    with pytest.raises(ValueError, match="disjoint"):
        reduction(source, residual)
    runtime.all_reduce_fused_add.assert_not_called()
    runtime.all_reduce_fused_add_rms_norm.assert_not_called()
    assert torch.equal(residual, saved_residual) and torch.equal(addend, saved_addend)


@pytest.mark.parametrize("normalizes", [False, True], ids=["add", "rmsnorm"])
@pytest.mark.parametrize("operand", ["input_addend", "residual_slice", "addend_shape", "addend_dtype"])
@pytest.mark.parametrize("backend", [None, "inductor"], ids=["eager", "inductor"])
def test_sliced_reduction_preflights_later_slice(monkeypatch, normalizes, operand, backend):
    runtime = _cpu_collective_runtime(monkeypatch)
    common = dict(runtime=runtime, session=Mock(spec=RecordedPreparationSession), coordinator=None)
    width = 4 if operand == "residual_slice" else 64
    source = torch.ones((9, width), dtype=torch.float32)
    residual = torch.zeros_like(source, dtype=torch.bfloat16)
    output, weight = torch.empty_like(source), torch.ones(width)
    addend = torch.zeros_like(source[:4])

    def prepare(length, suffix):
        options = dict(input_addend=addend if length == 4 else None, name=f"reduce{suffix}", **common)
        if normalizes:
            return PreparedAllReduceRMSNorm(source[:length], residual[:length], weight, output[:length],
                                            eps=1e-5, **options)
        return PreparedAllReduceAdd(source[:length], residual[:length], **options)

    reduction = decoder.SlicedReduction(9, prepare, normalizes=normalizes)
    if operand == "input_addend":
        addend.set_(torch.zeros(addend.numel() + 1)[1:].view_as(addend))
    elif operand == "addend_shape":
        addend.set_(addend.view(1, -1))
    elif operand == "addend_dtype":
        reduction.operations[4].input_addend = addend.bfloat16()
    else:
        assert residual[5:].data_ptr() % 16 == 8
    if backend:
        torch.compiler.reset()
    run = torch.compile(reduction.__call__, backend=backend, fullgraph=True) if backend else reduction
    with pytest.raises(ValueError, match="16-byte-aligned|input addend requires shape"):
        run(source, residual)
    runtime.all_reduce_fused_add.assert_not_called()
    runtime.all_reduce_fused_add_rms_norm.assert_not_called()
    assert not residual.count_nonzero()


def test_all_reduce_add_fits_residual_operands_only():
    runtime = _FakeOneshotRuntime()
    source = torch.empty((4, 6144), dtype=torch.bfloat16)
    residual, addend = torch.empty_like(source), torch.empty_like(source)
    assert PreparedAllReduceAdd.fits(runtime, source, residual, input_addend=addend)
    norm_options = {"round_before_weight": True, "reduction_order": "shard_owner", "trigger_dependents": True}
    for option, value in norm_options.items():
        with pytest.raises(TypeError, match=option):
            PreparedAllReduceAdd.fits(runtime, source, **{option: value})


def test_all_reduce_rmsnorm_semantics_guard_matches_installed_b12x_and_rejects_missing(monkeypatch):
    runtime = _FakeOneshotRuntime()
    source = torch.empty((4, 6144), dtype=torch.bfloat16)
    expected = {"round_before_weight", "reduction_order", "trigger_dependents"}.issubset(
        inspect.signature(_oneshot_preparation._fused_semantics).parameters
    )
    assert PreparedAllReduceRMSNorm.fits(runtime, source) is True
    assert (
        PreparedAllReduceRMSNorm.fits(
            runtime,
            source,
            round_before_weight=True,
            reduction_order="shard_owner",
            trigger_dependents=True,
        )
        is expected
    )

    monkeypatch.setattr(_oneshot_preparation, "_fused_semantics", lambda dtype, *, reduction_dtype=None: None)
    assert PreparedAllReduceRMSNorm.fits(runtime, source) is True
    assert (
        PreparedAllReduceRMSNorm.fits(
            runtime,
            source,
            round_before_weight=True,
            reduction_order="shard_owner",
            trigger_dependents=False,
        )
        is False
    )


class _FakeCudaTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, shape, dtype=torch.bfloat16, aligned=True):
        rows, cols = shape
        offset = 0 if aligned else 1
        storage = torch.empty(rows * cols + offset, dtype=dtype)
        return storage[offset:].view(shape).as_subclass(cls)

    @property
    def device(self):
        return torch.device("cuda", 0)


def test_weight_first_projection_guard_rejects_missing_module_and_invalid_shapes(monkeypatch):
    cpu_src = torch.empty((4, 6144), dtype=torch.bfloat16)
    cpu_first = torch.empty((256, 6144), dtype=torch.bfloat16)
    cpu_second = torch.empty((512, 6144), dtype=torch.bfloat16)
    assert PreparedWeightFirstProjection.fits(cpu_src, cpu_first, cpu_second) is False
    src = _FakeCudaTensor((16, 6144))
    first = _FakeCudaTensor((256, 6144))
    second = _FakeCudaTensor((512, 6144))
    has_module = hasattr(gemm, "weight_first_projection")
    assert PreparedWeightFirstProjection.fits(src, first, second) is has_module
    assert PreparedWeightFirstProjection.fits(_FakeCudaTensor((17, 6144)), first, second) is False
    assert PreparedWeightFirstProjection.fits(_FakeCudaTensor((4, 128)), _FakeCudaTensor((256, 128)), _FakeCudaTensor((512, 128))) is False
    assert PreparedWeightFirstProjection.fits(_FakeCudaTensor((4, 6144), aligned=False), first, second) is False

    monkeypatch.setattr(weight_first_projection, "gemm", SimpleNamespace())
    assert PreparedWeightFirstProjection.fits(src, first, second) is False
    with pytest.raises(RuntimeError, match="b12x.gemm.weight_first_projection"):
        PreparedWeightFirstProjection(src, first, second, session=None, name="input-projections")


@pytest.mark.parametrize("index", range(3), ids=["source", "first", "second"])
def test_weight_first_projection_rejects_lazy_views_before_planning(monkeypatch, index):
    kernel = Mock()
    monkeypatch.setattr(weight_first_projection, "gemm", SimpleNamespace(weight_first_projection=kernel))
    matrices = [_FakeCudaTensor((rows, 256)) for rows in (4, 8, 16)]
    assert PreparedWeightFirstProjection.fits(*matrices)
    for invalid in (torch._neg_view(matrices[index]), _FakeCudaTensor(matrices[index].shape, torch.complex64).conj()):
        operands = matrices.copy()
        operands[index] = invalid
        assert not PreparedWeightFirstProjection.fits(*operands)
        with pytest.raises(ValueError, match="negative and conjugate"):
            PreparedWeightFirstProjection(*operands, session=None, name="input-projections")
    kernel.plan.assert_not_called()


def test_weight_first_projection_validates_fake_cuda_matrices_before_planning(monkeypatch):
    kernel = Mock()
    monkeypatch.setattr(weight_first_projection, "gemm", SimpleNamespace(weight_first_projection=kernel))
    with FakeTensorMode():
        src, first, second = (torch.empty((rows, 256), device="cuda:0", dtype=torch.bfloat16)
                              for rows in (4, 8, 16))
        assert PreparedWeightFirstProjection.fits(src, first, second)
        wrong_width = first[:, :128].contiguous()
        allocate = Mock(side_effect=AssertionError("allocated counters for invalid projection operands"))
        monkeypatch.setattr(torch, "zeros", allocate)
        for source, weight in ((src.float(), wrong_width), (src.float(), first), (src, wrong_width)):
            assert not PreparedWeightFirstProjection.fits(source, weight, second)
            with pytest.raises(ValueError, match="BF16 matrices"):
                PreparedWeightFirstProjection(source, weight, second, session=None, name="input-projections")
    kernel.plan.assert_not_called()
    allocate.assert_not_called()


def _prepare_routed_layer(monkeypatch, use_weight_first, *, post_norm=None, next_norm=None, rows=4, mode="decode",
                          fuse_reductions=True, buffers=None, single_rank=False):
    hidden, experts, local = decoder.HIDDEN, 256, 256
    if buffers is None:
        buffers = decoder.ExampleBuffers(torch.device("cpu"))
    weights = decoder.MoEWeights(
        router=buffers("router", experts, hidden), correction=buffers("bias", experts, dtype=torch.float32),
        experts=SimpleNamespace(num_experts=experts, hidden_size=hidden, intermediate_size=local),
        shared=MLPWeights(buffers("gate_up", 2 * local, hidden), buffers("down", hidden, local)))
    if post_norm is None:
        post_norm = buffers("post_attention_layernorm", hidden)
    if next_norm is None:
        next_norm = buffers("next_layernorm", hidden)
    config = SimpleNamespace(raw={"n_routed_experts": experts, "num_experts_per_tok": 8}, routed_scale=1.,
                             selects=lambda index: False, norm_eps=1e-5, qk_head_dim=256)
    pool = SimpleNamespace(latent=lambda index: None, index=lambda index: None)
    session = Mock(spec=RecordedPreparationSession)
    monkeypatch.setattr(decoder, "PreparedAttention", Mock())
    monkeypatch.setattr(decoder, "PreparedRoutedExperts", Mock())
    runtime = None if single_rank else _cpu_collective_runtime(monkeypatch)
    monkeypatch.setattr(_oneshot_preparation, "_fused_semantics",
                        lambda *, round_before_weight, reduction_order, trigger_dependents: None)
    if not hasattr(gemm, "weight_first_projection"):
        kernel = Mock()
        kernel.Query.return_value.counter_shape = (16,)
        kernel.plan.return_value.request.side_effect = lambda **fields: SimpleNamespace(**fields)
        monkeypatch.setattr(gemm, "weight_first_projection", kernel, raising=False)
    operands_fit = weight_first_projection._operands_fit
    monkeypatch.setattr(weight_first_projection, "_operands_fit",
                        lambda *args: use_weight_first and operands_fit(*(t.as_subclass(_FakeCudaTensor) for t in args)))

    layer = decoder.PreparedLayer(config, 3, decoder.LayerWeights({}, weights, {"post_attention_layernorm": post_norm}),
        pool, None, None, rows=rows, heads=8, mode=mode, runtime=runtime, coordinator=None, session=session,
        name="layer3", workspace=None, buffers=buffers, fuse_reductions=fuse_reductions, next_norm=next_norm)
    return layer, session, buffers("source", rows, hidden)


@pytest.mark.parametrize("mode,fuse_reductions,ineligible", [
    ("prefill", True, None), ("decode", False, None), ("decode", True, "post_norm"), ("decode", True, "next_norm"),
    ("decode", True, "single_rank"),
])
def test_layer_allocates_no_fused_residual_for_unfused_reductions(monkeypatch, mode, fuse_reductions, ineligible):
    buffers = Mock(wraps=decoder.ExampleBuffers(torch.device("cpu")))
    options = {}
    if ineligible in ("post_norm", "next_norm"):
        options[ineligible] = torch.ones(2 * decoder.HIDDEN, dtype=torch.bfloat16)[::2]
    layer, _, _ = _prepare_routed_layer(monkeypatch, False, rows=17, mode=mode,
                                        fuse_reductions=fuse_reductions, buffers=buffers,
                                        single_rank=ineligible == "single_rank", **options)
    roles = {call.args[0] for call in buffers.call_args_list}
    assert not layer.fused
    assert "layer.sum" in roles and "layer.residual" not in roles


def test_layer_rechecks_allocated_fused_residual(monkeypatch):
    examples = decoder.ExampleBuffers(torch.device("cpu"))

    def buffers(role, *shape, **kwargs):
        return examples("layer.part" if role == "layer.residual" else role, *shape, **kwargs)

    layer, _, _ = _prepare_routed_layer(monkeypatch, True, buffers=buffers)
    assert not layer.fused and layer.weight_first is None
    assert isinstance(layer.attention_reduce, decoder.PreparedAllReduce)


@pytest.mark.parametrize("use_weight_first", [False, True])
def test_layer_declares_only_consumed_input_projections(monkeypatch, use_weight_first):
    layer, session, source = _prepare_routed_layer(monkeypatch, use_weight_first)
    requests = [request.name for call in session.declare.call_args_list for request in call.args[0]]
    expected = ["layer3.moe.route_topk", "layer3.moe.shared.down", "layer3.moe.shared.swiglu"]
    expected += ["layer3.attention_reduce_norm", "layer3.mlp_reduce_norm"]
    if use_weight_first:
        expected.append("layer3.moe.input_projections")
        assert isinstance(layer.weight_first, PreparedWeightFirstProjection)
        assert layer.mlp.router_projection is None and layer.mlp.shared.up_projection is None
        with pytest.raises(RuntimeError, match="router_logits"):
            layer.mlp(source)
        with pytest.raises(RuntimeError, match="from_gate_up"):
            layer.mlp.shared(source)
    else:
        assert layer.weight_first is None
        expected += ["layer3.moe.router", "layer3.moe.shared.gate_up"]
    assert sorted(requests) == sorted(expected)
    layer.functional(session=session)


@pytest.mark.parametrize("operand", ["post_norm", "next_norm"])
def test_layer_preserves_standalone_projections_for_misaligned_norm(monkeypatch, operand):
    weight = torch.ones(decoder.HIDDEN + 1, dtype=torch.bfloat16)[1:]
    assert weight.is_contiguous() and weight.data_ptr() % 16 == 2
    layer, _, _ = _prepare_routed_layer(monkeypatch, use_weight_first=True, **{operand: weight})
    assert not layer.fused
    assert layer.weight_first is None
    assert layer.mlp.router_projection is not None and layer.mlp.shared.up_projection is not None


def test_unfused_rmsnorm_reads_packed_gains():
    subprocess.run([sys.executable, __file__], check=True, timeout=90,
                   env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""))


def _check_unfused_rmsnorm():
    from flashinfer.triton import norm

    strided = torch.zeros(2 * decoder.HIDDEN, dtype=torch.bfloat16)[::2].fill_(1)
    negative = torch._neg_view(torch.ones(decoder.HIDDEN, dtype=torch.bfloat16))
    with pytest.MonkeyPatch.context() as monkeypatch:
        kernel = Mock(wraps=norm.rms_norm)
        monkeypatch.setattr(norm, "rms_norm", kernel)
        for gain, sign in ((strided, 1), (negative, -1)):
            layer, _, hidden = _prepare_routed_layer(monkeypatch, True, post_norm=gain)
            assert not layer.fused
            packed = layer._unfused_norms["post_attention_layernorm"]
            assert packed.is_contiguous() and not packed.is_neg()
            hidden.fill_(32)
            hidden[:, ::2] = -32
            expected = hidden.sign() * sign
            for _ in range(2):
                normalized = layer._normalized(hidden, "post_attention_layernorm")
                torch.testing.assert_close(normalized, expected, rtol=0, atol=0)
                assert kernel.call_args.args[1] is packed
            torch.testing.assert_close(decoder._normalize(hidden, gain, layer.eps), expected, rtol=0, atol=0)


def test_layer_mlp_part_uses_weight_first_input_projections(monkeypatch):
    layer, _, hidden = _prepare_routed_layer(monkeypatch, use_weight_first=True)
    normalized = torch.ones_like(hidden)
    router_logits = torch.empty((hidden.shape[0], 256), dtype=torch.float32)
    shared_gate_up = torch.empty((hidden.shape[0], 512), dtype=torch.bfloat16)
    layer._normalized = Mock(return_value=normalized)
    layer.weight_first = Mock(return_value=(router_logits, shared_gate_up))
    layer.mlp.routing = Mock()
    layer.mlp.experts.return_value = torch.full_like(hidden, 2)
    layer.mlp.shared.from_gate_up = Mock(return_value=torch.full_like(hidden, 3))

    update = layer.mlp_part(hidden)
    layer._normalized.assert_called_once_with(hidden, "post_attention_layernorm")
    layer.weight_first.assert_called_once_with(normalized)
    layer.mlp.routing.assert_called_once_with(router_logits)
    layer.mlp.shared.from_gate_up.assert_called_once_with(shared_gate_up)
    torch.testing.assert_close(update, torch.full_like(hidden, 5), rtol=0, atol=0)


if __name__ == "__main__":
    _check_unfused_rmsnorm()
