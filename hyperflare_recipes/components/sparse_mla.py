# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared paged latent-cache writes and sparse attention with shared scratch."""

import inspect
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass
from heapq import heappop, heappush
from itertools import count, groupby
from math import gcd
from typing import NamedTuple

import torch
from b12x.attention import sparse_mla
from b12x.attention._shared.mla.traits import is_glm_model_type
from b12x.preparation import PreparedCall, plan_from_handle
from torch._dynamo.exc import Unsupported
from torch._subclasses.fake_tensor import is_fake
from torch.utils._pytree import tree_leaves

from ignition.preparation.scratch import planned_scratch, prime_owners
from ignition.preparation.tuning import declare, register_finalizer

_SUPPORTS_BOUND_OUT = "out" in inspect.signature(sparse_mla.run).parameters
_FIXED_HANDLES = count(1)


class _FixedBinding(NamedTuple):
    """Record the caller's tensor states and the operands as presented by the compiled graph.

    StorageBackend can retain byte regions from an earlier call after the caller resizes its storage.
    The weak owner reference lets the guard check both sets of live addresses before launch.
    """

    owner: weakref.ReferenceType
    tensor_states: tuple
    graph_states: tuple

    def matches_owner(self):
        owner = self.owner()
        if owner is None:
            return False
        runtime = getattr(owner.binding, "runtime", None)
        return self.tensor_states == owner._fixed_tensor_states(owner.inputs, owner._fixed_scratch, runtime)


_FIXED_BINDINGS: dict[int, _FixedBinding] = {}


def _strided_byte_runs(tensor):
    """Describe a contiguous byte run and each axis that repeats the inner block."""
    itemsize = tensor.element_size()
    run_bytes = span_bytes = itemsize
    repeats = []
    axes = sorted((stride, size) for stride, size in zip(tensor.stride(), tensor.shape) if stride and size > 1)
    for stride, group in groupby(axes, key=lambda axis: axis[0]):
        # Equal-stride indices contribute their sum, which takes every value up to the sum of their maxima.
        size = 1 + sum(length - 1 for _, length in group)
        step = stride * itemsize
        extent = (size - 1) * step
        if step <= run_bytes:
            run_bytes += extent
        else:
            repeats.append((step, size, span_bytes))
        span_bytes += extent
    return run_bytes, repeats


def _byte_runs_in_window(run_bytes, repeats, depth, base, lower, upper):
    """Yield occupied runs intersecting [lower, upper) in ascending address order."""
    if depth == 0:
        if base < upper and lower < base + run_bytes:
            yield base, base + run_bytes
        return
    step, size, inner_span = repeats[depth - 1]
    first = max(0, (lower - base - inner_span) // step + 1)
    stop = min(size, (upper - base + step - 1) // step)
    copies = range(base + first * step, base + stop * step, step)
    if step >= inner_span:
        for origin in copies:
            yield from _byte_runs_in_window(run_bytes, repeats, depth - 1, origin, lower, upper)
        return

    # A copy joins the merge only when it can supply the next address. At most
    # ceil(inner_span / step) copies of this axis have live iterators at once.
    pending = []
    next_origin = copies.start
    while next_origin < copies.stop or pending:
        if next_origin < copies.stop and (not pending or next_origin <= pending[0][0]):
            origin = next_origin
            next_origin += step
            runs = _byte_runs_in_window(run_bytes, repeats, depth - 1, origin, lower, upper)
        else:
            lo, hi, origin, runs = heappop(pending)
            yield lo, hi
        interval = next(runs, None)
        if interval is not None:
            heappush(pending, (*interval, origin, runs))


def _storage_end(tensor):
    last = sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))
    return tensor.data_ptr() + (last + 1) * tensor.element_size()


def _occupied_byte_intervals(tensor, lower=0, upper=None, *, runs=None):
    """Yield merged occupied byte intervals intersecting the address window."""
    if not tensor.numel():
        return
    if upper is None:
        upper = _storage_end(tensor)
    run_bytes, repeats = _strided_byte_runs(tensor) if runs is None else runs
    intervals = _byte_runs_in_window(run_bytes, repeats, len(repeats), tensor.data_ptr(), lower, upper)
    first = next(intervals, None)
    if first is None:
        return
    start, end = first
    for lo, hi in intervals:
        if lo > end:
            yield start, end
            start = lo
        end = max(end, hi)
    yield start, end


def _intervals_overlap(left, right):
    left_run, right_run = next(left, None), next(right, None)
    while left_run is not None and right_run is not None:
        if left_run[1] <= right_run[0]:
            left_run = next(left, None)
        elif right_run[1] <= left_run[0]:
            right_run = next(right, None)
        else:
            return True
    return False


def _has_internal_overlap(tensor):
    """Return whether distinct elements of a destination share storage."""
    if tensor.numel() <= 1 or tensor.is_contiguous():
        return False
    size_by_stride = {}
    for size, stride in zip(tensor.shape, tensor.stride()):
        if size > 1:
            if stride == 0 or stride in size_by_stride:
                return True
            size_by_stride[stride] = size
    span = elements = 1
    for stride, size in sorted(size_by_stride.items()):
        span += (size - 1) * stride
        elements *= size
        # Each prefix needs a distinct storage slot for every element.
        if span < elements:
            return True
    run_bytes, repeats = _strided_byte_runs(tensor)
    spacing = 0
    for depth, (step, size, inner_span) in enumerate(repeats):
        # Every pair of copies at the same separation has the same intersection.
        for shift in range(step, min(size * step, inner_span), step):
            # Inner run starts lie on multiples of the GCD of their strides.
            if spacing and run_bytes <= shift % spacing <= spacing - run_bytes:
                continue
            left = _byte_runs_in_window(run_bytes, repeats, depth, 0, shift, inner_span)
            right = _byte_runs_in_window(run_bytes, repeats, depth, shift, shift, inner_span)
            if _intervals_overlap(left, right):
                return True
        spacing = gcd(spacing, step)
    return False


def _storage_spans_overlap(left, right):
    """Return whether the tensors occupy any of the same bytes."""
    if left.device != right.device or left.numel() == 0 or right.numel() == 0:
        return False
    # PyTorch strides are nonnegative, so only the earlier view can end before the other starts.
    if left.data_ptr() > right.data_ptr():
        left, right = right, left
    lower = right.data_ptr()
    distance = lower - left.data_ptr()
    if left.is_contiguous():
        return distance < left.nbytes
    end = _storage_end(left)
    if lower >= end:
        return False
    if distance < left.element_size():
        return True

    left_runs, right_runs = _strided_byte_runs(left), _strided_byte_runs(right)
    left_width, left_repeats = left_runs
    right_width, right_repeats = right_runs
    spacing = gcd(*(step for repeats in (left_repeats, right_repeats) for step, _, _ in repeats))
    # Each tensor's run starts have one residue modulo the common stride divisor.
    if spacing >= left_width + right_width and left_width <= distance % spacing <= spacing - right_width:
        return False
    upper = min(end, _storage_end(right))
    return _intervals_overlap(_occupied_byte_intervals(left, lower, upper, runs=left_runs),
                              _occupied_byte_intervals(right, lower, upper, runs=right_runs))


def _overlaps_buffers(output, buffers):
    if isinstance(buffers, torch.Tensor):
        return _storage_spans_overlap(output, buffers)
    if isinstance(buffers, Mapping):
        buffers = buffers.values()
    elif not isinstance(buffers, Sequence) or isinstance(buffers, (str, bytes, bytearray)):
        return False
    return any(_overlaps_buffers(output, buffer) for buffer in buffers)


def _check_scratch(scratch, inputs, *declared_buffers):
    live_inputs = (*inputs.values(), *declared_buffers)
    if any(buffer is not None and _overlaps_buffers(buffer, scratch) for buffer in live_inputs):
        raise ValueError("sparse MLA scratch must be disjoint from all live inputs")


class _InvalidSparseMLA(Unsupported, ValueError):
    """Propagate an invalid sparse MLA operand through Dynamo's FakeTensor trace."""


def _validate_alignment(tensor, role, alignment):
    if tensor.is_neg() or tensor.is_conj():
        error = _InvalidSparseMLA if is_fake(tensor) else ValueError
        raise error(f"sparse MLA {role} requires clear negative and conjugate view bits")
    if not (is_fake(tensor) or tensor.is_meta) and tensor.data_ptr() % alignment:
        raise ValueError(f"sparse MLA {role} requires a {alignment}-byte-aligned base address")


@torch.compiler.allow_in_graph
def _validate_query(query, mode="decode"):
    if not isinstance(query, torch.Tensor):
        raise ValueError("sparse MLA query must be a tensor")
    error = _InvalidSparseMLA if is_fake(query) else ValueError
    if query.ndim != 3 or not query.is_contiguous():
        raise error("sparse MLA query requires a contiguous rank-3 tensor")
    _validate_alignment(query, "query", 16)
    if mode == "decode" and (query.stride(0) * query.element_size() % 16
                             or query.stride(1) * query.element_size() % 16 or query.stride(2) != 1):
        raise error("sparse MLA decode query requires packed values and 16-byte-aligned row and head strides")


@torch.compiler.allow_in_graph
def _validate_scratch(scratch):
    for tensor in tree_leaves(scratch):
        if isinstance(tensor, torch.Tensor):
            _validate_alignment(tensor, "scratch", 16)


def _retained_tensors(value, path=(), ancestors=frozenset()):
    """Yield tensor fields of a binding, including views nested in scratch containers."""
    if isinstance(value, torch.Tensor):
        yield path, value
        return
    if id(value) in ancestors:
        return
    if isinstance(value, Mapping):
        members = value.items()
    elif isinstance(value, tuple) and hasattr(value, "_fields"):
        members = zip(value._fields, value)
    elif isinstance(value, (tuple, list)):
        members = enumerate(value)
    elif hasattr(value, "__dict__") and not isinstance(value, type):
        members = ((key, item) for key, item in vars(value).items() if not key.startswith("_"))
    elif is_dataclass(value) and not isinstance(value, type):
        members = ((field.name, getattr(value, field.name)) for field in fields(value))
    else:
        return
    ancestors = ancestors | {id(value)}
    for name, child in members:
        yield from _retained_tensors(child, (*path, name), ancestors)


def _runtime_buffers(runtime, mode):
    inputs, scratch = [], []
    for path, tensor in _retained_tensors(runtime):
        if path[:1] == ("scratch",):
            scalar = path[-1] in ("kv_chunk_size_ptr", "num_chunks_ptr", "sm_scale_tensor") and tensor.numel() == 1
            _validate_alignment(tensor, "scratch", tensor.element_size() if scalar else 16)
            scratch.append(tensor)
        else:
            if path == ("q",):
                _validate_query(tensor, mode)
            inputs.append(tensor)
    return inputs, scratch


def _validate_kv_cache(cache, caps):
    if not isinstance(cache, torch.Tensor):
        raise ValueError("sparse MLA KV cache must be a tensor")
    model_type = getattr(caps, "model_type", None)
    flat_contiguous = model_type is not None and is_glm_model_type(model_type)
    _validate_kv_cache_layout(cache, caps.page_size, caps.cache_record_bytes, caps.kv_dtype, caps.device,
                              flat_contiguous)


def _tensor_state(tensor):
    if tensor is None:
        return None
    address = storage_bytes = None
    if not (tensor.is_meta or is_fake(tensor)):
        storage = tensor.untyped_storage()
        storage_bytes = storage.nbytes()
        if tensor.numel() and (not storage_bytes or _storage_end(tensor) > storage.data_ptr() + storage_bytes):
            raise ValueError("fixed sparse MLA tensor extends beyond its storage")
        address = tensor.data_ptr()
    return (address, storage_bytes, tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype, tensor.device,
            tensor.is_neg(), tensor.is_conj())


def _allocation_view(tensor, nbytes):
    # Mark the whole allocation as an operand so StorageBackend preserves its byte extent.
    if nbytes % tensor.element_size() == 0:
        return tensor.as_strided((nbytes // tensor.element_size(),), (1,), 0)
    if tensor.is_neg():
        tensor = torch._neg_view(tensor)
    if tensor.is_conj():
        tensor = tensor.conj()
    return tensor.as_strided((0,), (1,), 0).view(torch.uint8).as_strided((nbytes,), (1,), 0)


def _fixed_graph_views(operands, extents):
    # Compilers may choose any stride for a singleton dimension. matches_owner checks its declared stride.
    logical = [None if t is None else t.squeeze() for t in operands]
    return logical + [_allocation_view(operands[i], nbytes) for i, nbytes in extents]


@torch.compiler.allow_in_graph
def _check_fixed_graph(operands, extents, handle):
    # The eager Dynamo backend calls this function on real tensors. Check their storage before forming views.
    if not any(t is not None and (t.is_meta or is_fake(t)) for t in operands):
        bound = _FIXED_BINDINGS.get(handle)
        if bound is None or not bound.matches_owner():
            raise ValueError("fixed sparse MLA storage, layout or view bits changed after binding for compilation")
    _validate_sparse_mla_fixed(_fixed_graph_views(operands, extents), handle)


@torch.library.custom_op("flare::validate_sparse_mla_fixed", mutates_args=())
def _validate_sparse_mla_fixed(live: list[torch.Tensor | None], handle: int) -> None:
    bound = _FIXED_BINDINGS.get(handle)
    if (bound is None or len(live) != len(bound.graph_states) or not bound.matches_owner()
            or any(_tensor_state(t) != state for t, state in zip(live, bound.graph_states))):
        raise ValueError("fixed sparse MLA storage, layout or view bits changed after binding for compilation")


@_validate_sparse_mla_fixed.register_fake
def _fake_validate_sparse_mla_fixed(live, handle):
    pass


_validate_sparse_mla_fixed.register_effect(torch.library.EffectType.ORDERED)
torch.library.impl("flare::validate_sparse_mla_fixed", ("Negative", "Conjugate"), torch.library.fallthrough_kernel)


def _validate_kv_cache_address(cache):
    # Tracing has no concrete address. Functional kernels repeat this check when binding live tensors.
    if not (is_fake(cache) or cache.is_meta) and cache.data_ptr() % 16:
        raise ValueError("sparse MLA KV cache requires a 16-byte-aligned base address")


@torch.compiler.allow_in_graph
def _validate_kv_cache_layout(cache, page_size, record_bytes, dtype, device, flat_contiguous):
    # FakeTensor can inspect the view bits during compilation. Dynamo guards the corresponding dispatch keys.
    error = _InvalidSparseMLA if is_fake(cache) else ValueError
    if (cache.ndim != 3 or cache.shape[1] == 0 or cache.dtype != dtype or cache.device != device
            or cache.is_neg() or cache.is_conj()):
        raise error(f"sparse MLA KV cache requires a rank-3 tensor with positive record count per row in {dtype} "
                    f"on {device} with clear negative and conjugate bits")
    width = cache.shape[2] * cache.element_size()
    if record_bytes is not None and width != record_bytes:
        raise error("sparse MLA KV cache requires packed records of the planned width")
    _validate_kv_cache_address(cache)
    # Only GLM kernels address contiguous storage as a flat sequence of records.
    if flat_contiguous and cache.is_contiguous():
        page_stride = page_size * width
        multiple_pages = cache.shape[0] * cache.shape[1] > page_size
    else:
        page_stride = cache.stride(0) * cache.element_size()
        multiple_pages = cache.shape[0] > 1
        if (cache.shape[1] != page_size or cache.stride(2) != 1 or cache.stride(1) != cache.shape[2]
                or page_stride < page_size * width):
            raise error(f"sparse MLA KV cache requires {page_size} packed records per non-overlapping physical page")
    if multiple_pages and page_stride % 16:
        raise error("sparse MLA KV cache requires a 16-byte-aligned page stride")


def _supports_output_layout(output, caps):
    expected_head_major = (caps.v_head_dim, caps.max_q_rows * caps.v_head_dim, 1)
    return (_SUPPORTS_BOUND_OUT and caps.mode == "decode" and not caps.return_lse
            and not output.is_neg() and not output.is_conj()
            and (output.is_contiguous() or (caps.head_major_output and output.stride() == expected_head_major)))


def _can_bind_output(output, caps, inputs, scratch=()):
    return (_supports_output_layout(output, caps) and output.data_ptr() % 16 == 0
            and not _overlaps_buffers(output, (inputs, scratch)))


def _result_copy_target(destination, result, *, unread_result=None):
    if ((not destination.is_set_to(result) and _storage_spans_overlap(destination, result))
            or (unread_result is not None and _storage_spans_overlap(destination, unread_result))):
        return destination.new_empty(destination.shape)
    return destination


def _validate_destinations(query, caps, output, lse):
    if (output.shape != (*query.shape[:2], caps.v_head_dim)
            or output.dtype != torch.bfloat16 or output.device != query.device):
        raise ValueError("sparse MLA output requires BF16 [rows,heads,value_dim] on the query device")
    if bool(lse is not None) != caps.return_lse:
        raise ValueError("sparse MLA LSE output must match the plan's return_lse setting")
    if lse is not None and (lse.shape != query.shape[:2] or lse.dtype != torch.float32 or lse.device != query.device):
        raise ValueError("sparse MLA LSE output requires FP32 [rows,heads] on the query device")
    if _has_internal_overlap(output):
        raise ValueError("sparse MLA output has internal overlap")
    if lse is not None and _has_internal_overlap(lse):
        raise ValueError("sparse MLA LSE has internal overlap")


def _bind_attention(query, cache, selected, lengths, selected_lengths, sink, scratch, handle):
    plan = plan_from_handle(handle)
    _validate_query(query, plan.query.mode)
    _validate_scratch(scratch)
    _validate_kv_cache_address(cache)
    binding = sparse_mla.bind(plan, scratch=scratch, q=query, kv_cache=cache,
        selected_indices=selected, cache_lengths=lengths, selected_lengths=selected_lengths, attention_sink=sink)
    _runtime_buffers(getattr(binding, "runtime", None), plan.query.mode)
    return binding


@torch.library.custom_op("flare::sparse_mla", mutates_args=("output", "lse", "scratch"))
def _attend(query: torch.Tensor, cache: torch.Tensor, selected: torch.Tensor,
            lengths: torch.Tensor, selected_lengths: torch.Tensor, sink: torch.Tensor | None,
            output: torch.Tensor, lse: torch.Tensor | None, scratch: torch.Tensor,
            handle: int, direct_output: bool = False) -> None:
    binding = _bind_attention(query, cache, selected, lengths, selected_lengths, sink, scratch, handle)
    if direct_output:
        sparse_mla.run(binding, out=output)
        return
    result = sparse_mla.run(binding)
    if isinstance(result, tuple):
        output.copy_(result[0])
        if lse is not None:
            lse.copy_(result[1])
    else:
        output.copy_(result)


@_attend.register_fake
def _fake_attend(query, cache, selected, lengths, selected_lengths, sink, output, lse, scratch,
                 handle, direct_output=False):
    _validate_query(query, mode=None)
    _validate_scratch(scratch)


@torch.library.custom_op("flare::sparse_mla_expand", mutates_args=("expanded", "scratch"))
def _attend_and_expand(query: torch.Tensor, cache: torch.Tensor, selected: torch.Tensor,
                       lengths: torch.Tensor, selected_lengths: torch.Tensor,
                       sink: torch.Tensor | None, expand_weight: torch.Tensor,
                       expanded: torch.Tensor, scratch: torch.Tensor, handle: int) -> None:
    binding = _bind_attention(query, cache, selected, lengths, selected_lengths, sink, scratch, handle)
    result = sparse_mla.run(binding)
    attended = result[0] if isinstance(result, tuple) else result
    torch.bmm(attended.transpose(0, 1), expand_weight, out=expanded.transpose(0, 1))


@_attend_and_expand.register_fake
def _fake_attend_and_expand(query, cache, selected, lengths, selected_lengths, sink,
                            expand_weight, expanded, scratch, handle):
    _validate_query(query, mode=None)
    _validate_scratch(scratch)


for _op in ("flare::sparse_mla", "flare::sparse_mla_expand"):
    torch.library.impl(_op, ("Negative", "Conjugate"), torch.library.fallthrough_kernel)


class PreparedLatentCacheWriter:
    """Write GLM_NEXT latent records into fixed paged storage.

    Source, slots, and cache remain live graph inputs at their captured addresses.
    Preparation invokes the writer; the bootstrap must restore cache contents
    before admitting requests. The b12x writer has a fixed configuration.
    """

    def __init__(self, source, cache, slots, *, session, name):
        self.source, self.cache, self.slots = source, cache, slots
        self.plan = sparse_mla.plan_cache_writer(source, cache, slots)
        declare(session, (self.plan.request(name=name,
            prepare_call=lambda state: PreparedCall(
                run=lambda: state.run(source, cache, slots), owners=(source, cache, slots))),))

    def functional(self, *, session):
        register_finalizer(session, self._release_examples)
        return self

    def _release_examples(self):
        self.source = self.slots = None

    def __call__(self, source=None, slots=None):
        sparse_mla.concat_and_cache_glm_next_mla(self.source if source is None else source, self.cache,
                                               self.slots if slots is None else slots, plan=self.plan)


class PreparedSparseMLA:
    """Attend to caller-selected physical records using planned scratch.

    Recipes supply b12x geometry, paged storage, and device selection metadata.
    Plans use b12x's fixed native configuration and participate in session
    preparation and scratch finalization. Decode can write directly into a
    compatible output disjoint from its inputs and bound scratch. Each value
    and LSE destination must have distinct storage for every element. Fixed
    destinations must also occupy separate bytes from each other, the bound KV
    cache, and the per-head attention sink. During priming and fixed execution,
    scratch must be disjoint from every input the invocation reads. Eager calls
    rebind changed buffers. Compiled fixed calls require the finalized bindings.
    """

    def __init__(self, query, cache, selected, cache_lengths, selected_lengths, output, *,
                 caps, session, name, workspace, attention_sink=None, lse=None):
        self.caps = caps
        _validate_query(query, caps.mode)
        if isinstance(workspace, torch.Tensor):
            _validate_scratch(workspace)
        _validate_kv_cache(cache, self.caps)
        _validate_destinations(query, caps, output, lse)
        self.output, self.lse = output, lse
        self.output_layout = None
        self._release_fixed_binding = None
        self.plan = sparse_mla.plan(caps)
        self.inputs = {"q": query, "kv_cache": cache, "selected_indices": selected,
            "cache_lengths": cache_lengths, "selected_lengths": selected_lengths, "attention_sink": attention_sink}
        self.direct_output = _can_bind_output(
            output, caps, self.inputs, scratch=workspace if isinstance(workspace, torch.Tensor) else ())

        def prepare(state):
            storage = planned_scratch(state.scratch_specs(), workspace)
            bind_inputs = dict(q=query, kv_cache=cache, selected_indices=selected,
                cache_seqlens_int32=cache_lengths, nsa_cache_seqlens_int32=selected_lengths)
            declared_buffers = (*bind_inputs.values(), attention_sink)

            def check_inputs(runtime=None):
                _validate_kv_cache(cache, self.caps)
                _validate_kv_cache(self.inputs["kv_cache"], self.caps)
                _validate_query(query, caps.mode)
                live_query = self.inputs.get("q", query)
                if live_query is not query:
                    _validate_query(live_query, caps.mode)
                _validate_scratch(storage)
                retained_inputs, retained_scratch = _runtime_buffers(runtime, caps.mode)
                scratch = (storage, retained_scratch)
                _check_scratch(scratch, self.inputs, *declared_buffers, *retained_inputs)
                return (self.inputs, declared_buffers, retained_inputs), scratch

            check_inputs()
            runtime = state.bind(scratch=storage, **bind_inputs)

            def run():
                inputs, scratch = check_inputs(runtime)
                run_inputs = dict(kv_cache=cache, attention_sink=attention_sink)
                if _can_bind_output(output, caps, inputs, scratch=scratch):
                    run_inputs["out"] = output
                return state.run(runtime, **run_inputs)

            return PreparedCall(run=run, owners=prime_owners(workspace, storage, runtime))

        declare(session, (self.plan.request(name=name, prepare_call=prepare),))

        def finalize(inputs=None):
            inputs = self.inputs if inputs is None else inputs
            _validate_kv_cache(inputs["kv_cache"], self.caps)
            if self.output is None:
                return
            _validate_query(inputs["q"], caps.mode)
            _validate_destinations(inputs["q"], caps, self.output, self.lse)
            scratch = planned_scratch(self.plan.scratch_specs(), workspace)
            _validate_scratch(scratch)
            binding = sparse_mla.bind(self.plan, scratch=scratch, **inputs)
            runtime = getattr(binding, "runtime", None)
            retained_inputs, retained_scratch = _runtime_buffers(runtime, caps.mode)
            if self.output_layout is not None:
                # Functional calls bind fresh destinations for these validated inputs.
                return
            scratch_buffers = (scratch, retained_scratch)
            _check_scratch(scratch_buffers, inputs, *retained_inputs)
            if _overlaps_buffers(inputs["kv_cache"], (self.output, self.lse)):
                raise ValueError("fixed sparse MLA output and LSE must be disjoint from the KV cache")
            sink = inputs["attention_sink"]
            if sink is not None and _overlaps_buffers(sink, (self.output, self.lse)):
                raise ValueError("fixed sparse MLA output and LSE must be disjoint from the attention sink")
            if self.lse is not None and _storage_spans_overlap(self.output, self.lse):
                raise ValueError("fixed sparse MLA output and LSE must have disjoint storage ranges")
            direct_output = _can_bind_output(self.output, caps, (inputs, retained_inputs), scratch=scratch_buffers)
            copy_target, lse_copy_target = self.output, self.lse
            if not direct_output:
                rows, heads, _ = self.output.shape
                views = binding.runtime.scratch
                values = views.output_buffer[:rows, :heads]
                copy_target = _result_copy_target(self.output, values)
                if self.lse is not None:
                    lse_copy_target = _result_copy_target(
                        self.lse, views.final_lse[:rows, :heads], unread_result=values)
            self._record_fixed_binding(inputs, scratch, runtime)
            self.binding, self.direct_output = binding, direct_output
            self._copy_target, self._lse_copy_target = copy_target, lse_copy_target

        self._finalize = finalize
        register_finalizer(session, finalize, workspace=workspace)

    def _fixed_tensor_states(self, inputs, storage, runtime):
        retained = (tensor for _, tensor in _retained_tensors(runtime))
        return tuple(_tensor_state(t) for t in (self.output, self.lse, *inputs.values(), *storage, *retained))

    def _record_fixed_binding(self, inputs, scratch, runtime):
        # b12x.run reconstructs its typed scratch views from shared_scratch inside the fixed graph.
        storage = tree_leaves(scratch)
        shared = getattr(getattr(runtime, "scratch", None), "shared_scratch", None)
        graph_scratch = (shared,) if isinstance(shared, torch.Tensor) else tuple(storage)
        live = (self.output, self.lse, *inputs.values(), *graph_scratch)
        extents = tuple((i, t.untyped_storage().nbytes()) for i, t in enumerate(live)
                        if t is not None and t.nbytes != t.untyped_storage().nbytes())
        snapshot = _FixedBinding(
            weakref.ref(self), self._fixed_tensor_states(inputs, storage, runtime),
            tuple(_tensor_state(t) for t in _fixed_graph_views(live, extents)))
        if self._release_fixed_binding is not None:
            self._release_fixed_binding()
        self._fixed_handle = next(_FIXED_HANDLES)
        _FIXED_BINDINGS[self._fixed_handle] = snapshot
        self._release_fixed_binding = weakref.finalize(self, _FIXED_BINDINGS.pop, self._fixed_handle, None)
        self._fixed_scratch, self._storage_extents, self._graph_scratch = storage, extents, graph_scratch

    def rebind_cache(self, cache):
        """Bind replacement storage with the plan's packed page layout before capture."""
        _validate_kv_cache(cache, self.caps)
        inputs = dict(self.inputs, kv_cache=cache)
        if self._finalize is not None:
            self._finalize(inputs)
        self.inputs = inputs

    def functional(self, *, session):
        self.output_layout = tuple(self.output.shape), tuple(self.output.stride()), self.output.dtype
        self.return_lse = self.lse is not None
        self.lse_layout = None if self.lse is None else (tuple(self.lse.shape), tuple(self.lse.stride()))
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        shape, stride, dtype = self.output_layout
        layout = torch.empty_strided(shape, stride, dtype=dtype, device="meta")
        # Each invocation allocates an aligned output disjoint from the inputs and scratch.
        self.direct_output = _supports_output_layout(layout, self.caps)
        self.scratch_layout = tuple((tuple(spec.shape), spec.dtype) for spec in self.plan.scratch_specs())
        self.inputs = {key: value for key, value in self.inputs.items() if key in ("kv_cache", "attention_sink")}
        self.output = self.lse = self._copy_target = self._lse_copy_target = None
        if self._release_fixed_binding is not None:
            self._release_fixed_binding()
        self._graph_scratch = self._fixed_scratch = None
        self.binding = self._finalize = None

    def _refresh_fixed_binding(self):
        live = [self.output, self.lse, *self.inputs.values(), *self._graph_scratch]
        if torch.compiler.is_compiling() or any(t is not None and (t.is_meta or is_fake(t)) for t in live):
            _check_fixed_graph(live, self._storage_extents, self._fixed_handle)
        elif not _FIXED_BINDINGS[self._fixed_handle].matches_owner():
            self._finalize(self.inputs)

    def __call__(self, query=None, selected=None, cache_lengths=None, selected_lengths=None, *, cache=None):
        active_cache = self.inputs["kv_cache"] if cache is None else cache
        _validate_kv_cache(active_cache, self.caps)
        if self.output is None:
            _validate_query(query, self.caps.mode)
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=query.device)
            if not self.direct_output:
                output.zero_()
            lse = torch.empty_strided(*self.lse_layout, dtype=torch.float32, device=query.device).zero_() if self.return_lse else None
            scratch, = (torch.empty(shape, dtype=dtype, device=query.device) for shape, dtype in self.scratch_layout)
            _validate_scratch(scratch)
            _attend(query, active_cache, selected, cache_lengths, selected_lengths, self.inputs["attention_sink"],
                    output, lse, scratch, self.plan.handle, self.direct_output)
            return (output, lse) if self.return_lse else output
        self._refresh_fixed_binding()
        if self.direct_output:
            return sparse_mla.run(self.binding, out=self.output)
        result = sparse_mla.run(self.binding)
        # The value destination can occupy the LSE result's scratch bytes.
        if self.lse is not None:
            self._lse_copy_target.copy_(result[1])
        self._copy_target.copy_(result[0] if isinstance(result, tuple) else result)
        if self._copy_target is not self.output:
            self.output.copy_(self._copy_target)
        if self._lse_copy_target is not self.lse:
            self.lse.copy_(self._lse_copy_target)
        return self.output

    def attend_and_expand(self, query, selected, cache_lengths, selected_lengths, expand_weight, *, cache=None):
        """Attend and immediately project V heads from scratch without zeroing or copying the latent output."""
        if self.output is not None or self.return_lse:
            raise RuntimeError("attend_and_expand requires functional sparse MLA without LSE")
        active_cache = self.inputs["kv_cache"] if cache is None else cache
        _validate_kv_cache(active_cache, self.caps)
        _validate_query(query, self.caps.mode)
        rows, heads, _ = self.output_layout[0]
        expanded = torch.empty((rows, heads, expand_weight.shape[2]), dtype=self.output_layout[2], device=query.device)
        scratch, = (torch.empty(shape, dtype=dtype, device=query.device) for shape, dtype in self.scratch_layout)
        _validate_scratch(scratch)
        _attend_and_expand(query, active_cache, selected, cache_lengths, selected_lengths,
                           self.inputs["attention_sink"], expand_weight, expanded, scratch, self.plan.handle)
        return expanded

    def attend_in_scratch(self):
        """Attend without copying out: the output (and LSE) alias arena scratch at fixed addresses.

        The caller must consume them before the next operator that uses the arena.
        """
        self._refresh_fixed_binding()
        result = sparse_mla.run(self.binding)
        if isinstance(result, tuple):
            return result if self.lse is not None else (result[0], None)
        return result, None
