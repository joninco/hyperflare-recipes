# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Graph inputs, continuation storage, page regions, and frontend syntax that Helios binds."""

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .attention import PAGE_RECORDS, PAGE_TOKENS
from .indexer import INDEX_RECORD_BYTES

# Media-delimiter tokens (154830..=154835) are rejected at prompt admission while
# lexical `<|image|>` and `<|video|>` tokens remain ordinary text tokens.
FRONTEND = c.frontend(
    tools=p.GLM_ARGUMENT_TAGS,
    assistant_marker="<|assistant|>",
    rejected_tokens=range(154830, 154836),
    message_end_markers=["<|user|>", "<|system|>", "<|observation|>"],
    prefix_boundary=c.prefix_boundary(
        ["system"],
        append_role="user",
        minimum_messages=0,
        required_start="[gMASK]<sop><|system|>",
        required_end="<|user|>",
    ),
)


def checkpoint_encoding(field: str, dtype: object, dims: tuple[int, ...]) -> c.CodecEncoding:
    """Select the lossless KV checkpoint encoding for GLM 5.3 page and state fields.

    Planar 64-record index-key regions (`*.indexer`) use `INDEX_132`. Latent
    regions (`*.latent`) store 656-byte `GLM_NSA` records and remain raw `BYTES`
    rather than `LATENT_528`.
    """
    shape = tuple(dims)
    if (
        str(dtype) == "torch.uint8"
        and field.endswith(".indexer")
        and (
            shape in ((PAGE_TOKENS * INDEX_RECORD_BYTES,), (2, PAGE_TOKENS * INDEX_RECORD_BYTES))
            or (len(shape) >= 2 and shape[-2:] == (PAGE_RECORDS, INDEX_RECORD_BYTES))
        )
    ):
        return c.CodecEncoding.INDEX_132
    return c.default_field_encoding(field, dtype, dims)


def prepare(signatures, buffers, pool, *, vocabulary, page_tokens=PAGE_TOKENS, draft_lag=None):
    inputs = {kind: c.text_inputs(kind) for kind in {s.kind for s in signatures.values()}}
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = None if draft_lag is None else dict(
        state=c.state_view("state_pool", pool.layout.row_bytes, offset=consumed.offset, nbytes=consumed.nbytes),
        lag_tokens=draft_lag,
    )
    pending = c.state_view("request_pending_token", 8)
    regions = [
        c.history_region(buffers, f"cache.{name}", tensor, p.PAGED_LATENT)
        for name, tensor in pool.pages.items()
    ]
    return c.model_contract(
        vocabulary=vocabulary,
        page_tokens=page_tokens,
        page_tables=[
            dict(buffer="page_tables", page_offset=0),
            *([dict(buffer="draft_page_tables", page_offset=1)] if "draft_page_tables" in buffers else []),
        ],
        regions=[dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0), *regions],
        graphs=c.graph_contracts(signatures, inputs, continuation=continuation, pending=pending, cursor=cursor),
        vision=None,
        frontend=FRONTEND,
        codec_layout=c.codec_layout(pool, regions, buffers, field_encoding=checkpoint_encoding),
    )
