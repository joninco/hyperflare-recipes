# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Interleaved ownership of complete embedding heads and their checkpoint rows."""

from dataclasses import dataclass


@dataclass(frozen=True)
class EmbeddingHeadPartition:
    heads: tuple[int, ...]
    source_rows: tuple[tuple[int, int], ...]
    row_mapping: tuple[tuple[int, int, int], ...]
    rows: int

    @staticmethod
    def resolve_lcm_shards(head_count: int, world: int, lcm_shards: int | None) -> int:
        """Return the effective canonical bucket count dividing ``head_count`` and divisible by ``world``."""
        if lcm_shards is None:
            return world
        if type(lcm_shards) is not int or lcm_shards < 1:
            raise ValueError("embedding lcm_shards must be a positive integer")
        if lcm_shards % world != 0 or head_count % lcm_shards != 0:
            raise ValueError(
                f"embedding lcm_shards ({lcm_shards}) must be divisible by world ({world}) "
                f"and divide head_count ({head_count})"
            )
        return lcm_shards

    @classmethod
    def rank_heads(cls, head_count: int, rank: int, world: int, *, lcm_shards: int | None = None) -> tuple[int, ...]:
        """Return the ordered head indices owned by ``rank`` across canonical LCM buckets."""
        if world < 1 or not 0 <= rank < world or head_count < 1 or head_count % world:
            raise ValueError("embedding head boundaries must cover the table and divide across ranks")
        buckets = cls.resolve_lcm_shards(head_count, world, lcm_shards)
        buckets_per_rank = buckets // world
        start = rank * buckets_per_rank
        return tuple(
            head
            for bucket in range(start, start + buckets_per_rank)
            for head in range(bucket, head_count, buckets)
        )

    @classmethod
    def for_rank(cls, offsets, rows, rank, world, *, lcm_shards: int | None = None):
        offsets = tuple(offsets)
        if (world < 1 or not 0 <= rank < world or not offsets or len(offsets) % world
                or offsets[0] != 0 or any(a >= b for a, b in zip(offsets, (*offsets[1:], rows)))):
            raise ValueError("embedding head boundaries must cover the table and divide across ranks")
        heads = cls.rank_heads(len(offsets), rank, world, lcm_shards=lcm_shards)
        bounds = tuple(zip(offsets, (*offsets[1:], rows), strict=True))
        mapping = [(first, last, -1) for first, last in bounds]
        cursor = 0
        for head in heads:
            first, last = bounds[head]
            mapping[head] = first, last, cursor
            cursor += last - first
        return cls(heads, tuple(bounds[head] for head in heads), tuple(mapping), cursor)

    @classmethod
    def lcm_buckets(cls, offsets, rows, lcm_shards: int) -> tuple["EmbeddingHeadPartition", ...]:
        """Return the ``lcm_shards`` canonical single-bucket partitions ordered ``0..lcm_shards-1``."""
        if type(lcm_shards) is not int or lcm_shards < 1:
            raise ValueError("embedding lcm_shards must be a positive integer")
        return tuple(cls.for_rank(offsets, rows, bucket, lcm_shards) for bucket in range(lcm_shards))
