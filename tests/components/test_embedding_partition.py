# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Interleaved embedding partitions preserve each head's complete row range."""

import pytest

from hyperflare_recipes.components.embedding_partition import EmbeddingHeadPartition


@pytest.mark.parametrize("world", [1, 2, 4, 8])
def test_interleaved_heads_cover_every_row_and_balance_ngram_orders(world):
    sizes = [101 + head * 2 for head in range(24)]
    offsets, total = [], 0
    for size in sizes:
        offsets.append(total)
        total += size
    seen = []
    for rank in range(world):
        partition = EmbeddingHeadPartition.for_rank(offsets, total, rank, world)
        assert [sum(head // 8 == order for head in partition.heads) for order in range(3)] == [8 // world] * 3
        local = 0
        for head in range(24):
            first, last, destination = partition.row_mapping[head]
            assert (first, last) == (offsets[head], offsets[head] + sizes[head])
            if head in partition.heads:
                assert destination == local
                local += sizes[head]
                seen.extend(range(first, last))
            else:
                assert destination == -1
        assert local == partition.rows
        assert partition.source_rows == tuple((offsets[head], offsets[head] + sizes[head])
                                             for head in partition.heads)
    assert sorted(seen) == list(range(total))


@pytest.mark.parametrize("offsets,rows,rank,world", [
    ((), 3, 0, 1), ((1, 2), 3, 0, 1), ((0, 0), 3, 0, 1),
    ((0, 2), 2, 0, 1), ((0, 2), 4, 0, 3), ((0, 2), 4, 2, 2),
])
def test_invalid_head_partitions_are_rejected(offsets, rows, rank, world):
    with pytest.raises(ValueError, match="head boundaries"):
        EmbeddingHeadPartition.for_rank(offsets, rows, rank, world)


@pytest.mark.parametrize("lcm_shards,worlds", [
    (4, (1, 2, 4)),
    (12, (1, 2, 3, 4, 6)),
])
def test_lcm_bucket_partitions_are_exact_concatenations_across_tp_worlds(lcm_shards, worlds):
    sizes = [101 + head * 2 for head in range(24)]
    offsets, total = [], 0
    for size in sizes:
        offsets.append(total)
        total += size

    buckets = EmbeddingHeadPartition.lcm_buckets(offsets, total, lcm_shards)
    assert len(buckets) == lcm_shards
    assert sum(b.rows for b in buckets) == total

    for world in worlds:
        buckets_per_rank = lcm_shards // world
        seen_rows = []
        for rank in range(world):
            part = EmbeddingHeadPartition.for_rank(offsets, total, rank, world, lcm_shards=lcm_shards)
            expected_buckets = buckets[rank * buckets_per_rank : (rank + 1) * buckets_per_rank]
            assert part.heads == tuple(h for b in expected_buckets for h in b.heads)
            assert part.source_rows == tuple(r for b in expected_buckets for r in b.source_rows)
            assert part.rows == sum(b.rows for b in expected_buckets)
            # Every rank stays evenly balanced across the three 8-head n-gram orders when lcm_shards divides 8.
            if 8 % lcm_shards == 0:
                assert [sum(head // 8 == order for head in part.heads) for order in range(3)] == [8 // world] * 3
            cursor = 0
            for head in part.heads:
                first, last, dest = part.row_mapping[head]
                assert (first, last, dest) == (offsets[head], offsets[head] + sizes[head], cursor)
                cursor += sizes[head]
                seen_rows.extend(range(first, last))
            assert cursor == part.rows
        assert sorted(seen_rows) == list(range(total))

    # Non-dividing lcm_shards falls back cleanly to standard world interleaving; non-positive fails.
    fallback = EmbeddingHeadPartition.for_rank(offsets, total, 1, 2, lcm_shards=16)
    assert fallback == EmbeddingHeadPartition.for_rank(offsets, total, 1, 2)
    with pytest.raises(ValueError, match="lcm_shards"):
        EmbeddingHeadPartition.for_rank(offsets, total, 0, 1, lcm_shards=0)
