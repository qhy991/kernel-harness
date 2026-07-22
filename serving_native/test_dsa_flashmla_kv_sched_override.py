#!/usr/bin/env python3
"""CPU-only checks for the FlashMLA useful-partition candidate."""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving_native.candidates import dsa_flashmla_kv_sched_override as candidate


@contextmanager
def _environment(name: str, value: str | None):
    previous = os.environ.get(name)
    try:
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


def _validate_coverage(batch: int, useful_partitions: int) -> None:
    result = candidate.generate_scheduler_metadata(batch, useful_partitions)
    assert len(result.metadata) == candidate.STOCK_METADATA_ROWS
    assert all(len(row) == 8 for row in result.metadata)
    assert len(result.num_splits) == batch + 1
    assert result.num_splits[0] == 0
    assert all(
        before <= after
        for before, after in zip(result.num_splits, result.num_splits[1:])
    )

    intervals: list[list[tuple[int, int]]] = [[] for _ in range(batch)]
    active_rows = 0
    reached_noop = False
    for row_index, row in enumerate(result.metadata):
        begin_req, end_req, begin_block, end_block = row[:4]
        if begin_req >= batch:
            reached_noop = True
            assert row == (batch, batch - 1, 0, 0, 0, 0, 0, 0)
            continue
        assert not reached_noop
        assert row_index < useful_partitions
        assert 0 <= begin_req <= end_req < batch
        active_rows += 1
        for request in range(begin_req, end_req + 1):
            start = begin_block if request == begin_req else 0
            end = end_block if request == end_req else candidate.TOPK // candidate.BLOCK_SIZE_N
            assert 0 <= start < end <= candidate.TOPK // candidate.BLOCK_SIZE_N
            intervals[request].append((start, end))

    assert active_rows == result.useful_rows
    for request, request_intervals in enumerate(intervals):
        cursor = 0
        for start, end in request_intervals:
            assert start == cursor, (request, request_intervals)
            cursor = end
        assert cursor == candidate.TOPK // candidate.BLOCK_SIZE_N
        assert len(request_intervals) == (
            result.num_splits[request + 1] - result.num_splits[request]
        )


def main() -> None:
    for batch in candidate.SUPPORTED_BATCHES:
        for partitions in (1, 16, 32, 64, 96, 112, 128, 148):
            _validate_coverage(batch, partitions)

    stock_m16 = candidate.generate_scheduler_metadata(16, 148)
    stock_m32 = candidate.generate_scheduler_metadata(32, 148)
    assert stock_m16.num_splits == tuple(range(0, 129, 8))
    assert stock_m32.num_splits == tuple(range(0, 129, 4))
    assert stock_m16.useful_rows == 128
    assert stock_m32.useful_rows == 128

    with _environment(candidate.OVERRIDE_ENV, None):
        evidence = candidate.candidate_evidence()
        assert evidence["selected_useful_partitions"] == 128
        assert evidence["override_env_raw"] is None
        assert set(evidence["generated"]) == {"m16", "m32"}
        assert len(
            evidence["generated"]["m16"]["raw_tile_scheduler_metadata"]
        ) == 148

    with _environment(candidate.OVERRIDE_ENV, "64"):
        assert candidate.candidate_evidence()["selected_useful_partitions"] == 64

    for invalid in ("0", "149", "not-an-integer"):
        with _environment(candidate.OVERRIDE_ENV, invalid):
            try:
                candidate.candidate_evidence()
            except RuntimeError:
                pass
            else:
                raise AssertionError(f"accepted invalid override {invalid!r}")

    print("dsa_flashmla_kv scheduler override CPU checks passed")


if __name__ == "__main__":
    main()
