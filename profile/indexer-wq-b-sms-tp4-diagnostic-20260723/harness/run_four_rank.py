#!/usr/bin/env python3
"""Four-rank diagnostic for the rejected indexer wq_b SM-budget policy.

This is deliberately not a TP8 production-acceptance substitute.  The indexer
projection is replicated, so each rank runs the production-shaped local region
on its own B200 while the reported latency is the maximum across four ranks.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any


KERNEL_HARNESS_ROOT = Path(
    "/home/qinhaiyan/glm52-goal-runs/15-indexer_wq_b_decode/kernel-harness"
)
SGLANG_ROOT = Path(
    "/home/qinhaiyan/glm52-goal-runs/15-indexer_wq_b_decode/sglang"
)
OUTPUT = (
    KERNEL_HARNESS_ROOT
    / "profile/indexer-wq-b-sms-tp4-diagnostic-20260723/reports/"
    "four_rank_graph_diagnostic.json"
)

sys.path.insert(0, str(KERNEL_HARNESS_ROOT))
sys.path.insert(0, str(SGLANG_ROOT / "python"))


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


@contextmanager
def _candidate_policy():
    policy = {
        "SGLANG_GLM52_OPT": "1",
        "SGLANG_GLM52_OPT_PROFILE": "serving_safe",
        "SGLANG_GLM52_OPT_OPS": "indexer_wq_overlap",
        "SGLANG_GLM52_OPT_M_BUCKETS": "indexer_wq_overlap:16|32",
    }
    previous = {key: os.environ.get(key) for key in policy}
    try:
        os.environ.update(policy)
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _flatten(value: Any, prefix: str = "output"):
    if isinstance(value, dict):
        for key in sorted(value):
            yield from _flatten(value[key], f"{prefix}.{key}")
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from _flatten(item, f"{prefix}[{index}]")
    else:
        yield prefix, value


def _clone(value: Any) -> Any:
    if hasattr(value, "clone") and hasattr(value, "shape"):
        return value.clone()
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_clone(item) for item in value)
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return value


def _exact_compare(torch, reference: Any, candidate: Any) -> dict[str, Any]:
    reference_items = list(_flatten(reference))
    candidate_items = list(_flatten(candidate))
    if [name for name, _ in reference_items] != [
        name for name, _ in candidate_items
    ]:
        raise AssertionError("output structures differ")

    tensors: dict[str, Any] = {}
    total_mismatches = 0
    max_abs_diff = 0.0
    for (name, ref), (_, cand) in zip(reference_items, candidate_items):
        if not torch.is_tensor(ref) or not torch.is_tensor(cand):
            if ref != cand:
                raise AssertionError(f"{name}: non-tensor value differs")
            continue
        if ref.shape != cand.shape or ref.dtype != cand.dtype:
            raise AssertionError(f"{name}: tensor metadata differs")
        equal = torch.eq(ref, cand)
        mismatch_count = int(torch.count_nonzero(~equal).item())
        item_max_abs = 0.0
        if ref.dtype.is_floating_point and ref.numel():
            item_max_abs = float(
                (ref.float() - cand.float()).abs().max().item()
            )
        tensors[name] = {
            "dtype": str(ref.dtype),
            "shape": list(ref.shape),
            "mismatch_count": mismatch_count,
            "max_abs_diff": item_max_abs,
        }
        total_mismatches += mismatch_count
        max_abs_diff = max(max_abs_diff, item_max_abs)
    return {
        "bitwise_equal": total_mismatches == 0,
        "total_mismatches": total_mismatches,
        "max_abs_diff": max_abs_diff,
        "tensors": tensors,
    }


class _RankRuntime:
    def __init__(self, torch, workload, rank: int, local_rank: int):
        self.torch = torch
        self.workload = workload
        self.rank = rank
        self.local_rank = local_rank
        self.device = torch.device("cuda", local_rank)
        self._indexer_region = None

    def _generator(self, offset: int = 0):
        generator = self.torch.Generator(device=self.device)
        generator.manual_seed(20260722 + self.rank * 1009 + offset)
        return generator

    def indexer_fused_prepare_store(
        self, inputs: dict[str, Any], *, candidate_wq: bool
    ):
        del inputs
        return self._indexer_region.run(candidate=candidate_wq)


def _measure_rank_max(torch, graph, device) -> tuple[float, float]:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    local_ms = float(start.elapsed_time(end))
    maximum = torch.tensor([local_ms], device=device, dtype=torch.float64)
    torch.distributed.all_reduce(maximum, op=torch.distributed.ReduceOp.MAX)
    return local_ms, float(maximum.item())


def _run_bucket(torch, rank: int, local_rank: int, m: int) -> dict[str, Any]:
    from serving_native.indexer_region import IndexerRegion
    from serving_native.workloads import get_workload

    task = f"indexer_fused_prepare_store_fp8_decode_m{m}_eager_dual_stream"
    runtime = _RankRuntime(torch, get_workload(task), rank, local_rank)
    region = IndexerRegion(runtime)
    runtime._indexer_region = region
    inputs = region.inputs
    try:
        region.prepare(0xA5)
        eager_reference = _clone(region.run(candidate=False))
        region.prepare(0x3C)
        with _candidate_policy():
            eager_candidate = _clone(region.run(candidate=False))
        torch.cuda.synchronize(runtime.device)
        eager_correctness = _exact_compare(
            torch, eager_reference, eager_candidate
        )

        region.prepare(0x5A)
        reference_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(reference_graph):
            reference_result = region.run(candidate=False)

        region.prepare(0xC3)
        candidate_graph = torch.cuda.CUDAGraph()
        with _candidate_policy():
            with torch.cuda.graph(candidate_graph):
                candidate_result = region.run(candidate=False)

        for _ in range(20):
            reference_graph.replay()
            candidate_graph.replay()
        torch.cuda.synchronize(runtime.device)

        region.prepare(0x69)
        reference_graph.replay()
        torch.cuda.synchronize(runtime.device)
        graph_reference = _clone(reference_result)
        region.prepare(0x96)
        candidate_graph.replay()
        torch.cuda.synchronize(runtime.device)
        graph_candidate = _clone(candidate_result)
        graph_correctness = _exact_compare(
            torch, graph_reference, graph_candidate
        )

        local_reference_ms: list[float] = []
        local_candidate_ms: list[float] = []
        rank_max_reference_ms: list[float] = []
        rank_max_candidate_ms: list[float] = []
        rank_max_speedups: list[float] = []
        order: list[str] = []
        for index in range(100):
            torch.distributed.barrier()
            if index % 2 == 0:
                local_ref, max_ref = _measure_rank_max(
                    torch, reference_graph, runtime.device
                )
                local_cand, max_cand = _measure_rank_max(
                    torch, candidate_graph, runtime.device
                )
                order.append("reference,candidate")
            else:
                local_cand, max_cand = _measure_rank_max(
                    torch, candidate_graph, runtime.device
                )
                local_ref, max_ref = _measure_rank_max(
                    torch, reference_graph, runtime.device
                )
                order.append("candidate,reference")
            local_reference_ms.append(local_ref)
            local_candidate_ms.append(local_cand)
            rank_max_reference_ms.append(max_ref)
            rank_max_candidate_ms.append(max_cand)
            rank_max_speedups.append(max_ref / max_cand)

        return {
            "task": task,
            "execution_mode": "cuda_graph_replay",
            "repeat": 100,
            "paired_order": order,
            "eager_correctness": eager_correctness,
            "graph_correctness": graph_correctness,
            "local_reference_median_ms": statistics.median(
                local_reference_ms
            ),
            "local_candidate_median_ms": statistics.median(
                local_candidate_ms
            ),
            "rank_max_reference_median_ms": statistics.median(
                rank_max_reference_ms
            ),
            "rank_max_candidate_median_ms": statistics.median(
                rank_max_candidate_ms
            ),
            "rank_max_p10_speedup": _percentile(
                rank_max_speedups, 0.10
            ),
            "rank_max_p50_speedup": statistics.median(rank_max_speedups),
            "rank_max_p90_speedup": _percentile(
                rank_max_speedups, 0.90
            ),
            "rank_max_reference_samples_ms": rank_max_reference_ms,
            "rank_max_candidate_samples_ms": rank_max_candidate_ms,
            "rank_max_paired_speedups": rank_max_speedups,
        }
    finally:
        region.close()


def main() -> int:
    import torch

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if world_size != 4:
        raise RuntimeError(f"diagnostic requires WORLD_SIZE=4, got {world_size}")
    torch.cuda.set_device(local_rank)
    torch.distributed.init_process_group("nccl", init_method="env://")
    os.environ["SGLANG_GLM52_OPT_HIT_FILE"] = str(
        OUTPUT.parent / f"rank{rank}_hits.json"
    )
    try:
        local_payload = {
            "rank": rank,
            "local_rank": local_rank,
            "device_name": torch.cuda.get_device_name(local_rank),
            "device_uuid": str(
                torch.cuda.get_device_properties(local_rank).uuid
            ),
            "buckets": [
                _run_bucket(torch, rank, local_rank, 16),
                _run_bucket(torch, rank, local_rank, 32),
            ],
        }
        gathered: list[Any] = [None] * world_size
        torch.distributed.all_gather_object(gathered, local_payload)
        if rank == 0:
            payload = {
                "disposition": "diagnostic_only_not_tp8_acceptance",
                "topology": (
                    "four concurrent rank-local replicas; distributed latency "
                    "is the maximum CUDA-event latency across ranks"
                ),
                "world_size": world_size,
                "ranks": gathered,
            }
            OUTPUT.parent.mkdir(parents=True, exist_ok=True)
            OUTPUT.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n"
            )
            print(json.dumps(payload, indent=2, sort_keys=True), flush=True)
    finally:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
