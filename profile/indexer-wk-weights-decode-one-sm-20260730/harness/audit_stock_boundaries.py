#!/usr/bin/env python3
"""Audit Task 11 stock production boundaries and identity timing controls."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
SGLANG = ROOT.parent / "sglang"
sys.path.insert(0, str(SGLANG / "python"))
sys.path.insert(0, str(ROOT))

BOUNDARIES = (
    "projection",
    "projection_split",
    "k_store_gates",
    "prepare",
    "score_topk",
)
CACHE_BOUNDARIES = frozenset(("k_store_gates", "prepare", "score_topk"))
THRESHOLD = 1.03


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_head(path: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def tensor_digest(tensor: Any) -> str:
    raw = tensor.detach().contiguous().view(-1).view(__import__("torch").uint8)
    return hashlib.sha256(raw.cpu().numpy().tobytes()).hexdigest()


def tree_digest(value: Any) -> Any:
    import torch

    if torch.is_tensor(value):
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "sha256": tensor_digest(value),
        }
    if isinstance(value, dict):
        return {key: tree_digest(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [tree_digest(item) for item in value]
    return value


def immutable_digests(region: Any) -> dict[str, str]:
    return {
        "x": tensor_digest(region.x),
        "q_lora": tensor_digest(region.q_lora),
        "wk_weight": tensor_digest(region.indexer.wk_weights_proj.weight),
        "wq_weight": tensor_digest(region.indexer.wq_b.weight),
        "positions": tensor_digest(region.positions),
        "page_table": tensor_digest(region.page_table),
        "seq_lens": tensor_digest(region.seq_lens),
    }


def cache_target_digest(region: Any) -> str:
    tokens = region.cache.view(-1, region.head_dim + 4)
    return tensor_digest(tokens.index_select(0, region.out_cache_loc))


def reset_for_boundary(region: Any, boundary: str, stream: Any) -> None:
    if boundary not in CACHE_BOUNDARIES:
        return
    with region.torch.cuda.stream(stream):
        region.reset_cache(valid_history=boundary == "score_topk")


def snapshot(
    region: Any,
    boundary: str,
    fn: Callable[[], Any],
    stream: Any,
) -> tuple[Any, str | None]:
    from serving_native.task11_region import clone_tree

    reset_for_boundary(region, boundary, stream)
    with region.torch.cuda.stream(stream):
        output = fn()
    stream.synchronize()
    cache_digest = cache_target_digest(region) if boundary in CACHE_BOUNDARIES else None
    return clone_tree(output), cache_digest


def topk_multiset_exact(left: Any, right: Any) -> bool | None:
    import torch

    if not isinstance(left, dict) or "topk" not in left:
        return None
    if not isinstance(right, dict) or "topk" not in right:
        return False
    return bool(
        torch.equal(
            torch.sort(left["topk"], dim=-1).values,
            torch.sort(right["topk"], dim=-1).values,
        )
    )


def contract_repeat_exact(left: Any, right: Any) -> bool:
    """Use exact tensors, except for stock top-k's unspecified output order."""
    from serving_native.task11_region import tree_exact

    if not isinstance(left, dict) or "topk" not in left:
        return tree_exact(left, right)
    if not isinstance(right, dict) or "topk" not in right:
        return False
    left_without_topk = {key: value for key, value in left.items() if key != "topk"}
    right_without_topk = {key: value for key, value in right.items() if key != "topk"}
    return tree_exact(left_without_topk, right_without_topk) and bool(
        topk_multiset_exact(left, right)
    )


class CapturedBoundary:
    def __init__(self, region: Any, boundary: str):
        import torch

        from serving_native.contract_v2 import inspect_cuda_graph

        self.region = region
        self.boundary = boundary
        self.stream = torch.cuda.Stream(device=region.device)
        self.stream.wait_stream(torch.cuda.current_stream(region.device))
        self.fn = region.boundary(boundary, graph_mode=True)
        for _ in range(3):
            reset_for_boundary(region, boundary, self.stream)
            with torch.cuda.stream(self.stream):
                self.fn()
        self.stream.synchronize()
        reset_for_boundary(region, boundary, self.stream)
        self.stream.synchronize()
        self.graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.output = self.fn()
        self.stream.synchronize()
        self.meta = inspect_cuda_graph(self.graph.raw_cuda_graph())

    def replay(self) -> Any:
        from serving_native.task11_region import clone_tree

        reset_for_boundary(self.region, self.boundary, self.stream)
        with self.region.torch.cuda.stream(self.stream):
            self.graph.replay()
        self.stream.synchronize()
        return clone_tree(self.output)

    def timed_replay_ms(self) -> float:
        torch = self.region.torch
        reset_for_boundary(self.region, self.boundary, self.stream)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(self.stream):
            start.record()
            self.graph.replay()
            end.record()
        end.synchronize()
        return float(start.elapsed_time(end))


def eager_timed_ms(
    region: Any,
    boundary: str,
    fn: Callable[[], Any],
    stream: Any,
) -> float:
    torch = region.torch
    reset_for_boundary(region, boundary, stream)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(stream):
        start.record()
        fn()
        end.record()
    end.synchronize()
    return float(start.elapsed_time(end))


def estimators(samples: list[dict[str, Any]]) -> dict[str, float]:
    pairs: dict[int, dict[str, Any]] = {}
    reference: list[float] = []
    candidate: list[float] = []
    for sample in samples:
        implementation = sample["implementation"]
        pair = pairs.setdefault(int(sample["pair_index"]), {"order": sample["order"]})
        pair[implementation] = float(sample["latency_ms"])
        (reference if implementation == "reference" else candidate).append(
            float(sample["latency_ms"])
        )
    ratios: dict[str, list[float]] = {"AB": [], "BA": []}
    for pair in pairs.values():
        ratios[pair["order"]].append(pair["reference"] / pair["candidate"])
    ab = statistics.median(ratios["AB"])
    ba = statistics.median(ratios["BA"])
    return {
        "pooled_median_speedup": (
            statistics.median(reference) / statistics.median(candidate)
        ),
        "order_balanced_speedup": math.sqrt(ab * ba),
        "ab_paired_ratio_median": ab,
        "ba_paired_ratio_median": ba,
    }


def time_identity(
    region: Any,
    boundary: str,
    mode: str,
    pairs: int,
) -> dict[str, Any]:
    if mode == "eager":
        primary = region.torch.cuda.Stream(device=region.device)
        primary.wait_stream(region.torch.cuda.current_stream(region.device))
        fn = region.boundary(boundary, graph_mode=False)
        for _ in range(3):
            eager_timed_ms(region, boundary, fn, primary)
        implementations = (
            lambda: eager_timed_ms(region, boundary, fn, primary),
            lambda: eager_timed_ms(region, boundary, fn, primary),
        )
        execution_streams = {
            "primary": int(primary.cuda_stream),
            "alternate": int(region.indexer.alt_stream.cuda_stream),
            "primary_is_non_default": int(primary.cuda_stream)
            != int(region.torch.cuda.default_stream(region.device).cuda_stream),
            "dual_stream_enabled": boundary in {"prepare", "score_topk"},
        }
    else:
        reference_graph = CapturedBoundary(region, boundary)
        candidate_graph = CapturedBoundary(region, boundary)
        for _ in range(3):
            reference_graph.timed_replay_ms()
            candidate_graph.timed_replay_ms()
        implementations = (
            reference_graph.timed_replay_ms,
            candidate_graph.timed_replay_ms,
        )
        execution_streams = {
            "reference_graph_stream": int(reference_graph.stream.cuda_stream),
            "candidate_graph_stream": int(candidate_graph.stream.cuda_stream),
            "dual_stream_enabled": False,
        }

    series: list[dict[str, Any]] = []
    for series_index in range(3):
        raw: list[dict[str, Any]] = []
        for pair_index in range(pairs):
            order = "AB" if (pair_index + series_index) % 2 == 0 else "BA"
            sequence = (
                (("reference", implementations[0]), ("candidate", implementations[1]))
                if order == "AB"
                else (
                    ("candidate", implementations[1]),
                    ("reference", implementations[0]),
                )
            )
            for implementation, call in sequence:
                latency = call()
                if not math.isfinite(latency) or latency <= 0:
                    raise RuntimeError("non-finite identity latency")
                raw.append(
                    {
                        "pair_index": pair_index,
                        "order": order,
                        "implementation": implementation,
                        "latency_ms": latency,
                    }
                )
        values = estimators(raw)
        series.append(
            {
                "series_id": f"{mode}-{boundary}-{series_index}",
                "series_index": series_index,
                "start_order": "AB" if series_index % 2 == 0 else "BA",
                "raw_ordered_samples": raw,
                "estimators": values,
                "all_estimators_at_least_1_03": all(
                    value >= THRESHOLD for value in values.values()
                ),
            }
        )
    return {
        "mode": mode,
        "identity_control": True,
        "reference": "stock",
        "candidate": "stock",
        "pairs_per_series": pairs,
        "series_count": len(series),
        "threshold": THRESHOLD,
        "forced_non_promotional": True,
        "execution_streams": execution_streams,
        "series": series,
    }


def validate_eager(region: Any, boundary: str) -> dict[str, Any]:
    from serving_native.task11_region import tree_exact

    stream = region.torch.cuda.Stream(device=region.device)
    stream.wait_stream(region.torch.cuda.current_stream(region.device))
    fn = region.boundary(boundary, graph_mode=False)
    first, first_cache = snapshot(region, boundary, fn, stream)
    second, second_cache = snapshot(region, boundary, fn, stream)
    exact = tree_exact(first, second)
    return {
        "repeat_exact": exact,
        "contract_repeat_exact": contract_repeat_exact(first, second),
        "topk_sorted_multiset_exact": topk_multiset_exact(first, second),
        "first_output": tree_digest(first),
        "second_output": tree_digest(second),
        "cache_target_repeat_exact": first_cache == second_cache,
        "cache_target_sha256": first_cache,
        "primary_stream": int(stream.cuda_stream),
        "alternate_stream": int(region.indexer.alt_stream.cuda_stream),
        "primary_is_non_default": int(stream.cuda_stream)
        != int(region.torch.cuda.default_stream(region.device).cuda_stream),
        "dual_stream_enabled": boundary in {"prepare", "score_topk"},
    }


def validate_graph(region: Any, boundary: str) -> dict[str, Any]:
    from serving_native.task11_region import tree_exact

    captured = CapturedBoundary(region, boundary)
    first = captured.replay()
    first_cache = cache_target_digest(region) if boundary in CACHE_BOUNDARIES else None
    second = captured.replay()
    second_cache = cache_target_digest(region) if boundary in CACHE_BOUNDARIES else None
    x_saved = region.x.clone()
    q_saved = region.q_lora.clone()
    region.x.zero_()
    region.q_lora.zero_()
    mutated = captured.replay()
    region.x.copy_(x_saved)
    region.q_lora.copy_(q_saved)
    captured.stream.synchronize()
    return {
        "repeat_exact": tree_exact(first, second),
        "contract_repeat_exact": contract_repeat_exact(first, second),
        "topk_sorted_multiset_exact": topk_multiset_exact(first, second),
        "input_mutation_observed": not tree_exact(first, mutated),
        "first_output": tree_digest(first),
        "second_output": tree_digest(second),
        "mutated_output": tree_digest(mutated),
        "cache_target_repeat_exact": first_cache == second_cache,
        "cache_target_sha256": first_cache,
        "stream": int(captured.stream.cuda_stream),
        "stream_is_non_default": int(captured.stream.cuda_stream)
        != int(region.torch.cuda.default_stream(region.device).cuda_stream),
        "dual_stream_enabled": False,
        "graph": captured.meta,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, choices=(16, 32), required=True)
    parser.add_argument("--mode", choices=("eager", "cuda_graph"), required=True)
    parser.add_argument("--pairs", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.pairs < 50:
        parser.error("--pairs must be at least 50")

    os.environ["SGLANG_GLM52_OPT"] = "0"
    os.environ["SGLANG_GLM52_OPT_PROFILE"] = "serving_safe"

    import torch

    from serving_native.task11_region import Task11ProductionRegion

    region = Task11ProductionRegion(args.m)
    immutable_before = immutable_digests(region)
    correctness: dict[str, Any] = {}
    identity: dict[str, Any] = {}
    for boundary in BOUNDARIES:
        correctness[boundary] = (
            validate_eager(region, boundary)
            if args.mode == "eager"
            else validate_graph(region, boundary)
        )
        identity[boundary] = time_identity(region, boundary, args.mode, args.pairs)
    immutable_after = immutable_digests(region)
    torch.cuda.synchronize(region.device)

    config = (
        Path.home() / ".cache/huggingface/hub/models--nvidia--GLM-5.2-NVFP4/"
        "snapshots/aec724e8c7b8ee9db3b48c01c320f63f9cdaf8aa/config.json"
    )
    dsa_source = SGLANG / "python/sglang/srt/layers/attention/dsa/dsa_indexer.py"
    local_source = ROOT / "serving_native/task11_region.py"
    strict_correctness = all(
        row["contract_repeat_exact"]
        and row["cache_target_repeat_exact"]
        and (
            row.get("input_mutation_observed", True)
            if args.mode == "cuda_graph"
            else True
        )
        for row in correctness.values()
    )
    report = {
        "schema": "glm52-task11-stock-boundaries-v1",
        "status": (
            "PASS"
            if strict_correctness and immutable_before == immutable_after
            else "FAIL"
        ),
        "workload": {
            "task": "indexer_wk_weights_decode",
            "m": args.m,
            "n": 160,
            "k": 6144,
            "mode": args.mode,
        },
        "environment": {
            "device": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "kernel_harness_head": git_head(ROOT),
            "sglang_head": git_head(SGLANG),
            "SGLANG_GLM52_OPT": os.environ["SGLANG_GLM52_OPT"],
            "SGLANG_GLM52_OPT_PROFILE": os.environ["SGLANG_GLM52_OPT_PROFILE"],
        },
        "source_identity": {
            "dsa_indexer": {
                "path": str(dsa_source),
                "sha256": sha256_file(dsa_source),
            },
            "task11_region": {
                "path": str(local_source),
                "sha256": sha256_file(local_source),
            },
            "public_model_config": {
                "path": str(config),
                "sha256": sha256_file(config),
                "checkpoint_shards_available": False,
            },
        },
        "region": region.manifest(),
        "boundary_order": list(BOUNDARIES),
        "correctness": correctness,
        "immutable": {
            "before": immutable_before,
            "after": immutable_after,
            "unchanged": immutable_before == immutable_after,
        },
        "identity_controls": identity,
        "gates": {
            "strict_stock_repeat_correctness": strict_correctness,
            "input_and_weight_immutability": (immutable_before == immutable_after),
            "identity_controls_are_non_promotional": all(
                row["forced_non_promotional"] for row in identity.values()
            ),
        },
        "disposition": ("A0 stock control only; never promotion evidence"),
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "status": report["status"],
                "m": args.m,
                "mode": args.mode,
                "strict_stock_repeat_correctness": strict_correctness,
                "immutable": immutable_before == immutable_after,
                "graph_nodes": {
                    name: row.get("graph", {}).get("node_count")
                    for name, row in correctness.items()
                },
            },
            sort_keys=True,
        )
    )
    region.close()
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
