#!/usr/bin/env python3
"""Validate Task-10 CUTLASS through apply, query, score, top-k, and graphs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable


BOUNDARIES = (
    "leaf",
    "apply",
    "compute_q",
    "prepare_normal",
    "prepare_multi_stream",
    "full_normal",
    "full_multi_stream",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_difference(left: Any, right: Any) -> dict[str, Any]:
    import torch

    if not torch.is_tensor(left) or not torch.is_tensor(right):
        raise TypeError("tensor_difference requires tensors")
    if left.shape != right.shape or left.dtype != right.dtype:
        return {
            "shape_equal": left.shape == right.shape,
            "dtype_equal": left.dtype == right.dtype,
            "exact": False,
            "mismatch_count": max(left.numel(), right.numel()),
            "left_numel": left.numel(),
            "right_numel": right.numel(),
        }
    bitwise_exact = bool(
        torch.equal(
            left.contiguous().view(torch.uint8),
            right.contiguous().view(torch.uint8),
        )
    )
    mismatch = left != right
    report: dict[str, Any] = {
        "shape_equal": True,
        "dtype_equal": True,
        "exact": bitwise_exact,
        "numel": left.numel(),
    }
    if left.dtype.is_floating_point:
        # Some anomaly predicates are not implemented directly for FP8.
        left_float = left.float()
        right_float = right.float()
        left_nan = torch.isnan(left_float)
        right_nan = torch.isnan(right_float)
        both_nan = left_nan & right_nan
        mismatch &= ~both_nan
        report.update(
            {
                "nan_mask_exact": bool(torch.equal(left_nan, right_nan)),
                "left_nan_count": int(left_nan.sum().item()),
                "right_nan_count": int(right_nan.sum().item()),
                "posinf_mask_exact": bool(
                    torch.equal(
                        torch.isposinf(left_float),
                        torch.isposinf(right_float),
                    )
                ),
                "neginf_mask_exact": bool(
                    torch.equal(
                        torch.isneginf(left_float),
                        torch.isneginf(right_float),
                    )
                ),
                "equal_with_nan": bool((~mismatch).all().item()),
            }
        )
        absolute = (left_float - right_float).abs()
        finite = torch.isfinite(absolute)
        report["max_abs_finite"] = (
            float(absolute[finite].max().item())
            if bool(finite.any().item())
            else None
        )
    report["mismatch_count"] = int(mismatch.sum().item())
    if report["mismatch_count"]:
        index = mismatch.nonzero()[0].tolist()
        coord = tuple(index)
        report["first_index"] = index
        report["first_left"] = left[coord].item()
        report["first_right"] = right[coord].item()
    return report


def tree_difference(left: Any, right: Any) -> Any:
    import torch

    if torch.is_tensor(left):
        return tensor_difference(left, right)
    if isinstance(left, dict):
        return {
            key: tree_difference(left[key], right[key])
            for key in left
        }
    if isinstance(left, (tuple, list)):
        return [
            tree_difference(a, b)
            for a, b in zip(left, right, strict=True)
        ]
    return {"exact": left == right, "left": left, "right": right}


def clone_call(region: Any, fn: Callable[[], Any]) -> Any:
    import torch

    from serving_native.task10_region import clone_tree

    region.reset_outputs()
    output = fn()
    torch.cuda.synchronize(region.device)
    return clone_tree(output)


def stock_leaf(region: Any, inputs: dict[str, Any]) -> Any:
    from sglang.kernels.ops.quantization.fp8_kernel import (
        w8a8_block_fp8_matmul_deepgemm,
    )

    return w8a8_block_fp8_matmul_deepgemm(
        inputs["x_fp8"],
        inputs["weight_fp8"],
        inputs["x_scale"],
        inputs["weight_scale"],
        inputs["block_size"],
        region.torch.bfloat16,
    )


def candidate_leaf(
    region: Any, module: Any, inputs: dict[str, Any]
) -> Any:
    return module.matmul(
        inputs["x_fp8"],
        inputs["weight_fp8"],
        inputs["x_scale"],
        inputs["weight_scale"],
        inputs["block_size"],
        region.torch.bfloat16,
    )


def boundary_fn(
    region: Any,
    module: Any,
    name: str,
    implementation: str,
    leaf_inputs: dict[str, Any],
) -> Callable[[], Any]:
    if name == "leaf":
        return (
            (lambda: stock_leaf(region, leaf_inputs))
            if implementation == "stock"
            else lambda: candidate_leaf(region, module, leaf_inputs)
        )
    return region.boundary(name)


def set_implementation(
    region: Any, module: Any, implementation: str, stock_linear: Any
) -> None:
    region.c4.wq_b.quant_method.w8a8_block_fp8_linear = (
        stock_linear if implementation == "stock" else module.linear
    )


def capture_boundary(
    region: Any,
    module: Any,
    name: str,
    implementation: str,
    stock_linear: Any,
    leaf_inputs: dict[str, Any],
) -> dict[str, Any]:
    import torch

    from serving_native.contract_v2 import inspect_cuda_graph
    from serving_native.task10_region import clone_tree, tree_exact

    set_implementation(region, module, implementation, stock_linear)
    fn = boundary_fn(
        region, module, name, implementation, leaf_inputs
    )
    stream = torch.cuda.Stream(device=region.device)
    stream.wait_stream(torch.cuda.current_stream(region.device))
    with torch.cuda.stream(stream):
        region.reset_outputs()
        for _ in range(3):
            fn()
    stream.synchronize()

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=stream):
        output = fn()
    stream.synchronize()
    graph_meta = inspect_cuda_graph(graph.raw_cuda_graph())

    with torch.cuda.stream(stream):
        region.reset_outputs()
        graph.replay()
    stream.synchronize()
    first = clone_tree(output)
    with torch.cuda.stream(stream):
        region.reset_outputs()
        graph.replay()
    stream.synchronize()
    second = clone_tree(output)
    return {
        "stream": int(stream.cuda_stream),
        "default_stream": int(
            torch.cuda.default_stream(region.device).cuda_stream
        ),
        "non_default_stream": int(stream.cuda_stream)
        != int(torch.cuda.default_stream(region.device).cuda_stream),
        "raw_graph_handle": int(graph.raw_cuda_graph()),
        "graph": graph_meta,
        "first_output": first,
        "second_output": second,
        "deterministic_replay_exact": tree_exact(first, second),
        # Keep graph and captured output alive until all graph evidence has
        # been collected.
        "_keepalive": (graph, output, stream),
    }


def graph_for_json(row: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in row.items()
        if key not in {"first_output", "second_output", "_keepalive"}
    }


def strip_target_gemm(graph: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for node in graph["nodes"]:
        kernel = str(node.get("kernel", ""))
        if (
            "sm100_fp8_fp4_gemm_1d1d" in kernel
            or "GemmUniversal" in kernel
        ):
            continue
        result.append(node)
    return result


def sorted_topk_exact(left: Any, right: Any) -> bool:
    import torch

    return bool(
        torch.equal(
            torch.sort(left, dim=1).values,
            torch.sort(right, dim=1).values,
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest_path = args.manifest.expanduser().resolve(strict=True)
    candidate_path = args.candidate.expanduser().resolve(strict=True)
    output_path = args.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text())
    m = int(manifest["bucket_m"])
    os.environ["TASK10_CUTLASS_MANIFEST"] = str(manifest_path)
    os.environ["SGLANG_GLM52_OPT"] = "0"

    repo_root = Path(__file__).resolve().parents[3]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    import torch

    from serving_native.runner import _load_candidate
    from serving_native.task10_region import (
        Task10ProductionRegion,
        tree_exact,
    )

    module = _load_candidate(str(candidate_path))
    assert module is not None
    region = Task10ProductionRegion(m)
    stock_linear = region.c4.wq_b.quant_method.w8a8_block_fp8_linear
    # The leaf boundary is prequantized by contract.  Keeping one immutable
    # input set outside capture makes the leaf graph exactly one GEMM node.
    leaf_inputs = region.leaf_inputs()

    eager: dict[str, dict[str, Any]] = {}
    eager_outputs: dict[str, dict[str, Any]] = {
        "stock": {},
        "candidate": {},
    }
    for name in BOUNDARIES[:-2]:
        for implementation in ("stock", "candidate"):
            set_implementation(
                region, module, implementation, stock_linear
            )
            eager_outputs[implementation][name] = clone_call(
                region,
                boundary_fn(
                    region,
                    module,
                    name,
                    implementation,
                    leaf_inputs,
                ),
            )
        eager[name] = {
            "stock_candidate": tree_difference(
                eager_outputs["stock"][name],
                eager_outputs["candidate"][name],
            ),
            "exact": tree_exact(
                eager_outputs["stock"][name],
                eager_outputs["candidate"][name],
            ),
        }

    # Isolate the score boundary before the top-k transform.
    stock_score = clone_call(
        region,
        lambda: region.run_score_from_prepared(
            eager_outputs["stock"]["compute_q"]
        ),
    )
    candidate_score = clone_call(
        region,
        lambda: region.run_score_from_prepared(
            eager_outputs["candidate"]["compute_q"]
        ),
    )
    score_report = tensor_difference(stock_score, candidate_score)

    full_eager: dict[str, Any] = {}
    for name in BOUNDARIES[-2:]:
        runs: dict[str, list[Any]] = {"stock": [], "candidate": []}
        for implementation in ("stock", "candidate"):
            set_implementation(
                region, module, implementation, stock_linear
            )
            fn = boundary_fn(
                region, module, name, implementation, leaf_inputs
            )
            runs[implementation] = [
                clone_call(region, fn),
                clone_call(region, fn),
            ]
        stock_topk = runs["stock"][0]["sparse_page_indices"]
        stock_topk_2 = runs["stock"][1]["sparse_page_indices"]
        candidate_topk = runs["candidate"][0]["sparse_page_indices"]
        candidate_topk_2 = runs["candidate"][1][
            "sparse_page_indices"
        ]
        full_eager[name] = {
            "stock_replay_exact": bool(
                torch.equal(stock_topk, stock_topk_2)
            ),
            "candidate_replay_exact": bool(
                torch.equal(candidate_topk, candidate_topk_2)
            ),
            "stock_candidate_exact": bool(
                torch.equal(stock_topk, candidate_topk)
            ),
            "stock_candidate_sorted_multiset_exact": sorted_topk_exact(
                stock_topk, candidate_topk
            ),
            "stock_replay_sorted_multiset_exact": sorted_topk_exact(
                stock_topk, stock_topk_2
            ),
            "candidate_replay_sorted_multiset_exact": sorted_topk_exact(
                candidate_topk, candidate_topk_2
            ),
            "stock_candidate_difference": tensor_difference(
                stock_topk, candidate_topk
            ),
            "stock_replay_difference": tensor_difference(
                stock_topk, stock_topk_2
            ),
            "candidate_replay_difference": tensor_difference(
                candidate_topk, candidate_topk_2
            ),
        }

    graphs_raw: dict[str, dict[str, Any]] = {}
    graphs_json: dict[str, Any] = {}
    for name in BOUNDARIES:
        stock_graph = capture_boundary(
            region,
            module,
            name,
            "stock",
            stock_linear,
            leaf_inputs,
        )
        candidate_graph = capture_boundary(
            region,
            module,
            name,
            "candidate",
            stock_linear,
            leaf_inputs,
        )
        graphs_raw[name] = {
            "stock": stock_graph,
            "candidate": candidate_graph,
        }
        stock_meta = stock_graph["graph"]
        candidate_meta = candidate_graph["graph"]
        graphs_json[name] = {
            "stock": graph_for_json(stock_graph),
            "candidate": graph_for_json(candidate_graph),
            "node_count_equal": (
                stock_meta["node_count"] == candidate_meta["node_count"]
            ),
            "non_target_nodes_exact_after_one_gemm_substitution": (
                strip_target_gemm(stock_meta)
                == strip_target_gemm(candidate_meta)
            ),
            "stock_candidate_output": tree_difference(
                stock_graph["first_output"],
                candidate_graph["first_output"],
            ),
            "stock_candidate_output_exact": tree_exact(
                stock_graph["first_output"],
                candidate_graph["first_output"],
            ),
        }

    prepared_eager = eager["compute_q"]["stock_candidate"]
    prepared_graph = graphs_json["compute_q"]["stock_candidate_output"]
    prepared_query_eager_exact = bool(prepared_eager[0]["exact"])
    scaled_weights_eager_exact = bool(prepared_eager[1]["exact"])
    prepared_query_graph_exact = bool(prepared_graph[0]["exact"])
    scaled_weights_graph_exact = bool(prepared_graph[1]["exact"])
    graph_structure_pass = all(
        row["node_count_equal"]
        and row["non_target_nodes_exact_after_one_gemm_substitution"]
        and (
            row["stock"]["graph"]["forbidden_nodes"]
            == row["candidate"]["graph"]["forbidden_nodes"]
        )
        for row in graphs_json.values()
    )
    leaf_candidate_graph_one_node = (
        graphs_json["leaf"]["candidate"]["graph"]["node_count"] == 1
    )
    topk_exact_and_stable = all(
        row["stock_replay_exact"]
        and row["candidate_replay_exact"]
        and row["stock_candidate_exact"]
        for row in full_eager.values()
    )
    local_consumer_gate = (
        prepared_query_eager_exact
        and scaled_weights_eager_exact
        and prepared_query_graph_exact
        and scaled_weights_graph_exact
        and score_report["exact"]
        and topk_exact_and_stable
        and graph_structure_pass
        and leaf_candidate_graph_one_node
    )

    report = {
        "schema": "glm52-task10-production-region-correctness-v2",
        "status": "PASS" if local_consumer_gate else "FAIL",
        "manifest": manifest,
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "candidate": str(candidate_path),
        "candidate_sha256": sha256(candidate_path),
        "region_manifest": region.manifest(),
        "checkpoint_backed": False,
        "eager": eager,
        "score": score_report,
        "full_eager": full_eager,
        "graphs": graphs_json,
        "gates": {
            "prepared_query_eager_exact": prepared_query_eager_exact,
            "scaled_weights_eager_exact": scaled_weights_eager_exact,
            "prepared_query_graph_exact": prepared_query_graph_exact,
            "scaled_weights_graph_exact": scaled_weights_graph_exact,
            "score_exact": score_report["exact"],
            "topk_exact_and_stable": topk_exact_and_stable,
            "graph_structure_pass": graph_structure_pass,
            "leaf_candidate_graph_exactly_one_node": (
                leaf_candidate_graph_one_node
            ),
            "local_consumer_gate": local_consumer_gate,
        },
        "extension_hits": module.extension_hits(),
    }
    output_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    set_implementation(region, module, "stock", stock_linear)
    return 0 if local_consumer_gate else 2


if __name__ == "__main__":
    raise SystemExit(main())
