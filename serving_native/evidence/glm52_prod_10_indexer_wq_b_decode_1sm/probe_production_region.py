#!/usr/bin/env python3
"""Probe Task 10 compute-Q, preparation, score/top-k, and graph topology."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


def mismatch_summary(left: Any, right: Any) -> Any:
    import torch

    if torch.is_tensor(left):
        if not torch.is_tensor(right):
            return {"kind": "type", "right": str(type(right))}
        mismatch = left != right
        count = int(mismatch.sum().item())
        result: dict[str, Any] = {
            "kind": "tensor",
            "mismatch_count": count,
            "numel": left.numel(),
        }
        if count:
            index = mismatch.nonzero()[0].tolist()
            coord = tuple(index)
            result["first_index"] = index
            result["first_left"] = left[coord].item()
            result["first_right"] = right[coord].item()
        return result
    if isinstance(left, dict):
        return {
            key: mismatch_summary(left[key], right[key])
            for key in left
        }
    if isinstance(left, (tuple, list)):
        return [
            mismatch_summary(a, b)
            for a, b in zip(left, right, strict=True)
        ]
    return {"kind": "scalar", "equal": left == right}


def render_output(value: Any) -> Any:
    import torch

    from serving_native.task10_region import tensor_meta, tensor_sha256

    if torch.is_tensor(value):
        return {
            "tensor": tensor_meta(value),
            "sha256": tensor_sha256(value),
            "finite": (
                bool(torch.isfinite(value.float()).all().item())
                if value.dtype.is_floating_point
                else None
            ),
        }
    if isinstance(value, dict):
        return {key: render_output(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [render_output(item) for item in value]
    return value


def capture_one(region, name: str) -> dict[str, Any]:
    import torch

    from serving_native.contract_v2 import inspect_cuda_graph
    from serving_native.task10_region import clone_tree, tree_exact

    fn = region.boundary(name)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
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
        "non_default_stream": int(stream.cuda_stream)
        != int(torch.cuda.default_stream().cuda_stream),
        "raw_graph_handle": int(graph.raw_cuda_graph()),
        "graph": graph_meta,
        "first_output": render_output(first),
        "second_output": render_output(second),
        "deterministic_replay_exact": tree_exact(first, second),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    os.environ["SGLANG_GLM52_OPT"] = "0"
    os.environ["SGLANG_GLM52_OPT_PROFILE"] = "serving_safe"

    import torch

    from serving_native.task10_region import (
        Task10ProductionRegion,
        clone_tree,
        tensor_meta,
        tensor_sha256,
        tree_exact,
    )
    from sglang.srt.environ import envs
    from sglang.srt.layers.glm52_opt.context import prefix_to_op_name

    buckets = []
    for m in (16, 32):
        region = Task10ProductionRegion(m)
        eager: dict[str, Any] = {}
        for name in (
            "apply",
            "compute_q",
            "prepare_normal",
            "prepare_multi_stream",
            "full_normal",
            "full_multi_stream",
        ):
            region.backend.route_trace.clear()
            region.reset_outputs()
            output = region.boundary(name)()
            torch.cuda.synchronize()
            first = clone_tree(output)
            trace_first = list(region.backend.route_trace)
            region.backend.route_trace.clear()
            region.reset_outputs()
            output = region.boundary(name)()
            torch.cuda.synchronize()
            second = clone_tree(output)
            eager[name] = {
                "output": render_output(first),
                "repeat_exact": tree_exact(first, second),
                "route_trace": trace_first,
                "mismatch_summary": mismatch_summary(first, second),
            }

        graphs = {
            "apply": capture_one(region, "apply"),
            "compute_q": capture_one(region, "compute_q"),
            "prepare_normal": capture_one(region, "prepare_normal"),
            "prepare_multi_stream": capture_one(
                region, "prepare_multi_stream"
            ),
            "full_normal": capture_one(region, "full_normal"),
            "full_multi_stream": capture_one(region, "full_multi_stream"),
        }
        nondeterministic_eager = [
            name for name, row in eager.items() if not row["repeat_exact"]
        ]
        nondeterministic_graph = [
            name
            for name, row in graphs.items()
            if not row["deterministic_replay_exact"]
        ]
        # The production top-k-v2 transform returns the selected set in an
        # unspecified order.  Preserve and report that stock instability
        # rather than aborting or silently sorting the production output.
        stock_stability = {
            "strict_exact_replay": not (
                nondeterministic_eager or nondeterministic_graph
            ),
            "nondeterministic_eager_boundaries": nondeterministic_eager,
            "nondeterministic_graph_boundaries": nondeterministic_graph,
            "diagnostics": {
                "eager": {
                    name: eager[name]["mismatch_summary"]
                    for name in nondeterministic_eager
                },
                "graph": {
                    name: {
                        "first": graphs[name]["first_output"],
                        "second": graphs[name]["second_output"],
                    }
                    for name in nondeterministic_graph
                },
            },
        }

        # Immediate-consumer identity is intentionally exact, not allclose.
        region.reset_outputs()
        q_fp8, scaled_weights = region.run_compute_q()
        torch.cuda.synchronize()
        topk = region.run_full_normal()["sparse_page_indices"]
        torch.cuda.synchronize()
        buckets.append(
            {
                "manifest": region.manifest(),
                "prefix_mapping": prefix_to_op_name(region.wq_prefix),
                "non_target_prefix_mappings": {
                    "attention_q_b": prefix_to_op_name(
                        "model.layers.3.self_attn.q_b_proj"
                    ),
                    "indexer_weights": prefix_to_op_name(
                        "model.layers.3.self_attn.indexer.weights_proj"
                    ),
                    "indexer_wk": prefix_to_op_name(
                        "model.layers.3.self_attn.indexer.wk"
                    ),
                },
                "query_view_contract": {
                    "bf16_projection_shape": [m, 4096],
                    "view_shape": [m, 32, 128],
                    "view_stride": [4096, 128, 1],
                    "same_storage_required_by_source": True,
                },
                "immediate_consumer": {
                    "prepared_query": tensor_meta(q_fp8),
                    "prepared_query_sha256": tensor_sha256(q_fp8),
                    "scaled_weights": tensor_meta(scaled_weights),
                    "scaled_weights_sha256": tensor_sha256(scaled_weights),
                    "sparse_topk": tensor_meta(topk),
                    "sparse_topk_sha256": tensor_sha256(topk),
                },
                "stock_stability": stock_stability,
                "eager": eager,
                "graphs": graphs,
            }
        )

    result = {
        "schema_version": 2,
        "kind": "Task 10 exact-shape C4Indexer production-region probe",
        "environment": {
            "SGLANG_GLM52_OPT": os.environ["SGLANG_GLM52_OPT"],
            "SGLANG_GLM52_OPT_PROFILE": os.environ[
                "SGLANG_GLM52_OPT_PROFILE"
            ],
            "SGLANG_OPT_USE_MULTI_STREAM_OVERLAP": (
                envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
            ),
            "SGLANG_OPT_USE_TOPK_V2": envs.SGLANG_OPT_USE_TOPK_V2.get(),
            "device": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
        },
        "production_route_selection": {
            "eager": (
                "get_is_capture_mode() is false, so MQALayer selects "
                "_forward_prepare_normal"
            ),
            "captured_decode_m16_m32": (
                "multi-stream default is true, alt streams exist, capture mode "
                "is true, M<=128, so MQALayer selects its multi-stream path and "
                "C4Indexer._forward_prepare_multi_stream"
            ),
            "piecewise_or_breakable": (
                "current source uses the same get_is_capture_mode() predicate "
                "for ordinary, piecewise, and breakable capture contexts"
            ),
        },
        "checkpoint_acceptance_available": False,
        "buckets": buckets,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
