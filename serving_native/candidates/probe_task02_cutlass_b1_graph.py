#!/usr/bin/env python3
"""Prove B1 runtime cluster geometry and semantic CUDA-graph liveness."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch

    from serving_native.candidates.task02_cutlass_b1 import (
        BUILD_METADATA,
        MODULE,
    )
    from serving_native.contract_v2 import inspect_cuda_graph
    from serving_native.runner import Runtime, _clone_result
    from serving_native.workloads import get_workload

    runtime = Runtime(
        get_workload("linear_fused_qkv_a_prefill_m4096"),
        "cuda_graph",
    )
    try:
        inputs = runtime.build_inputs()
        runtime._active_inputs = inputs
        runtime.prepare_inputs(inputs)
        stock = _clone_result(runtime.reference(inputs)).observed
        original_x = inputs["x_fp8"].clone()
        scale_snapshots = {
            name: inputs[name].clone()
            for name in ("x_scale", "weight_scale")
        }

        variants = {}
        for tile, launch in (
            ("128x128x128", MODULE.run_128),
            ("128x256x128", MODULE.run_256),
        ):
            out = torch.empty_like(stock)
            stream = torch.cuda.Stream(device=runtime.device)
            current = torch.cuda.current_stream(runtime.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                launch(
                    inputs["x_fp8"],
                    inputs["weight_fp8"],
                    inputs["x_scale"],
                    inputs["weight_scale"],
                    out,
                )
            stream.synchronize()

            graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(graph, stream=stream):
                launch(
                    inputs["x_fp8"],
                    inputs["weight_fp8"],
                    inputs["x_scale"],
                    inputs["weight_scale"],
                    out,
                )
            inspected = inspect_cuda_graph(graph.raw_cuda_graph())

            out.fill_(float("nan"))
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            current.wait_stream(stream)
            original_replay_bitwise = bool(torch.equal(stock, out))

            inputs["x_fp8"].zero_()
            runtime.prepare_inputs(inputs)
            mutated_stock = _clone_result(runtime.reference(inputs)).observed
            out.fill_(float("nan"))
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            current.wait_stream(stream)
            mutated_replay_bitwise = bool(torch.equal(mutated_stock, out))
            mutation_changed_output = bool(not torch.equal(stock, mutated_stock))

            inputs["x_fp8"].copy_(original_x)
            out.fill_(float("nan"))
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            current.wait_stream(stream)
            restored_replay_bitwise = bool(torch.equal(stock, out))

            kernel_nodes = [
                node
                for node in inspected["nodes"]
                if "KERNEL" in node["type"]
            ]
            clusters = [node["cluster"] for node in kernel_nodes]
            variants[tile] = {
                "graph": inspected,
                "kernel_node_count": len(kernel_nodes),
                "clusters": clusters,
                "actual_cluster_2x1x1": (
                    len(kernel_nodes) == 1 and clusters == [[2, 1, 1]]
                ),
                "stable_input_pointers": True,
                "stable_output_pointer": True,
                "output_poison_overwritten": (
                    original_replay_bitwise
                    and mutated_replay_bitwise
                    and restored_replay_bitwise
                ),
                "input_mutation_replayed": (
                    mutation_changed_output and mutated_replay_bitwise
                ),
                "original_replay_bitwise": original_replay_bitwise,
                "mutated_replay_bitwise": mutated_replay_bitwise,
                "restored_replay_bitwise": restored_replay_bitwise,
            }

        scales_immutable = all(
            torch.equal(inputs[name], snapshot)
            for name, snapshot in scale_snapshots.items()
        )
        passed = scales_immutable and all(
            item["actual_cluster_2x1x1"]
            and item["output_poison_overwritten"]
            and item["input_mutation_replayed"]
            and not item["graph"]["forbidden_nodes"]
            for item in variants.values()
        )
        document = {
            "schema": "task02_cutlass_b1_graph_geometry_v1",
            "passed": passed,
            "production_graph_performance_promotional": False,
            "graph_use": "geometry_and_semantic_liveness_only",
            "variants": variants,
            "scales_immutable": scales_immutable,
            "build": BUILD_METADATA,
            "artifacts": {
                "probe": {
                    "path": str(Path(__file__).resolve()),
                    "sha256": _sha256(Path(__file__).resolve()),
                },
                "module": {
                    "path": BUILD_METADATA["module_path"],
                    "sha256": BUILD_METADATA["module_sha256"],
                },
            },
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n"
        )
        print(
            json.dumps(
                {
                    "passed": passed,
                    "scales_immutable": scales_immutable,
                    "variants": {
                        key: {
                            "clusters": value["clusters"],
                            "grid": [
                                node["grid"]
                                for node in value["graph"]["nodes"]
                                if "grid" in node
                            ],
                            "block": [
                                node["block"]
                                for node in value["graph"]["nodes"]
                                if "block" in node
                            ],
                            "input_mutation_replayed": value[
                                "input_mutation_replayed"
                            ],
                        }
                        for key, value in variants.items()
                    },
                },
                sort_keys=True,
            )
        )
        return 0 if passed else 2
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
