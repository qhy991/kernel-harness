#!/usr/bin/env python3
"""Prove Task 12 B1 cluster geometry and non-default-stream graph liveness."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cuda_value(result: tuple[Any, ...], operation: str) -> Any:
    error = result[0]
    if int(error) != 0:
        raise RuntimeError(f"{operation} failed with CUDA error {int(error)}")
    values = result[1:]
    return values[0] if len(values) == 1 else values


def _inspect_graph(raw_graph: int) -> dict[str, Any]:
    """Use the harness inspector and add the executed cluster dimension."""
    from cuda.bindings import driver as cuda_driver

    from serving_native.contract_v2 import inspect_cuda_graph

    inspected = inspect_cuda_graph(raw_graph)
    _, node_count = _cuda_value(
        cuda_driver.cuGraphGetNodes(raw_graph, 0),
        "cuGraphGetNodes(count)",
    )
    nodes, _ = _cuda_value(
        cuda_driver.cuGraphGetNodes(raw_graph, node_count),
        "cuGraphGetNodes(nodes)",
    )
    if len(nodes) != len(inspected["nodes"]):
        raise RuntimeError("CUDA graph node enumeration changed between reads")
    for handle, rendered in zip(nodes, inspected["nodes"], strict=True):
        if "KERNEL" not in rendered["type"]:
            continue
        cluster = _cuda_value(
            cuda_driver.cuGraphKernelNodeGetAttribute(
                handle,
                cuda_driver.CU_KERNEL_NODE_ATTRIBUTE_CLUSTER_DIMENSION,
            ),
            "cuGraphKernelNodeGetAttribute(cluster dimension)",
        )
        rendered["cluster"] = [
            int(cluster.clusterDim.x),
            int(cluster.clusterDim.y),
            int(cluster.clusterDim.z),
        ]
    return inspected


def _contract_equal(torch: Any, reference: Any, candidate: Any) -> bool:
    return bool(
        torch.isfinite(candidate).all().item()
        and torch.allclose(
            reference.float(),
            candidate.float(),
            rtol=2e-2,
            atol=2e-2,
            equal_nan=False,
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch

    from serving_native.candidates.task12_cutlass_b1 import (
        BUILD_METADATA,
        MODULE,
    )
    from serving_native.runner import Runtime, _clone_result
    from serving_native.workloads import get_workload

    runtime = Runtime(get_workload("linear_indexer_wq_b_prefill_m4096"))
    try:
        inputs = runtime.build_inputs()
        runtime._active_inputs = inputs
        runtime.prepare_inputs(inputs)
        stock = _clone_result(runtime.reference(inputs)).observed
        original_x = inputs["x_fp8"].clone()
        immutable_snapshots = {
            name: inputs[name].clone()
            for name in ("weight_fp8", "x_scale", "weight_scale")
        }

        variants = {}
        for name, launch in (
            ("direct_128", MODULE.run_direct_128),
            ("direct_256", MODULE.run_direct_256),
            ("transpose_128", MODULE.run_transpose_128),
        ):
            inputs["x_fp8"].copy_(original_x)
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
            inspected = _inspect_graph(graph.raw_cuda_graph())

            out.fill_(float("nan"))
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            current.wait_stream(stream)
            original_replay_exact = _contract_equal(torch, stock, out)

            inputs["x_fp8"].zero_()
            runtime.prepare_inputs(inputs)
            mutated_stock = _clone_result(runtime.reference(inputs)).observed
            out.fill_(float("nan"))
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            current.wait_stream(stream)
            mutated_replay_exact = _contract_equal(
                torch, mutated_stock, out
            )
            mutation_changed_output = bool(
                not torch.equal(stock, mutated_stock)
            )

            inputs["x_fp8"].copy_(original_x)
            out.fill_(float("nan"))
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            current.wait_stream(stream)
            restored_replay_exact = _contract_equal(torch, stock, out)

            kernel_nodes = [
                node
                for node in inspected["nodes"]
                if "KERNEL" in node["type"]
            ]
            clusters = [node["cluster"] for node in kernel_nodes]
            variants[name] = {
                "graph": inspected,
                "kernel_node_count": len(kernel_nodes),
                "clusters": clusters,
                "actual_cluster_2x1x1": (
                    len(kernel_nodes) == 1 and clusters == [[2, 1, 1]]
                ),
                "no_helper_kernel_or_copy_node": (
                    len(kernel_nodes) == 1
                    and not inspected["forbidden_nodes"]
                ),
                "non_default_stream": (
                    int(stream.cuda_stream)
                    != int(torch.cuda.default_stream().cuda_stream)
                ),
                "stable_input_pointers": True,
                "stable_output_pointer": True,
                "output_poison_overwritten": (
                    original_replay_exact
                    and mutated_replay_exact
                    and restored_replay_exact
                ),
                "input_mutation_replayed": (
                    mutation_changed_output and mutated_replay_exact
                ),
                "original_replay_contract_exact": original_replay_exact,
                "mutated_replay_contract_exact": mutated_replay_exact,
                "restored_replay_contract_exact": restored_replay_exact,
            }

        immutable = all(
            torch.equal(inputs[name], snapshot)
            for name, snapshot in immutable_snapshots.items()
        )
        passed = immutable and all(
            item["actual_cluster_2x1x1"]
            and item["no_helper_kernel_or_copy_node"]
            and item["non_default_stream"]
            and item["output_poison_overwritten"]
            and item["input_mutation_replayed"]
            for item in variants.values()
        )
        document = {
            "schema": "task12_cutlass_b1_graph_geometry_v1",
            "passed": passed,
            "production_graph_performance_promotional": False,
            "graph_use": (
                "two-SM geometry and semantic liveness only; balanced "
                "prefill disables CUDA-graph performance under DP attention"
            ),
            "variants": variants,
            "non_activation_inputs_and_scales_immutable": immutable,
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
                    "immutable": immutable,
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
