#!/usr/bin/env python3
"""Capture the exact stock M4096 attention q_b apply path and graph semantics."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def tensor_meta(tensor: Any) -> dict[str, Any]:
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "stride": list(tensor.stride()),
        "is_contiguous": bool(tensor.is_contiguous()),
        "device": str(tensor.device),
        "data_ptr": int(tensor.data_ptr()),
        "data_ptr_mod_16": int(tensor.data_ptr() % 16),
    }


def tensor_sha256(tensor: Any) -> str:
    import torch

    raw = tensor.detach().contiguous().view(-1).view(torch.uint8)
    return hashlib.sha256(raw.cpu().numpy().tobytes()).hexdigest()


def source_meta(obj: Any) -> dict[str, str]:
    try:
        source_file = str(inspect.getsourcefile(obj) or inspect.getfile(obj))
    except TypeError:
        source_file = ""
    return {
        "module": getattr(obj, "__module__", ""),
        "qualname": getattr(obj, "__qualname__", getattr(obj, "__name__", "")),
        "source_file": source_file,
        "object_type": type(obj).__qualname__,
    }


def add_graph_cluster_attributes(raw_graph: int, rendered: dict[str, Any]) -> None:
    """Attach the actual captured launch cluster dimensions to kernel nodes."""
    from cuda.bindings import driver as cuda_driver

    count_result = cuda_driver.cuGraphGetNodes(raw_graph, 0)
    if int(count_result[0]) != 0:
        raise RuntimeError(
            f"cuGraphGetNodes(count) failed with CUDA error {int(count_result[0])}"
        )
    node_count = int(count_result[2])
    nodes_result = cuda_driver.cuGraphGetNodes(raw_graph, node_count)
    if int(nodes_result[0]) != 0:
        raise RuntimeError(
            f"cuGraphGetNodes(nodes) failed with CUDA error {int(nodes_result[0])}"
        )
    nodes = nodes_result[1]
    if len(nodes) != len(rendered["nodes"]):
        raise RuntimeError("raw and rendered CUDA graph node counts disagree")

    attribute = (
        cuda_driver.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    )
    for raw_node, item in zip(nodes, rendered["nodes"], strict=True):
        if "KERNEL" not in item["type"]:
            continue
        result = cuda_driver.cuGraphKernelNodeGetAttribute(raw_node, attribute)
        if int(result[0]) != 0:
            raise RuntimeError(
                "cuGraphKernelNodeGetAttribute(cluster) failed with CUDA error "
                f"{int(result[0])}"
            )
        cluster = result[1].clusterDim
        item["cluster"] = [int(cluster.x), int(cluster.y), int(cluster.z)]


def main() -> int:
    os.environ["SGLANG_GLM52_OPT"] = "0"
    os.environ["SGLANG_GLM52_OPT_PROFILE"] = "serving_safe"

    import deep_gemm
    import torch

    from serving_native.contract_v2 import inspect_cuda_graph
    from serving_native.runner import Runtime
    from serving_native.workloads import get_workload
    from sglang.kernels.ops.quantization import fp8_kernel
    from sglang.srt.layers.glm52_opt import dispatch
    from sglang.srt.layers.glm52_opt.context import (
        get_forward_m,
        get_forward_mode,
        get_op_name,
        set_forward_mode,
    )
    from sglang.srt.layers.quantization import fp8_utils
    from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    workload = get_workload("linear_attn_q_b_prefill_m4096")
    runtime = Runtime(workload)
    trace: list[dict[str, Any]] = []
    try:
        packed = runtime.build_inputs()
        p = workload.params
        x_bf16 = torch.randn(
            (p["m"], p["k"]),
            device=runtime.device,
            dtype=torch.bfloat16,
            generator=runtime._generator(4096),
        )
        x_original = x_bf16.clone()
        layer = SimpleNamespace(
            weight=packed["weight_fp8"],
            weight_scale_inv=packed["weight_scale"],
            prefix="model.layers.0.self_attn.q_b_proj",
        )
        method = Fp8LinearMethod(
            Fp8Config(
                is_checkpoint_fp8_serialized=True,
                activation_scheme="dynamic",
                weight_block_size=[128, 128],
            )
        )

        selected_linear = method.w8a8_block_fp8_linear
        selected_leaf = fp8_utils.w8a8_block_fp8_matmul_deepgemm
        selected_deepgemm = fp8_kernel.deep_gemm_fp8_fp8_bf16_nt

        def call_state() -> dict[str, Any]:
            return {
                "op_name": get_op_name(),
                "forward_mode": str(get_forward_mode()),
                "forward_m": get_forward_m(),
                "stream": int(torch.cuda.current_stream().cuda_stream),
                "graph_capture_active": bool(
                    torch.cuda.is_current_stream_capturing()
                ),
            }

        def traced_linear(*args, **kwargs):
            input_tensor = kwargs.get("input", args[0] if args else None)
            trace.append(
                {
                    "stage": "deepgemm_w8a8_block_fp8_linear_with_fallback",
                    **call_state(),
                    "input": tensor_meta(input_tensor),
                    "weight": tensor_meta(kwargs["weight"]),
                    "weight_scale": tensor_meta(kwargs["weight_scale"]),
                    "block_size": list(kwargs["block_size"]),
                    "bias": kwargs.get("bias") is not None,
                }
            )
            return selected_linear(*args, **kwargs)

        def traced_leaf(a, b, a_scale, b_scale, block_size, output_dtype):
            trace.append(
                {
                    "stage": "w8a8_block_fp8_matmul_deepgemm",
                    **call_state(),
                    "A": tensor_meta(a),
                    "B": tensor_meta(b),
                    "As": tensor_meta(a_scale),
                    "Bs": tensor_meta(b_scale),
                    "block_size": list(block_size),
                    "output_dtype": str(output_dtype),
                }
            )
            return selected_leaf(a, b, a_scale, b_scale, block_size, output_dtype)

        def traced_deepgemm(a, a_scale, b, b_scale, out):
            trace.append(
                {
                    "stage": "deep_gemm.fp8_gemm_nt",
                    **call_state(),
                    "A": tensor_meta(a),
                    "As": tensor_meta(a_scale),
                    "B": tensor_meta(b),
                    "Bs": tensor_meta(b_scale),
                    "C": tensor_meta(out),
                    "output_aliases_input": any(
                        out.data_ptr() == value.data_ptr()
                        for value in (a, a_scale, b, b_scale)
                    ),
                    "deep_gemm_module": str(Path(deep_gemm.__file__).resolve()),
                }
            )
            return selected_deepgemm(a, a_scale, b, b_scale, out)

        weight_sha_before = tensor_sha256(layer.weight)
        scale_sha_before = tensor_sha256(layer.weight_scale_inv)
        method.w8a8_block_fp8_linear = traced_linear
        fp8_utils.w8a8_block_fp8_matmul_deepgemm = traced_leaf
        fp8_kernel.deep_gemm_fp8_fp8_bf16_nt = traced_deepgemm
        set_forward_mode(ForwardMode.EXTEND, m=p["m"])
        try:
            eager_output = method.apply(layer, x_bf16)
            torch.cuda.synchronize(runtime.device)
            eager_snapshot = eager_output.clone()

            graph_stream = torch.cuda.Stream(device=runtime.device)
            graph_stream.wait_stream(torch.cuda.current_stream(runtime.device))
            with torch.cuda.stream(graph_stream):
                method.apply(layer, x_bf16)
            graph_stream.synchronize()

            graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(graph, stream=graph_stream):
                graph_output = method.apply(layer, x_bf16)
            graph_stream.synchronize()
            graph_nodes = inspect_cuda_graph(graph.raw_cuda_graph())
            add_graph_cluster_attributes(graph.raw_cuda_graph(), graph_nodes)

            x_bf16.add_(0.25)
            graph_output.fill_(float("nan"))
            with torch.cuda.stream(graph_stream):
                graph.replay()
            graph_stream.synchronize()
            mutated_graph_snapshot = graph_output.clone()
            mutated_eager = method.apply(layer, x_bf16)
            torch.cuda.synchronize(runtime.device)
            mutated_eager_snapshot = mutated_eager.clone()

            x_bf16.copy_(x_original)
            graph_output.fill_(float("nan"))
            with torch.cuda.stream(graph_stream):
                graph.replay()
            graph_stream.synchronize()
            restored_graph_snapshot = graph_output.clone()
        finally:
            set_forward_mode(None, m=None)
            method.w8a8_block_fp8_linear = selected_linear
            fp8_utils.w8a8_block_fp8_matmul_deepgemm = selected_leaf
            fp8_kernel.deep_gemm_fp8_fp8_bf16_nt = selected_deepgemm

        expected_stages = [
            "deepgemm_w8a8_block_fp8_linear_with_fallback",
            "w8a8_block_fp8_matmul_deepgemm",
            "deep_gemm.fp8_gemm_nt",
        ]
        stage_groups = [
            [row["stage"] for row in trace[index : index + 3]]
            for index in range(0, len(trace), 3)
        ]
        if not stage_groups or any(group != expected_stages for group in stage_groups):
            raise RuntimeError(f"unexpected runtime call trace: {stage_groups}")
        if any(row["op_name"] != "q_b_proj" for row in trace):
            raise RuntimeError("attention q_b operation tag was not reached")
        if any(row["forward_mode"] != str(ForwardMode.EXTEND) for row in trace):
            raise RuntimeError("q_b trace did not remain in prefill/EXTEND mode")
        if not any(row["graph_capture_active"] for row in trace):
            raise RuntimeError("q_b projection was not observed during graph capture")
        if graph_nodes["forbidden_nodes"]:
            raise RuntimeError(
                f"stock apply graph has forbidden nodes: {graph_nodes['forbidden_nodes']}"
            )
        target_nodes = [
            node
            for node in graph_nodes["nodes"]
            if "sm100_fp8_fp4_gemm_1d1d_impl" in node.get("kernel", "")
        ]
        if len(target_nodes) != 1:
            raise RuntimeError(
                f"stock apply graph has {len(target_nodes)} target GEMM nodes"
            )
        if target_nodes[0].get("cluster") != [2, 1, 1]:
            raise RuntimeError(
                "stock q_b GEMM did not capture with the required 2x1x1 cluster: "
                f"{target_nodes[0].get('cluster')}"
            )
        quant_nodes = [
            node
            for node in graph_nodes["nodes"]
            if "per_token_group_quant_8bit" in node.get("kernel", "")
        ]
        if len(quant_nodes) != 1 or graph_nodes["node_count"] != 2:
            raise RuntimeError("stock apply graph is not exactly quantizer + q_b GEMM")

        mutated_diff = (
            mutated_graph_snapshot.float() - mutated_eager_snapshot.float()
        ).abs()
        restored_diff = (
            restored_graph_snapshot.float() - eager_snapshot.float()
        ).abs()
        if float(mutated_diff.max().item()) != 0.0:
            raise RuntimeError("mutated graph replay differs from eager apply")
        if float(restored_diff.max().item()) != 0.0:
            raise RuntimeError("restored graph replay differs from eager apply")
        if torch.isnan(mutated_graph_snapshot).any() or torch.isnan(
            restored_graph_snapshot
        ).any():
            raise RuntimeError("poisoned output was not fully overwritten")
        if tensor_sha256(layer.weight) != weight_sha_before:
            raise RuntimeError("checkpoint weight mutated")
        if tensor_sha256(layer.weight_scale_inv) != scale_sha_before:
            raise RuntimeError("packed checkpoint scale mutated")

        registry_hits = dict(getattr(dispatch, "_HIT_COUNTS", {}))
        registry_misses = dict(getattr(dispatch, "_MISS_COUNTS", {}))
        result = {
            "schema_version": 1,
            "evidence_kind": (
                "current-source stock attention q_b prefill Fp8LinearMethod "
                "reachability, packed ABI, and independent apply graph liveness"
            ),
            "limitation": (
                "The production callables and local ABI are reached with "
                "checkpoint-shaped controlled tensors; checkpoint-backed TP8 "
                "serving is unavailable on this four-GPU host."
            ),
            "environment": {
                "SGLANG_GLM52_OPT": os.environ["SGLANG_GLM52_OPT"],
                "SGLANG_GLM52_OPT_PROFILE": os.environ[
                    "SGLANG_GLM52_OPT_PROFILE"
                ],
                "deep_gemm_module": str(Path(deep_gemm.__file__).resolve()),
                "device_name": torch.cuda.get_device_name(0),
                "capability": list(torch.cuda.get_device_capability(0)),
                "sms": torch.cuda.get_device_properties(0).multi_processor_count,
                "deep_gemm_num_sms": deep_gemm.get_num_sms(),
            },
            "workload": {
                "name": workload.name,
                "phase": workload.phase,
                "world_size": workload.world_size,
                "params": dict(workload.params),
            },
            "selected_backend": {
                "linear": source_meta(selected_linear),
                "packed_leaf": source_meta(selected_leaf),
                "deepgemm_entry": source_meta(selected_deepgemm),
            },
            "registry": {
                "hits": registry_hits,
                "misses": registry_misses,
                "untouched": not registry_hits and not registry_misses,
            },
            "caller_input": tensor_meta(x_bf16),
            "checkpoint_weight": tensor_meta(layer.weight),
            "checkpoint_weight_scale": tensor_meta(layer.weight_scale_inv),
            "prequantized_leaf_inputs": {
                key: tensor_meta(value)
                for key, value in packed.items()
                if torch.is_tensor(value)
            },
            "eager_output": tensor_meta(eager_output),
            "graph_output": tensor_meta(graph_output),
            "immutability": {
                "caller_input_restored": tensor_sha256(x_bf16)
                == tensor_sha256(x_original),
                "checkpoint_weight_unchanged": True,
                "packed_weight_scale_unchanged": True,
            },
            "graph_liveness": {
                "mutated_input_changes_output": tensor_sha256(mutated_graph_snapshot)
                != tensor_sha256(eager_snapshot),
                "poison_overwritten": True,
                "mutated_graph_vs_eager_max_abs_diff": float(
                    mutated_diff.max().item()
                ),
                "restored_graph_vs_eager_max_abs_diff": float(
                    restored_diff.max().item()
                ),
            },
            "output_sha256": {
                "eager": tensor_sha256(eager_snapshot),
                "mutated_graph_replay": tensor_sha256(mutated_graph_snapshot),
                "mutated_eager": tensor_sha256(mutated_eager_snapshot),
                "restored_graph_replay": tensor_sha256(restored_graph_snapshot),
            },
            "runtime": {
                "default_stream": int(
                    torch.cuda.default_stream(runtime.device).cuda_stream
                ),
                "graph_stream": int(graph_stream.cuda_stream),
                "graph_stream_is_non_default": int(graph_stream.cuda_stream)
                != int(torch.cuda.default_stream(runtime.device).cuda_stream),
            },
            "graph": graph_nodes,
            "target_graph_node": target_nodes[0],
            "trace": trace,
        }
        if not result["registry"]["untouched"]:
            raise RuntimeError("OPT0 unexpectedly reached the experimental registry")
        if not result["immutability"]["caller_input_restored"]:
            raise RuntimeError("caller input was not restored")
        if not result["graph_liveness"]["mutated_input_changes_output"]:
            raise RuntimeError("graph replay did not consume mutated input")
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
