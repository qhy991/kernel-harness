#!/usr/bin/env python3
"""Capture Task 03's current stock q_b apply path without performance timing."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any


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
    raw = tensor.detach().contiguous().view(-1).view(__import__("torch").uint8)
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


def main() -> int:
    # The stock arm is explicit. This trace must never resolve the global
    # experimental GLM52 registry or an archived FP32-scale candidate.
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

    # Load the CUDA graph inspection bindings outside every audited capture.
    preflight_stream = torch.cuda.Stream()
    preflight_value = torch.zeros((1,), device="cuda")
    preflight_graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(preflight_graph, stream=preflight_stream):
        preflight_value.add_(1)
    preflight_stream.synchronize()
    if inspect_cuda_graph(preflight_graph.raw_cuda_graph())["node_count"] != 1:
        raise RuntimeError("CUDA graph inspection preflight did not capture one node")

    registry_hits_before = dict(getattr(dispatch, "_HIT_COUNTS", {}))
    registry_misses_before = dict(getattr(dispatch, "_MISS_COUNTS", {}))
    buckets: list[dict[str, Any]] = []
    for m in (16, 32):
        workload = get_workload(f"linear_attn_q_b_decode_m{m}")
        runtime = Runtime(workload)
        trace: list[dict[str, Any]] = []
        try:
            packed = runtime.build_inputs()
            p = workload.params
            x_bf16 = torch.randn(
                (p["m"], p["k"]),
                device=runtime.device,
                dtype=torch.bfloat16,
                generator=runtime._generator(100 + m),
            )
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
                return selected_leaf(
                    a, b, a_scale, b_scale, block_size, output_dtype
                )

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

            method.w8a8_block_fp8_linear = traced_linear
            fp8_utils.w8a8_block_fp8_matmul_deepgemm = traced_leaf
            fp8_kernel.deep_gemm_fp8_fp8_bf16_nt = traced_deepgemm
            set_forward_mode(ForwardMode.DECODE, m=m)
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

                with torch.cuda.stream(graph_stream):
                    graph.replay()
                graph_stream.synchronize()
                graph_snapshot = graph_output.clone()
                with torch.cuda.stream(graph_stream):
                    graph.replay()
                graph_stream.synchronize()
                graph_replay_snapshot = graph_output.clone()
            finally:
                set_forward_mode(None, m=None)
                method.w8a8_block_fp8_linear = selected_linear
                fp8_utils.w8a8_block_fp8_matmul_deepgemm = selected_leaf
                fp8_kernel.deep_gemm_fp8_fp8_bf16_nt = selected_deepgemm

            stage_groups = [
                [row["stage"] for row in trace[index : index + 3]]
                for index in range(0, len(trace), 3)
            ]
            expected_stages = [
                "deepgemm_w8a8_block_fp8_linear_with_fallback",
                "w8a8_block_fp8_matmul_deepgemm",
                "deep_gemm.fp8_gemm_nt",
            ]
            if not stage_groups or any(group != expected_stages for group in stage_groups):
                raise RuntimeError(f"unexpected runtime call trace: {stage_groups}")
            if any(row["op_name"] != "q_b_proj" for row in trace):
                raise RuntimeError(f"q_b tag missing in runtime trace: {trace}")
            if not any(row["graph_capture_active"] for row in trace):
                raise RuntimeError("q_b projection not observed during graph capture")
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

            buckets.append(
                {
                    "workload": {
                        "name": workload.name,
                        "phase": workload.phase,
                        "world_size": workload.world_size,
                        "params": dict(workload.params),
                    },
                    "runtime": {
                        "rank": runtime.rank,
                        "world_size": runtime.world_size,
                        "device": str(runtime.device),
                        "default_stream": int(
                            torch.cuda.default_stream(runtime.device).cuda_stream
                        ),
                        "graph_stream": int(graph_stream.cuda_stream),
                        "graph_stream_is_non_default": int(graph_stream.cuda_stream)
                        != int(
                            torch.cuda.default_stream(runtime.device).cuda_stream
                        ),
                    },
                    "selected_backend": {
                        "linear": source_meta(selected_linear),
                        "packed_leaf": source_meta(selected_leaf),
                        "deepgemm_entry": source_meta(selected_deepgemm),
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
                    "graph_eager_max_abs_diff": float(
                        (eager_snapshot.float() - graph_snapshot.float())
                        .abs()
                        .max()
                        .item()
                    ),
                    "graph_replay_max_abs_diff": float(
                        (graph_snapshot.float() - graph_replay_snapshot.float())
                        .abs()
                        .max()
                        .item()
                    ),
                    "output_sha256": {
                        "eager": tensor_sha256(eager_snapshot),
                        "graph_first_replay": tensor_sha256(graph_snapshot),
                        "graph_second_replay": tensor_sha256(graph_replay_snapshot),
                    },
                    "graph": graph_nodes,
                    "target_graph_node": target_nodes[0],
                    "trace": trace,
                }
            )
        finally:
            runtime.close()

    registry_hits_after = dict(getattr(dispatch, "_HIT_COUNTS", {}))
    registry_misses_after = dict(getattr(dispatch, "_MISS_COUNTS", {}))
    result = {
        "schema_version": 1,
        "evidence_kind": (
            "current-source stock q_b Fp8LinearMethod reachability, packed ABI, "
            "and raw CUDA graph nodes; no performance timing"
        ),
        "limitation": (
            "Production callables and rank-local ABI are reached with synthetic "
            "checkpoint-shaped tensors. No usable GLM-5.2 checkpoint or TP8 server "
            "lane is available on this host."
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
        "global_registry": {
            "hits_before": registry_hits_before,
            "hits_after": registry_hits_after,
            "misses_before": registry_misses_before,
            "misses_after": registry_misses_after,
            "unchanged": registry_hits_before == registry_hits_after
            and registry_misses_before == registry_misses_after,
        },
        "buckets": buckets,
    }
    if not result["global_registry"]["unchanged"]:
        raise RuntimeError("SGLANG_GLM52_OPT=0 unexpectedly reached the registry")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
