#!/usr/bin/env python3
"""Capture Task 10's stock indexer.wq_b apply route and packed ABI."""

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
        "contiguous": bool(tensor.is_contiguous()),
        "device": str(tensor.device),
        "data_ptr": int(tensor.data_ptr()),
        "storage_offset": int(tensor.storage_offset()),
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
    }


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
        prefix_to_op_name,
        set_forward_mode,
    )
    from sglang.srt.layers.quantization import fp8_utils
    from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    preflight_stream = torch.cuda.Stream()
    preflight_value = torch.zeros((1,), device="cuda")
    preflight_graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(preflight_graph, stream=preflight_stream):
        preflight_value.add_(1)
    preflight_stream.synchronize()
    if inspect_cuda_graph(preflight_graph.raw_cuda_graph())["node_count"] != 1:
        raise RuntimeError("raw graph inspection preflight failed")

    hits_before = dict(getattr(dispatch, "_HIT_COUNTS", {}))
    misses_before = dict(getattr(dispatch, "_MISS_COUNTS", {}))
    buckets: list[dict[str, Any]] = []
    for m in (16, 32):
        workload = get_workload(f"linear_indexer_wq_b_decode_m{m}")
        runtime = Runtime(workload)
        trace: list[dict[str, Any]] = []
        try:
            packed = runtime.build_inputs()
            x_bf16 = torch.randn(
                (m, 2048),
                device=runtime.device,
                dtype=torch.bfloat16,
                generator=runtime._generator(100 + m),
            )
            prefix = "model.layers.3.self_attn.indexer.wq_b"
            layer = SimpleNamespace(
                weight=packed["weight_fp8"],
                weight_scale_inv=packed["weight_scale"],
                prefix=prefix,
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

            def state() -> dict[str, Any]:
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
                tensor = kwargs.get("input", args[0] if args else None)
                trace.append(
                    {
                        "stage": "deepgemm_w8a8_block_fp8_linear_with_fallback",
                        **state(),
                        "input": tensor_meta(tensor),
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
                        **state(),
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
                        **state(),
                        "A": tensor_meta(a),
                        "As": tensor_meta(a_scale),
                        "B": tensor_meta(b),
                        "Bs": tensor_meta(b_scale),
                        "C": tensor_meta(out),
                        "output_aliases_inputs": any(
                            out.data_ptr() == value.data_ptr()
                            for value in (a, a_scale, b, b_scale)
                        ),
                    }
                )
                return selected_deepgemm(a, a_scale, b, b_scale, out)

            method.w8a8_block_fp8_linear = traced_linear
            fp8_utils.w8a8_block_fp8_matmul_deepgemm = traced_leaf
            fp8_kernel.deep_gemm_fp8_fp8_bf16_nt = traced_deepgemm
            set_forward_mode(ForwardMode.DECODE, m=m)
            try:
                eager = method.apply(layer, x_bf16)
                torch.cuda.synchronize()
                eager_snapshot = eager.clone()

                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    method.apply(layer, x_bf16)
                stream.synchronize()
                graph = torch.cuda.CUDAGraph(keep_graph=True)
                with torch.cuda.graph(graph, stream=stream):
                    graph_output = method.apply(layer, x_bf16)
                stream.synchronize()
                graph_nodes = inspect_cuda_graph(graph.raw_cuda_graph())
                with torch.cuda.stream(stream):
                    graph.replay()
                stream.synchronize()
                graph_first = graph_output.clone()
                with torch.cuda.stream(stream):
                    graph.replay()
                stream.synchronize()
                graph_second = graph_output.clone()
            finally:
                set_forward_mode(None, m=None)
                method.w8a8_block_fp8_linear = selected_linear
                fp8_utils.w8a8_block_fp8_matmul_deepgemm = selected_leaf
                fp8_kernel.deep_gemm_fp8_fp8_bf16_nt = selected_deepgemm

            expected = [
                "deepgemm_w8a8_block_fp8_linear_with_fallback",
                "w8a8_block_fp8_matmul_deepgemm",
                "deep_gemm.fp8_gemm_nt",
            ]
            groups = [
                [row["stage"] for row in trace[index : index + 3]]
                for index in range(0, len(trace), 3)
            ]
            if not groups or any(group != expected for group in groups):
                raise RuntimeError(f"unexpected call trace: {groups}")
            if any(row["op_name"] != "index_q_upproj" for row in trace):
                raise RuntimeError("indexer.wq_b was not tagged index_q_upproj")
            if any(row["forward_m"] != m for row in trace):
                raise RuntimeError("forward M bucket was not preserved")
            target_nodes = [
                node
                for node in graph_nodes["nodes"]
                if "sm100_fp8_fp4_gemm_1d1d_impl" in node.get("kernel", "")
            ]
            if len(target_nodes) != 1 or graph_nodes["forbidden_nodes"]:
                raise RuntimeError("stock graph target identity failed")

            buckets.append(
                {
                    "workload": {
                        "name": workload.name,
                        "params": dict(workload.params),
                        "phase": workload.phase,
                    },
                    "prefix": prefix,
                    "prefix_mapping": prefix_to_op_name(prefix),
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
                    "runtime": {
                        "device": str(runtime.device),
                        "default_stream": int(
                            torch.cuda.default_stream().cuda_stream
                        ),
                        "graph_stream": int(stream.cuda_stream),
                        "graph_stream_is_non_default": int(stream.cuda_stream)
                        != int(torch.cuda.default_stream().cuda_stream),
                    },
                    "selected_backend": {
                        "linear": source_meta(selected_linear),
                        "packed_leaf": source_meta(selected_leaf),
                        "deepgemm_entry": source_meta(selected_deepgemm),
                    },
                    "caller_input": tensor_meta(x_bf16),
                    "checkpoint_weight": tensor_meta(layer.weight),
                    "checkpoint_weight_scale": tensor_meta(
                        layer.weight_scale_inv
                    ),
                    "prequantized_leaf_inputs": {
                        key: tensor_meta(value)
                        for key, value in packed.items()
                        if torch.is_tensor(value)
                    },
                    "eager_output": tensor_meta(eager),
                    "graph_output": tensor_meta(graph_output),
                    "output_storage_is_caller_distinct": all(
                        eager.data_ptr() != value.data_ptr()
                        for value in packed.values()
                        if torch.is_tensor(value)
                    ),
                    "graph_eager_max_abs_diff": float(
                        (eager_snapshot.float() - graph_first.float())
                        .abs()
                        .max()
                        .item()
                    ),
                    "graph_replay_max_abs_diff": float(
                        (graph_first.float() - graph_second.float())
                        .abs()
                        .max()
                        .item()
                    ),
                    "output_sha256": {
                        "eager": tensor_sha256(eager_snapshot),
                        "graph_first": tensor_sha256(graph_first),
                        "graph_second": tensor_sha256(graph_second),
                    },
                    "graph": graph_nodes,
                    "target_graph_node": target_nodes[0],
                    "trace": trace,
                }
            )
        finally:
            runtime.close()

    hits_after = dict(getattr(dispatch, "_HIT_COUNTS", {}))
    misses_after = dict(getattr(dispatch, "_MISS_COUNTS", {}))
    result = {
        "schema_version": 1,
        "kind": "Task 10 stock indexer.wq_b apply reachability and packed ABI",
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
            "hits_before": hits_before,
            "hits_after": hits_after,
            "misses_before": misses_before,
            "misses_after": misses_after,
            "unchanged": hits_before == hits_after and misses_before == misses_after,
        },
        "buckets": buckets,
    }
    if not result["global_registry"]["unchanged"]:
        raise RuntimeError("OPT0 unexpectedly reached the archived registry")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
