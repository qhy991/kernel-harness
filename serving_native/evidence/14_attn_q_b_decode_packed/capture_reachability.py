#!/usr/bin/env python3
"""Capture the production-shaped q_b projection path for M=16 and M=32.

The fixed serving-native benchmarks time the packed GEMM leaf.  This companion
trace proves how the leaf is reached from Fp8LinearMethod, what packed UE8M0
layouts it receives, which op/phase bucket is active, and that the same path can
be captured and replayed by a CUDA graph.
"""

from __future__ import annotations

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


def source_meta(obj: Any) -> dict[str, str]:
    try:
        source_file = str(inspect.getsourcefile(obj) or inspect.getfile(obj))
    except TypeError:
        # torch.library custom ops are OpOverloadPacket objects rather than
        # Python functions.  Their registered namespace/name is still useful
        # reachability evidence, but inspect cannot associate them with a file.
        source_file = ""
    return {
        "module": getattr(obj, "__module__", ""),
        "qualname": getattr(obj, "__qualname__", getattr(obj, "__name__", "")),
        "source_file": source_file,
        "object_type": type(obj).__qualname__,
    }


def main() -> int:
    os.environ["SGLANG_GLM52_OPT"] = "0"
    os.environ["SGLANG_GLM52_OPT_PROFILE"] = "serving_safe"

    import deep_gemm
    import torch

    from serving_native.runner import Runtime
    from serving_native.workloads import get_workload
    from sglang.kernels.ops.quantization import fp8_kernel
    from sglang.srt.layers.glm52_opt.context import (
        get_forward_m,
        get_forward_mode,
        get_op_name,
        set_forward_mode,
    )
    from sglang.srt.layers.quantization import fp8_utils
    from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    rows: list[dict[str, Any]] = []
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

            def traced_leaf(A, B, As, Bs, block_size, output_dtype):
                trace.append(
                    {
                        "stage": "w8a8_block_fp8_matmul_deepgemm",
                        **call_state(),
                        "A": tensor_meta(A),
                        "B": tensor_meta(B),
                        "As": tensor_meta(As),
                        "Bs": tensor_meta(Bs),
                        "block_size": list(block_size),
                        "output_dtype": str(output_dtype),
                    }
                )
                return selected_leaf(A, B, As, Bs, block_size, output_dtype)

            def traced_deepgemm(A, As, B, Bs, C):
                trace.append(
                    {
                        "stage": "deep_gemm.fp8_gemm_nt",
                        **call_state(),
                        "A": tensor_meta(A),
                        "As": tensor_meta(As),
                        "B": tensor_meta(B),
                        "Bs": tensor_meta(Bs),
                        "C": tensor_meta(C),
                        "output_aliases_input": any(
                            C.data_ptr() == tensor.data_ptr()
                            for tensor in (A, As, B, Bs)
                        ),
                        "deep_gemm_module": str(Path(deep_gemm.__file__).resolve()),
                    }
                )
                return selected_deepgemm(A, As, B, Bs, C)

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
                    # A second eager call on the capture stream primes any
                    # stream-local state before graph capture.
                    method.apply(layer, x_bf16)
                torch.cuda.current_stream(runtime.device).wait_stream(graph_stream)
                torch.cuda.synchronize(runtime.device)

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=graph_stream):
                    graph_output = method.apply(layer, x_bf16)
                graph.replay()
                torch.cuda.synchronize(runtime.device)
                graph_snapshot = graph_output.clone()
                graph.replay()
                torch.cuda.synchronize(runtime.device)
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
                raise RuntimeError("q_b projection was not observed during CUDA graph capture")

            rows.append(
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
                            torch.cuda.current_stream(runtime.device).cuda_stream
                        ),
                        "graph_stream": int(graph_stream.cuda_stream),
                    },
                    "selected_backend": {
                        "linear": source_meta(selected_linear),
                        "packed_leaf": source_meta(selected_leaf),
                        "deepgemm_entry": source_meta(selected_deepgemm),
                    },
                    "caller_input": tensor_meta(x_bf16),
                    "checkpoint_weight": tensor_meta(layer.weight),
                    "checkpoint_weight_scale": tensor_meta(layer.weight_scale_inv),
                    "prequantized_serving_native_inputs": {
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
                    "trace": trace,
                }
            )
        finally:
            runtime.close()

    result = {
        "schema_version": 1,
        "evidence_kind": "production-shaped runtime and CUDA-graph call trace",
        "limitation": (
            "Exact production callables and rank-local ABI with graph capture/replay; "
            "the full GLM-5.2 checkpoint and TP8 server are not loaded by this trace."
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
        "buckets": rows,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
