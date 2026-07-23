#!/usr/bin/env python3
"""Capture the production-shaped Fp8LinearMethod -> packed DeepGEMM path.

This is runtime evidence for the exact rank-local O-projection ABI.  It uses
the production SGLang methods and backend dispatcher, while constructing only
the tensors needed by the isolated call rather than loading the full model.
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
        "data_ptr_mod_16": int(tensor.data_ptr() % 16),
    }


def source_meta(obj: Any) -> dict[str, str]:
    try:
        source_file = str(inspect.getsourcefile(obj) or inspect.getfile(obj))
    except (OSError, TypeError):
        module = inspect.getmodule(obj)
        source_file = str(getattr(module, "__file__", "") or "<native operator>")
    return {
        "module": getattr(obj, "__module__", ""),
        "qualname": getattr(obj, "__qualname__", getattr(obj, "__name__", "")),
        "source_file": source_file,
        "repr": repr(obj),
    }


def main() -> int:
    os.environ["SGLANG_GLM52_OPT"] = "0"
    os.environ["SGLANG_GLM52_OPT_PROFILE"] = "serving_safe"

    import deep_gemm
    import torch

    from serving_native.runner import Runtime
    from serving_native.workloads import get_workload
    from sglang.kernels.ops.quantization import fp8_kernel
    from sglang.srt.layers.quantization import fp8_utils
    from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod

    workload = get_workload("linear_attn_o_prefill_m4096")
    runtime = Runtime(workload)
    trace: list[dict[str, Any]] = []
    try:
        # SGLang worker startup calls update_deep_gemm_config() after assigning
        # the device.  Its production default is SGLANG_DEEPGEMM_PDL=1.  The
        # standalone serving-native Runtime intentionally does not construct a
        # ServerArgs object, so reproduce that worker-side state explicitly.
        deep_gemm.set_pdl(True)
        packed = runtime.build_inputs()
        p = workload.params
        x_bf16 = torch.randn(
            (p["m"], p["k"]),
            device=runtime.device,
            dtype=torch.bfloat16,
            generator=runtime._generator(101),
        )
        layer = SimpleNamespace(
            weight=packed["weight_fp8"],
            weight_scale_inv=packed["weight_scale"],
            prefix="model.layers.0.self_attn.o_proj",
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

        def traced_linear(*args, **kwargs):
            input_tensor = kwargs.get("input", args[0] if args else None)
            trace.append(
                {
                    "stage": "deepgemm_w8a8_block_fp8_linear_with_fallback",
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
                    "A": tensor_meta(A),
                    "As": tensor_meta(As),
                    "B": tensor_meta(B),
                    "Bs": tensor_meta(Bs),
                    "C": tensor_meta(C),
                    "deep_gemm_module": str(Path(deep_gemm.__file__).resolve()),
                }
            )
            return selected_deepgemm(A, As, B, Bs, C)

        method.w8a8_block_fp8_linear = traced_linear
        fp8_utils.w8a8_block_fp8_matmul_deepgemm = traced_leaf
        fp8_kernel.deep_gemm_fp8_fp8_bf16_nt = traced_deepgemm
        try:
            output = method.apply(layer, x_bf16)
            torch.cuda.synchronize(runtime.device)
        finally:
            method.w8a8_block_fp8_linear = selected_linear
            fp8_utils.w8a8_block_fp8_matmul_deepgemm = selected_leaf
            fp8_kernel.deep_gemm_fp8_fp8_bf16_nt = selected_deepgemm

        result = {
            "schema_version": 1,
            "evidence_kind": "production-shaped runtime call trace",
            "limitation": (
                "Exact production callables and rank-local ABI; no full model "
                "checkpoint or TP8 request is loaded by this trace."
            ),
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
                "current_stream": int(torch.cuda.current_stream().cuda_stream),
                "graph_capture_active": bool(torch.cuda.is_current_stream_capturing()),
                "deep_gemm_pdl": bool(deep_gemm.get_pdl()),
                "deep_gemm_num_sms": int(deep_gemm.get_num_sms()),
                "SGLANG_GLM52_OPT": os.environ["SGLANG_GLM52_OPT"],
                "SGLANG_GLM52_OPT_PROFILE": os.environ[
                    "SGLANG_GLM52_OPT_PROFILE"
                ],
            },
            "selected_backend": {
                "linear": source_meta(selected_linear),
                "packed_leaf": source_meta(selected_leaf),
                "deepgemm_entry": source_meta(selected_deepgemm),
            },
            "caller_input": tensor_meta(x_bf16),
            "checkpoint_weight": tensor_meta(layer.weight),
            "checkpoint_weight_scale": tensor_meta(layer.weight_scale_inv),
            "output": tensor_meta(output),
            "trace": trace,
        }
        if [row["stage"] for row in trace] != [
            "deepgemm_w8a8_block_fp8_linear_with_fallback",
            "w8a8_block_fp8_matmul_deepgemm",
            "deep_gemm.fp8_gemm_nt",
        ]:
            raise RuntimeError(f"unexpected runtime call trace: {trace}")
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
