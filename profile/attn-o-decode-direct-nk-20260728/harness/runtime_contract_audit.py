#!/usr/bin/env python3
"""Minimal single-B200 runtime contract audit before paired V2 measurements."""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _git_head(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        text=True,
    ).strip()


def _tensor_meta(tensor) -> dict[str, Any]:
    return {
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "contiguous": bool(tensor.is_contiguous()),
    }


def _compare(torch, reference, candidate) -> dict[str, Any]:
    torch.cuda.synchronize()
    return {
        "exact": bool(torch.equal(reference, candidate)),
        "allclose": bool(
            torch.allclose(
                reference.float(),
                candidate.float(),
                rtol=2e-2,
                atol=2e-2,
                equal_nan=False,
            )
        ),
        "finite": bool(
            torch.isfinite(reference).all().item()
            and torch.isfinite(candidate).all().item()
        ),
        "shape_equal": tuple(reference.shape) == tuple(candidate.shape),
        "dtype_equal": reference.dtype == candidate.dtype,
        "max_abs": float(
            (reference.float() - candidate.float()).abs().max().item()
        ),
    }


def _allocation_sample(torch, invoke: Callable[[], Any]) -> dict[str, Any]:
    gc.collect()
    torch.cuda.synchronize()
    baseline = int(torch.cuda.memory_allocated())
    torch.cuda.reset_peak_memory_stats()
    output = invoke()
    torch.cuda.synchronize()
    live = int(torch.cuda.memory_allocated())
    peak = int(torch.cuda.max_memory_allocated())
    output_meta = _tensor_meta(output)
    del output
    gc.collect()
    torch.cuda.synchronize()
    residual = int(torch.cuda.memory_allocated())
    return {
        "baseline_bytes": baseline,
        "live_delta_bytes": live - baseline,
        "peak_delta_bytes": peak - baseline,
        "residual_delta_bytes": residual - baseline,
        "output": output_meta,
    }


def _audit_bucket(m: int) -> dict[str, Any]:
    from sglang.srt.layers.glm52_opt.context import (
        attn_o_direct_nk_context,
        get_attn_o_direct_nk_context,
        get_forward_m,
        get_forward_mode,
        set_forward_mode,
    )
    from sglang.srt.layers.quantization import fp8_utils
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    from serving_native.runner import Runtime
    from serving_native.workloads import get_workload

    runtime = Runtime(get_workload(f"linear_attn_o_apply_decode_m{m}"))
    torch = runtime.torch
    inputs = runtime.build_inputs()
    stock_layer = inputs["stock_layer"]
    candidate_layer = inputs["candidate_layer"]

    def stock():
        return stock_layer.quant_method.apply(stock_layer, inputs["x"])

    def candidate(mode=ForwardMode.DECODE):
        with attn_o_direct_nk_context(mode, m):
            return candidate_layer.quant_method.apply(candidate_layer, inputs["x"])

    def audited_mode(mode):
        hits = 0
        direct_original = (
            fp8_utils.deepgemm_w8a8_block_fp8_linear_attn_o_decode_direct_nk
        )

        def counted(*args, **kwargs):
            nonlocal hits
            hits += 1
            return direct_original(*args, **kwargs)

        fp8_utils.deepgemm_w8a8_block_fp8_linear_attn_o_decode_direct_nk = counted
        try:
            reference = stock()
            observed = candidate(mode)
        finally:
            fp8_utils.deepgemm_w8a8_block_fp8_linear_attn_o_decode_direct_nk = (
                direct_original
            )
        comparison = _compare(torch, reference, observed)
        del reference, observed
        return hits, comparison

    previous_mode = get_forward_mode()
    previous_m = get_forward_m()
    set_forward_mode(ForwardMode.EXTEND, 777)
    try:
        decode_hits, eager_compare = audited_mode(ForwardMode.DECODE)
        target_hits, target_compare = audited_mode(ForwardMode.TARGET_VERIFY)
        prefill_hits, prefill_compare = audited_mode(ForwardMode.EXTEND)

        default_stream = torch.cuda.current_stream()
        side_stream = torch.cuda.Stream()
        done = torch.cuda.Event()
        side_stream.wait_stream(default_stream)
        with torch.cuda.stream(side_stream):
            stream_stock = stock()
            stream_candidate = candidate()
            done.record()
        default_stream.wait_event(done)
        done.synchronize()
        stream_compare = _compare(torch, stream_stock, stream_candidate)
        del stream_stock, stream_candidate

        stock_allocation = _allocation_sample(torch, stock)
        candidate_allocation = _allocation_sample(torch, candidate)
        allocation_pass = bool(
            stock_allocation["live_delta_bytes"]
            == candidate_allocation["live_delta_bytes"]
            and candidate_allocation["peak_delta_bytes"]
            <= stock_allocation["peak_delta_bytes"]
            and stock_allocation["residual_delta_bytes"] == 0
            and candidate_allocation["residual_delta_bytes"] == 0
        )

        context_restored = (
            get_attn_o_direct_nk_context() is None
            and get_forward_mode() is ForwardMode.EXTEND
            and get_forward_m() == 777
        )
        runner_is_private = (
            stock_layer.quant_method.w8a8_block_fp8_linear
            is fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback
            and candidate_layer.quant_method.w8a8_block_fp8_linear
            is fp8_utils.deepgemm_w8a8_block_fp8_linear_attn_o_decode_direct_nk_dispatch
            and candidate_layer._glm52_attn_o_decode_direct_nk is True
        )
        result = {
            "shape": {"m": m, "n": 6144, "k": 16384},
            "packed_tensors": {
                "input_bf16": _tensor_meta(inputs["x"]),
                "weight_fp8": _tensor_meta(inputs["weight_fp8"]),
                "weight_scale": _tensor_meta(inputs["weight_scale"]),
            },
            "runner_is_layer_private": runner_is_private,
            "decode": {
                "direct_hit_count": decode_hits,
                "output": eager_compare,
            },
            "target_verify": {
                "direct_hit_count": target_hits,
                "output": target_compare,
                "stock_fallback": target_hits == 0 and target_compare["exact"],
            },
            "prefill": {
                "direct_hit_count": prefill_hits,
                "output": prefill_compare,
                "stock_fallback": prefill_hits == 0 and prefill_compare["exact"],
            },
            "legacy_and_task_context_restored": context_restored,
            "nondefault_stream": {
                "default_stream": int(default_stream.cuda_stream),
                "side_stream": int(side_stream.cuda_stream),
                "distinct": int(default_stream.cuda_stream)
                != int(side_stream.cuda_stream),
                "output": stream_compare,
            },
            "allocation": {
                "stock": stock_allocation,
                "candidate": candidate_allocation,
                "candidate_no_extra": allocation_pass,
            },
        }
        result["pass"] = bool(
            runner_is_private
            and decode_hits == 1
            and eager_compare["exact"]
            and target_hits == 0
            and target_compare["exact"]
            and prefill_hits == 0
            and prefill_compare["exact"]
            and context_restored
            and result["nondefault_stream"]["distinct"]
            and stream_compare["exact"]
            and allocation_pass
        )
        return result
    finally:
        set_forward_mode(previous_mode, previous_m)
        runtime.close()
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    import deep_gemm
    import sglang
    import torch
    from sglang.srt.layers import deep_gemm_wrapper

    root = REPO_ROOT
    sglang_root = Path(sglang.__file__).resolve().parents[2]
    properties = torch.cuda.get_device_properties(0)
    buckets = {str(m): _audit_bucket(m) for m in (16, 32)}
    payload = {
        "schema": "glm52-goal27-runtime-contract-v2",
        "repositories": {
            "kernel_harness": {
                "path": str(root),
                "head": _git_head(root),
            },
            "sglang": {
                "path": str(sglang_root),
                "head": _git_head(sglang_root),
            },
        },
        "environment": {
            key: os.environ.get(key)
            for key in (
                "CUDA_VISIBLE_DEVICES",
                "DG_JIT_CACHE_DIR",
                "SGLANG_DG_CACHE_DIR",
                "TRITON_CACHE_DIR",
                "TORCH_EXTENSIONS_DIR",
                "SGLANG_ENABLE_JIT_DEEPGEMM",
                "SGLANG_JIT_DEEPGEMM_PRECOMPILE",
                "SGLANG_GLM52_OPT",
                "SGLANG_OPT_GLM52_ATTN_O_DECODE_DIRECT_NK",
            )
        },
        "imports": {
            "torch": str(Path(torch.__file__).resolve()),
            "sglang": str(Path(sglang.__file__).resolve()),
            "deep_gemm": str(Path(deep_gemm.__file__).resolve()),
        },
        "device": {
            "name": properties.name,
            "compute_capability": list(torch.cuda.get_device_capability(0)),
            "logical_index": int(torch.cuda.current_device()),
        },
        "build": {
            "enable_jit_deepgemm": bool(deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM),
            "blackwell": bool(deep_gemm_wrapper.DEEPGEMM_BLACKWELL),
            "packed_ue8m0": bool(deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0),
            "compiled_dims_supported": bool(
                deep_gemm_wrapper.DEEPGEMM_SUPPORTS_COMPILED_DIMS
            ),
        },
        "prewarmed_compiled_nk_buckets": [16, 32],
        "buckets": buckets,
    }
    payload["pass"] = bool(
        payload["build"]["enable_jit_deepgemm"]
        and payload["build"]["blackwell"]
        and payload["build"]["packed_ue8m0"]
        and payload["build"]["compiled_dims_supported"]
        and all(bucket["pass"] for bucket in buckets.values())
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"pass": payload["pass"]}, sort_keys=True))
    return 0 if payload["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
