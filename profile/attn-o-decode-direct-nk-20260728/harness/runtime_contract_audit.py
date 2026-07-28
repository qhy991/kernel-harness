#!/usr/bin/env python3
"""Minimal single-B200 runtime contract audit before paired V2 measurements."""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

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

    from serving_native.runner import Runtime, _load_candidate
    from serving_native.workloads import get_workload

    runtime = Runtime(get_workload(f"linear_attn_o_apply_decode_m{m}"))
    torch = runtime.torch
    inputs = runtime.build_inputs()
    stock_layer = inputs["stock_layer"]
    candidate_module = _load_candidate(
        str(Path(__file__).resolve().parent / "compiled_nk_apply_candidate.py")
    )
    if candidate_module is None:
        raise AssertionError("task candidate did not load")
    candidate_layer = candidate_module.get_candidate_layer(inputs, runtime)
    stock_input = inputs["x_bf16"]
    candidate_input = candidate_layer._serving_native_x_bf16

    def stock():
        return stock_layer.quant_method.apply(stock_layer, stock_input)

    def candidate(mode=ForwardMode.DECODE):
        if mode is ForwardMode.DECODE:
            return candidate_module.run(inputs, runtime)
        with attn_o_direct_nk_context(mode, m):
            return candidate_layer.quant_method.apply(candidate_layer, candidate_input)

    def audited_mode(mode):
        hits = 0
        internal_stock_fallbacks = 0
        launches = []
        compiled_original = (
            fp8_utils.w8a8_block_fp8_matmul_deepgemm_compiled_nk
        )
        stock_fallback_original = (
            fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback
        )

        def counted(*args, **kwargs):
            nonlocal hits
            hits += 1
            context = get_attn_o_direct_nk_context()
            launches.append(
                {
                    "symbol": (
                        "sglang.srt.layers.quantization.fp8_utils."
                        "w8a8_block_fp8_matmul_deepgemm_compiled_nk"
                    ),
                    "task_mode": (
                        None if context is None else getattr(context[0], "name", str(context[0]))
                    ),
                    "task_local_m": None if context is None else int(context[1]),
                    "legacy_mode": (
                        None
                        if get_forward_mode() is None
                        else getattr(
                            get_forward_mode(),
                            "name",
                            str(get_forward_mode()),
                        )
                    ),
                    "legacy_m": get_forward_m(),
                    "q_input_data_ptr": int(args[0].data_ptr()),
                    "weight_data_ptr": int(args[1].data_ptr()),
                    "input_scale_data_ptr": int(args[2].data_ptr()),
                    "weight_scale_data_ptr": int(args[3].data_ptr()),
                }
            )
            return compiled_original(*args, **kwargs)

        def counted_stock_fallback(*args, **kwargs):
            nonlocal internal_stock_fallbacks
            internal_stock_fallbacks += 1
            return stock_fallback_original(*args, **kwargs)

        fp8_utils.w8a8_block_fp8_matmul_deepgemm_compiled_nk = counted
        fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback = (
            counted_stock_fallback
        )
        try:
            reference = stock()
            observed = candidate(mode)
        finally:
            fp8_utils.w8a8_block_fp8_matmul_deepgemm_compiled_nk = (
                compiled_original
            )
            fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback = (
                stock_fallback_original
            )
        comparison = _compare(torch, reference, observed)
        del reference, observed
        return hits, launches, internal_stock_fallbacks, comparison

    previous_mode = get_forward_mode()
    previous_m = get_forward_m()
    set_forward_mode(ForwardMode.EXTEND, 777)
    try:
        (
            decode_hits,
            decode_launches,
            decode_internal_stock_fallbacks,
            eager_compare,
        ) = audited_mode(ForwardMode.DECODE)
        (
            target_hits,
            target_launches,
            target_internal_stock_fallbacks,
            target_compare,
        ) = audited_mode(ForwardMode.TARGET_VERIFY)
        (
            prefill_hits,
            prefill_launches,
            prefill_internal_stock_fallbacks,
            prefill_compare,
        ) = audited_mode(ForwardMode.EXTEND)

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
        stock_runner = stock_layer.quant_method.w8a8_block_fp8_linear
        candidate_runner = candidate_layer.quant_method.w8a8_block_fp8_linear
        runner_identity = {
            "layers_distinct": stock_layer is not candidate_layer,
            "methods_distinct": (
                stock_layer.quant_method is not candidate_layer.quant_method
            ),
            "input_shared": (
                stock_input
                is candidate_input
                is inputs["x_bf16"]
                is stock_layer._serving_native_x_bf16
            ),
            "weight_shared": (
                stock_layer.weight
                is candidate_layer.weight
                is inputs["weight_fp8"]
            ),
            "weight_scale_shared": (
                stock_layer.weight_scale_inv
                is candidate_layer.weight_scale_inv
                is inputs["weight_scale"]
            ),
            "stock_runner_is_exact_stock": (
                stock_runner
                is fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback
            ),
            "candidate_runner_is_exact_dispatch": (
                candidate_runner
                is fp8_utils.deepgemm_w8a8_block_fp8_linear_attn_o_decode_direct_nk_dispatch
            ),
            "runner_callables_distinct": candidate_runner is not stock_runner,
            "sm100": bool(fp8_utils._is_sm100_supported),
            "packed_ue8m0": bool(
                fp8_utils.deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
            ),
            "compiled_dims_supported": bool(
                fp8_utils.deep_gemm_wrapper.DEEPGEMM_SUPPORTS_COMPILED_DIMS
            ),
            "candidate_marker": (
                candidate_layer._glm52_attn_o_decode_direct_nk is True
            ),
            "candidate_callable_cached_layer": (
                candidate_module.get_candidate_layer(inputs, runtime)
                is candidate_layer
            ),
            "candidate_callable_has_no_reference_api": (
                "runtime.reference"
                not in Path(candidate_module.__candidate_path__).read_text()
            ),
        }
        runner_identity["pass"] = all(runner_identity.values())
        decode_launch_identity = bool(
            decode_hits == 1
            and len(decode_launches) == 1
            and decode_launches[0]["task_mode"] == "DECODE"
            and decode_launches[0]["task_local_m"] == m
            and decode_launches[0]["legacy_mode"] == "EXTEND"
            and decode_launches[0]["legacy_m"] == 777
            and decode_launches[0]["weight_data_ptr"]
            == int(inputs["weight_fp8"].data_ptr())
            and decode_launches[0]["weight_scale_data_ptr"]
            == int(inputs["weight_scale"].data_ptr())
        )
        result = {
            "shape": {"m": m, "n": 6144, "k": 16384},
            "packed_tensors": {
                "input_bf16": _tensor_meta(inputs["x_bf16"]),
                "weight_fp8": _tensor_meta(inputs["weight_fp8"]),
                "weight_scale": _tensor_meta(inputs["weight_scale"]),
            },
            "runner_identity": runner_identity,
            "runner_contract_pass": runner_identity["pass"],
            "decode": {
                "direct_hit_count": decode_hits,
                "internal_stock_fallback_count": (
                    decode_internal_stock_fallbacks
                ),
                "compiled_nk_launch_identity": decode_launch_identity,
                "compiled_nk_launches": decode_launches,
                "output": eager_compare,
            },
            "target_verify": {
                "direct_hit_count": target_hits,
                "internal_stock_fallback_count": (
                    target_internal_stock_fallbacks
                ),
                "compiled_nk_launches": target_launches,
                "output": target_compare,
                "stock_fallback": (
                    target_hits == 0
                    and target_internal_stock_fallbacks == 1
                    and target_compare["exact"]
                ),
            },
            "prefill": {
                "direct_hit_count": prefill_hits,
                "internal_stock_fallback_count": (
                    prefill_internal_stock_fallbacks
                ),
                "compiled_nk_launches": prefill_launches,
                "output": prefill_compare,
                "stock_fallback": (
                    prefill_hits == 0
                    and prefill_internal_stock_fallbacks == 1
                    and prefill_compare["exact"]
                ),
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
            runner_identity["pass"]
            and decode_hits == 1
            and decode_internal_stock_fallbacks == 0
            and decode_launch_identity
            and eager_compare["exact"]
            and target_hits == 0
            and target_internal_stock_fallbacks == 1
            and not target_launches
            and target_compare["exact"]
            and prefill_hits == 0
            and prefill_internal_stock_fallbacks == 1
            and not prefill_launches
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
    from sglang.srt.layers.deep_gemm_wrapper import compile_utils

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
        "compiled_nk_cache_identity": {
            "kernel_type": (
                compile_utils.DeepGemmKernelType.GEMM_NT_F8F8BF16_COMPILED_NK.name
            ),
            "distinct_from_stock": (
                compile_utils.DeepGemmKernelType.GEMM_NT_F8F8BF16_COMPILED_NK
                != compile_utils.DeepGemmKernelType.GEMM_NT_F8F8BF16
            ),
            "compiled_dims": "nk",
            "n": 6144,
            "k": 16384,
            "m_buckets": [16, 32],
        },
        "prewarmed_compiled_nk_buckets": [16, 32],
        "buckets": buckets,
    }
    payload["pass"] = bool(
        payload["build"]["enable_jit_deepgemm"]
        and payload["build"]["blackwell"]
        and payload["build"]["packed_ue8m0"]
        and payload["build"]["compiled_dims_supported"]
        and payload["compiled_nk_cache_identity"]["distinct_from_stock"]
        and payload["compiled_nk_cache_identity"]["kernel_type"]
        == "GEMM_NT_F8F8BF16_COMPILED_NK"
        and payload["compiled_nk_cache_identity"]["compiled_dims"] == "nk"
        and payload["compiled_nk_cache_identity"]["m_buckets"] == [16, 32]
        and all(bucket["pass"] for bucket in buckets.values())
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"pass": payload["pass"]}, sort_keys=True))
    return 0 if payload["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
