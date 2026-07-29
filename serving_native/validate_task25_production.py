#!/usr/bin/env python3
"""Trace Task-25 automatic dispatch through the production SGLang helper."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SGLANG_ROOT = REPO_ROOT.parent / "sglang"
if str(SGLANG_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(SGLANG_ROOT / "python"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving_native.contract_v2 import profile_cuda_callable, utc_now


def _set_dispatch(*, enabled: bool, variant: str = "") -> None:
    os.environ["SGLANG_GLM52_OPT"] = "1" if enabled else "0"
    os.environ["SGLANG_GLM52_OPT_PROFILE"] = "task25_swiglu_quant"
    os.environ["SGLANG_GLM52_OPT_OPS"] = "moe_swiglu_quant"
    os.environ["SGLANG_GLM52_SWIGLU_QUANT_VARIANT"] = variant
    # Production workers choose once at startup.  This validator deliberately
    # exercises several startup configurations in one process.
    from sglang.srt.layers.glm52_opt.config import swiglu_quant_variant

    swiglu_quant_variant.cache_clear()


def _make_inputs(torch):
    gateup = torch.randn(
        (32, 1024, 4096),
        device="cuda",
        dtype=torch.bfloat16,
    )
    counts_cpu = [4] * 32
    masked_m = torch.tensor(counts_cpu, device="cuda", dtype=torch.int32)
    return gateup, masked_m


def _assert_abi(torch, result) -> dict[str, Any]:
    output, scale = result
    observed = {
        "output_shape": list(output.shape),
        "output_stride": list(output.stride()),
        "output_dtype": str(output.dtype),
        "scale_shape": list(scale.shape),
        "scale_stride": list(scale.stride()),
        "scale_dtype": str(scale.dtype),
        "distinct_storage": (
            output.untyped_storage().data_ptr()
            != scale.untyped_storage().data_ptr()
        ),
    }
    expected = {
        "output_shape": [32, 1024, 2048],
        "output_stride": [2097152, 2048, 1],
        "output_dtype": "torch.float8_e4m3fn",
        "scale_shape": [32, 1024, 4],
        "scale_stride": [4096, 1, 1024],
        "scale_dtype": "torch.int32",
        "distinct_storage": True,
    }
    if observed != expected:
        raise AssertionError(f"production helper ABI mismatch: {observed}")
    return observed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    os.environ["SGLANG_MASKED_GEMM_FAST_ACT"] = "0"
    os.environ["SGLANG_OPT_USE_JIT_EP_ACTIVATION"] = "1"
    os.environ["SGLANG_DEEPGEMM_PDL"] = "1"

    import torch
    import sglang.srt.layers.glm52_opt.swiglu_quant as swiglu_quant
    import sglang.srt.layers.moe.moe_runner.deep_gemm as deep_gemm

    gateup, masked_m = _make_inputs(torch)
    original_candidate = swiglu_quant.maybe_silu_mul_quant_packed
    original_stock = deep_gemm.silu_and_mul_masked_post_quant
    counts = {"candidate": 0, "stock": 0}

    def candidate_probe(*call_args, **call_kwargs):
        counts["candidate"] += 1
        return original_candidate(*call_args, **call_kwargs)

    def stock_probe(*call_args, **call_kwargs):
        counts["stock"] += 1
        return original_stock(*call_args, **call_kwargs)

    swiglu_quant.maybe_silu_mul_quant_packed = candidate_probe
    deep_gemm.silu_and_mul_masked_post_quant = stock_probe

    def invoke(routed_m: int | None = 16):
        return deep_gemm._varlen_deep_gemm_silu_mul_quant(
            gateup,
            masked_m,
            group_size=128,
            topk=8,
            num_real_tokens=None,
            routed_num_real_tokens=routed_m,
        )

    result: dict[str, Any] = {
        "schema_version": 1,
        "kind": "glm52_task25_production_dispatch_trace",
        "started_utc": utc_now(),
    }
    try:
        _set_dispatch(enabled=False)
        before = dict(counts)
        stock_result = invoke()
        torch.cuda.synchronize()
        after = dict(counts)
        if after["candidate"] - before["candidate"] != 0:
            raise AssertionError("default-off path entered Task-25 candidate")
        if after["stock"] - before["stock"] != 1:
            raise AssertionError("default-off path did not call stock exactly once")
        result["default_off"] = {
            "status": "pass",
            "candidate_calls": 0,
            "stock_calls": 1,
            "abi": _assert_abi(torch, stock_result),
            "profile": profile_cuda_callable(torch, invoke),
        }

        _set_dispatch(enabled=True, variant="cuda_valid_cta")
        before = dict(counts)
        candidate_result = invoke()
        torch.cuda.synchronize()
        after = dict(counts)
        if after["candidate"] - before["candidate"] != 1:
            raise AssertionError("armed path did not enter candidate exactly once")
        if after["stock"] - before["stock"] != 0:
            raise AssertionError("armed candidate path also called stock")
        result["armed_exact_bucket"] = {
            "status": "pass",
            "candidate_calls": 1,
            "stock_calls": 0,
            "abi": _assert_abi(torch, candidate_result),
            "profile": profile_cuda_callable(torch, invoke),
        }

        before = dict(counts)
        fallback_result = invoke(routed_m=64)
        torch.cuda.synchronize()
        after = dict(counts)
        if after["candidate"] - before["candidate"] != 1:
            raise AssertionError("unsupported automatic request skipped eligibility")
        if after["stock"] - before["stock"] != 1:
            raise AssertionError("unsupported automatic request did not use stock")
        result["unsupported_automatic"] = {
            "status": "pass",
            "candidate_eligibility_calls": 1,
            "stock_calls": 1,
            "fallback_before_candidate_launch": True,
            "abi": _assert_abi(torch, fallback_result),
        }

        def candidate_error(*call_args, **call_kwargs):
            counts["candidate"] += 1
            raise RuntimeError("intentional Task-25 post-selection failure")

        swiglu_quant.maybe_silu_mul_quant_packed = candidate_error
        before = dict(counts)
        error = None
        try:
            invoke()
        except RuntimeError as exc:
            error = str(exc)
        after = dict(counts)
        if error != "intentional Task-25 post-selection failure":
            raise AssertionError(f"candidate error did not propagate: {error!r}")
        if after["candidate"] - before["candidate"] != 1:
            raise AssertionError("candidate error probe did not execute exactly once")
        if after["stock"] - before["stock"] != 0:
            raise AssertionError("production helper retried stock after candidate error")
        result["post_selection_error"] = {
            "status": "pass",
            "error": error,
            "candidate_calls": 1,
            "stock_calls_after_error": 0,
        }
    finally:
        swiglu_quant.maybe_silu_mul_quant_packed = original_candidate
        deep_gemm.silu_and_mul_masked_post_quant = original_stock

    result["status"] = "pass"
    result["finished_utc"] = utc_now()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.output)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
