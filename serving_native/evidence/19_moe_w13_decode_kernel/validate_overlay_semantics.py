#!/usr/bin/env python3
"""Validate W13 overlay masking, numerics, and CUDA graph replay."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import torch

from serving_native.runner import Runtime
from serving_native.workloads import get_workload


HERE = Path(__file__).resolve().parent
HARNESS_ROOT = HERE.parents[2]
CANDIDATE_PATH = (
    HARNESS_ROOT / "serving_native" / "candidates" / "moe_w13_deepgemm_overlay.py"
)


def _load_candidate():
    spec = importlib.util.spec_from_file_location("w13_overlay_semantics", CANDIDATE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {CANDIDATE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _stock_launch(inputs: dict[str, Any]) -> None:
    import deep_gemm

    deep_gemm.fp8_m_grouped_gemm_nt_masked(
        (inputs["activation_fp8"], inputs["activation_scale"]),
        (inputs["weight_fp8"], inputs["weight_scale"]),
        inputs["out"],
        inputs["masked_m"],
        inputs["expected_m"],
        recipe_a=inputs["recipe_a"],
        recipe_b=inputs["recipe_b"],
        compiled_dims="nk",
        disable_ue8m0_cast=True,
    )


def _valid_stats(
    reference: torch.Tensor, candidate: torch.Tensor, masked_m: torch.Tensor
) -> dict[str, Any]:
    from deep_gemm.testing import calc_diff

    max_abs = 0.0
    exact = True
    calc_diffs: list[float] = []
    anomaly_count = 0
    valid_elements = 0
    for expert, count in enumerate(masked_m.tolist()):
        if count == 0:
            continue
        ref = reference[expert, :count]
        cand = candidate[expert, :count]
        valid_elements += ref.numel()
        anomaly_count += int((~torch.isfinite(cand)).sum().item())
        max_abs = max(max_abs, float((ref.float() - cand.float()).abs().max().item()))
        exact = exact and bool(torch.equal(ref, cand))
        calc_diffs.append(float(calc_diff(cand, ref)))
    return {
        "valid_elements": valid_elements,
        "candidate_anomaly_count": anomaly_count,
        "exact_equal": exact,
        "max_abs": max_abs,
        "max_calc_diff": max(calc_diffs, default=0.0),
        "allclose_rtol_2e_2_atol_2e_2": all(
            torch.allclose(
                reference[expert, :count].float(),
                candidate[expert, :count].float(),
                rtol=2e-2,
                atol=2e-2,
                equal_nan=False,
            )
            for expert, count in enumerate(masked_m.tolist())
            if count
        ),
    }


def _padding_stats(output: torch.Tensor, masked_m: torch.Tensor) -> dict[str, Any]:
    """Inspect the first 32-row tile; rows outside masked_m are API padding."""

    padding = []
    for expert, count in enumerate(masked_m.tolist()):
        if count >= 32:
            continue
        region = output[expert, count:32]
        padding.append(region)
    if not padding:
        return {"elements": 0, "nan_elements": 0, "finite_elements": 0}
    merged = torch.cat([item.reshape(-1) for item in padding])
    return {
        "elements": merged.numel(),
        "nan_elements": int(torch.isnan(merged).sum().item()),
        "finite_elements": int(torch.isfinite(merged).sum().item()),
        "contract": "rows >= masked_m are ignored by the masked-GEMM ABI",
    }


def _mask_cases(fixed: torch.Tensor) -> dict[str, torch.Tensor]:
    cases = {"fixed_runtime_mask": fixed.clone()}
    ramp = torch.arange(32, device=fixed.device, dtype=torch.int32)
    cases["zero_and_ramp_0_to_31"] = ramp
    boundary = torch.tensor(
        [0, 32, 1, 31, 2, 30, 4, 28] * 4,
        device=fixed.device,
        dtype=torch.int32,
    )
    cases["zero_and_block_boundary"] = boundary
    return cases


def _validate_sglang_dispatch(
    inputs: dict[str, Any],
    runtime: Runtime,
    fixed_mask: torch.Tensor,
) -> dict[str, Any]:
    from sglang.srt.layers.deep_gemm_wrapper.entrypoint import (
        grouped_gemm_nt_f8f8bf16_masked,
    )
    from sglang.srt.layers.glm52_opt.context import op_context, set_forward_mode

    keys = (
        "SGLANG_GLM52_OPT",
        "SGLANG_GLM52_OPT_PROFILE",
        "SGLANG_GLM52_OPT_OPS",
        "SGLANG_GLM52_OPT_M_BUCKETS",
        "SGLANG_GLM52_DEEPGEMM_VARIANT",
    )
    old_env = {key: os.environ.get(key) for key in keys}
    try:
        os.environ["SGLANG_GLM52_OPT"] = "1"
        os.environ["SGLANG_GLM52_OPT_PROFILE"] = "serving_safe"
        os.environ["SGLANG_GLM52_OPT_OPS"] = "moe_gate_proj"
        os.environ["SGLANG_GLM52_OPT_M_BUCKETS"] = "moe_gate_proj:16|32"
        os.environ["SGLANG_GLM52_DEEPGEMM_VARIANT"] = "w13-bm32-a674bcf69"
        inputs["masked_m"].copy_(fixed_mask)

        def dispatch():
            return grouped_gemm_nt_f8f8bf16_masked(
                (inputs["activation_fp8"], inputs["activation_scale"]),
                (inputs["weight_fp8"], inputs["weight_scale"]),
                inputs["out"],
                inputs["masked_m"],
                inputs["expected_m"],
                recipe_a=inputs["recipe_a"],
                recipe_b=inputs["recipe_b"],
            )

        inputs["out"].fill_(float("nan"))
        _stock_launch(inputs)
        torch.cuda.synchronize(runtime.device)
        reference = inputs["out"].clone()

        set_forward_mode(None, runtime.workload.params["decode_m"])
        with op_context("moe_gate_proj"):
            inputs["out"].fill_(float("nan"))
            eager_return = dispatch()
            torch.cuda.synchronize(runtime.device)
            eager_stats = _valid_stats(reference, inputs["out"], fixed_mask)

            # All lazy overlay work has completed before graph capture.
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_return = dispatch()
            for _ in range(5):
                inputs["out"].fill_(float("nan"))
                graph.replay()
            torch.cuda.synchronize(runtime.device)
            graph_stats = _valid_stats(reference, inputs["out"], fixed_mask)

        # M64 is unsupported even with the exact tensor ABI and must execute
        # stock DeepGEMM. Exact equality alone cannot identify the module, so
        # the CPU dispatch test separately mocks and asserts the False branch.
        set_forward_mode(None, 64)
        with op_context("moe_gate_proj"):
            inputs["out"].fill_(float("nan"))
            fallback_return = dispatch()
            torch.cuda.synchronize(runtime.device)
            fallback_stats = _valid_stats(reference, inputs["out"], fixed_mask)

        for label, stats in (
            ("eager", eager_stats),
            ("graph", graph_stats),
            ("m64_fallback", fallback_stats),
        ):
            if stats["candidate_anomaly_count"] or not stats[
                "allclose_rtol_2e_2_atol_2e_2"
            ]:
                raise AssertionError(f"SGLang dispatch {label} failed: {stats}")
        return {
            "eager": eager_stats,
            "cuda_graph": {**graph_stats, "captured": True, "replays": 5},
            "unsupported_m64_stock_fallback": fallback_stats,
            "return_values": {
                "eager_type": type(eager_return).__name__,
                "eager_is_out": eager_return is inputs["out"],
                "graph_capture_type": type(graph_return).__name__,
                "graph_capture_is_out": graph_return is inputs["out"],
                "fallback_type": type(fallback_return).__name__,
                "fallback_is_out": fallback_return is inputs["out"],
            },
            "policy": {
                "enabled_buckets": [16, 32],
                "required_op": "moe_gate_proj",
                "required_variant": "w13-bm32-a674bcf69",
                "overlap": "stock fallback",
            },
        }
    finally:
        set_forward_mode(None)
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _run_bucket(name: str, candidate_module) -> dict[str, Any]:
    runtime = Runtime(get_workload(name))
    try:
        inputs = runtime.build_inputs()
        fixed_mask = inputs["masked_m"].clone()
        records = []

        # Execute stock first so its lazy compiler binds the stock cache before
        # the candidate loader switches DG_JIT_CACHE_DIR to the overlay cache.
        for case_name, case_mask in _mask_cases(fixed_mask).items():
            inputs["masked_m"].copy_(case_mask)

            inputs["out"].fill_(float("nan"))
            _stock_launch(inputs)
            torch.cuda.synchronize(runtime.device)
            stock = inputs["out"].clone()

            inputs["out"].fill_(float("nan"))
            candidate_module.launch(inputs, runtime)
            torch.cuda.synchronize(runtime.device)
            overlay = inputs["out"].clone()

            stats = _valid_stats(stock, overlay, inputs["masked_m"])
            stats.update(
                {
                    "case": case_name,
                    "masked_m": inputs["masked_m"].tolist(),
                    "masked_m_sum": int(inputs["masked_m"].sum().item()),
                    "stock_padding_first_tile": _padding_stats(
                        stock, inputs["masked_m"]
                    ),
                    "overlay_padding_first_tile": _padding_stats(
                        overlay, inputs["masked_m"]
                    ),
                }
            )
            if stats["candidate_anomaly_count"] or not stats[
                "allclose_rtol_2e_2_atol_2e_2"
            ]:
                raise AssertionError(f"{name}/{case_name} failed: {stats}")
            records.append(stats)

        # Capture the exact fixed bucket after all lazy compilation/allocation.
        inputs["masked_m"].copy_(fixed_mask)
        inputs["out"].fill_(float("nan"))
        _stock_launch(inputs)
        torch.cuda.synchronize(runtime.device)
        graph_reference = inputs["out"].clone()

        candidate_module.launch(inputs, runtime)
        torch.cuda.synchronize(runtime.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            candidate_module.launch(inputs, runtime)
        for _ in range(5):
            inputs["out"].fill_(float("nan"))
            graph.replay()
        torch.cuda.synchronize(runtime.device)
        graph_stats = _valid_stats(graph_reference, inputs["out"], fixed_mask)
        graph_stats["replays"] = 5
        graph_stats["captured"] = True
        if graph_stats["candidate_anomaly_count"] or not graph_stats[
            "allclose_rtol_2e_2_atol_2e_2"
        ]:
            raise AssertionError(f"{name}/graph failed: {graph_stats}")

        sglang_dispatch = _validate_sglang_dispatch(inputs, runtime, fixed_mask)
        overlay = candidate_module._load_overlay()
        return {
            "workload": name,
            "expected_m": inputs["expected_m"],
            "mask_cases": records,
            "cuda_graph": graph_stats,
            "sglang_dispatch": sglang_dispatch,
            "imports": {
                "stock": str(Path(__import__("deep_gemm").__file__).resolve()),
                "overlay": str(Path(overlay.__file__).resolve()),
            },
            "stream": int(torch.cuda.current_stream(runtime.device).cuda_stream),
        }
    finally:
        runtime.close()
        torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--abi", choices=("fp8", "nvfp4"), default="nvfp4")
    parser.add_argument(
        "--contract",
        choices=("plan", "current_source", "both"),
        default="plan",
        help="expected_m contract to validate; current_source is available for fp8",
    )
    args = parser.parse_args()
    candidate_module = _load_candidate()
    task_base = (
        "moe_w13_grouped_decode"
        if args.abi == "fp8"
        else "moe_w13_grouped_nvfp4_decode"
    )
    if args.abi != "fp8" and args.contract != "plan":
        parser.error("current_source contract is only defined for the packed-FP8 ABI")
    task_names = []
    if args.contract in ("plan", "both"):
        task_names.extend((f"{task_base}_m16", f"{task_base}_m32"))
    if args.contract in ("current_source", "both"):
        task_names.extend(
            (
                f"{task_base}_m16_current_source_m5",
                f"{task_base}_m32_current_source_m9",
            )
        )
    results = {
        "schema_version": 1,
        "abi": args.abi,
        "contract": args.contract,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "candidate": str(CANDIDATE_PATH),
        "buckets": [_run_bucket(name, candidate_module) for name in task_names],
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
