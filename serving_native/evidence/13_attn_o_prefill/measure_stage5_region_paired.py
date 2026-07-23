#!/usr/bin/env python3
"""Compare stock and five-stage leaves across Fp8LinearMethod.apply."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Callable


EXPECTED_COMMIT = "68e047c9a9a19f70ff10e62457ca642863f84d53"


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * (len(ordered) - 1)))]


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "median": statistics.median(values),
        "min": min(values),
        "p10": _percentile(values, 0.10),
        "p90": _percentile(values, 0.90),
        "max": max(values),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--series", type=int, default=3)
    args = parser.parse_args()

    os.environ["SGLANG_GLM52_OPT"] = "0"
    os.environ["SGLANG_GLM52_OPT_PROFILE"] = "serving_safe"
    sglang_root = Path(os.environ["SGLANG_ROOT"]).resolve()
    if str(sglang_root) not in sys.path:
        sys.path.insert(0, str(sglang_root))

    from third_party.deepgemm_glm52.loader import load_dual

    import torch

    from serving_native.runner import Runtime
    from serving_native.workloads import get_workload
    from sglang.srt.layers.deep_gemm_wrapper import entrypoint
    from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod

    stock, fork = load_dual(
        sglang_root / "third_party/deepgemm_glm52/manifest.json"
    )
    manifest = fork.__dg_glm52_manifest__
    if manifest["active_commit"] != EXPECTED_COMMIT:
        raise RuntimeError(f"unexpected overlay commit: {manifest['active_commit']}")

    workload = get_workload("linear_attn_o_prefill_m4096")
    runtime = Runtime(workload)
    original_module = entrypoint.deep_gemm
    try:
        for module in (stock, fork):
            module.set_num_sms(148)
            module.set_pdl(True)
        packed = runtime.build_inputs()
        p = workload.params
        x_bf16 = torch.randn(
            (p["m"], p["k"]),
            device=runtime.device,
            dtype=torch.bfloat16,
            generator=runtime._generator(501),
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

        def prepare(module) -> None:
            entrypoint.deep_gemm = module
            module.set_num_sms(148)
            module.set_pdl(True)

        def apply():
            return method.apply(layer, x_bf16)

        prepare(stock)
        stock_check = apply().clone()
        prepare(fork)
        fork_check = apply()
        torch.cuda.synchronize(runtime.device)
        if not torch.allclose(
            stock_check.float(), fork_check.float(), rtol=2e-2, atol=2e-2
        ):
            diff = (stock_check.float() - fork_check.float()).abs().max().item()
            raise RuntimeError(f"five-stage region correctness failure max_abs={diff}")

        def timed(module) -> float:
            prepare(module)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            apply()
            end.record()
            end.synchronize()
            return float(start.elapsed_time(end))

        rows = []
        for series_index in range(args.series):
            for index in range(args.warmup):
                modules = (stock, fork) if index % 2 == 0 else (fork, stock)
                for module in modules:
                    prepare(module)
                    apply()
                    torch.cuda.synchronize(runtime.device)

            stock_ms: list[float] = []
            fork_ms: list[float] = []
            ratios: list[float] = []
            for index in range(args.repeat):
                if index % 2 == 0:
                    ref = timed(stock)
                    cand = timed(fork)
                else:
                    cand = timed(fork)
                    ref = timed(stock)
                stock_ms.append(ref)
                fork_ms.append(cand)
                ratios.append(ref / cand)
            rows.append(
                {
                    "series": series_index + 1,
                    "stock_ms": stock_ms,
                    "five_stage_ms": fork_ms,
                    "paired_ratios": ratios,
                    "stock_summary_ms": _summary(stock_ms),
                    "five_stage_summary_ms": _summary(fork_ms),
                    "paired_speedup_summary": _summary(ratios),
                }
            )

        prepare(stock)
        result = {
            "schema_version": 1,
            "measurement": (
                "Fp8LinearMethod.apply with alternating stock/five-stage "
                "DeepGEMM leaf"
            ),
            "workload": {
                "name": workload.name,
                "shape": [p["m"], p["n"], p["k"]],
                "caller_input": "BF16[4096,16384]",
                "output": "BF16[4096,6144]",
            },
            "source_experiment": {
                "commit": EXPECTED_COMMIT,
                "change": "exact-shape pipeline stages 6 -> 5",
                "stock_untouched": True,
            },
            "correct": True,
            "warmup": args.warmup,
            "repeat": args.repeat,
            "series": rows,
        }
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    finally:
        entrypoint.deep_gemm = original_module
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
