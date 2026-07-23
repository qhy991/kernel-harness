#!/usr/bin/env python3
"""Paired supported-config oracle for packed attention O prefill."""

from __future__ import annotations

import argparse
import json
import os
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class Config:
    name: str
    num_sms: int
    pdl: bool
    compiled_dims: str | None


CONFIGS = (
    Config("direct_default", 148, True, None),
    Config("compiled_nk", 148, True, "nk"),
    Config("compiled_mnk", 148, True, "mnk"),
    Config("pdl_off", 148, False, None),
    Config("sms_146", 146, True, None),
    Config("sms_144", 144, True, None),
    Config("sms_144_nk", 144, True, "nk"),
    Config("sms_144_mnk", 144, True, "mnk"),
    Config("sms_140", 140, True, None),
    Config("sms_136", 136, True, None),
    Config("sms_132", 132, True, None),
    Config("sms_128", 128, True, None),
)


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * (len(ordered) - 1)))]


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "median_ms": statistics.median(values),
        "min_ms": min(values),
        "p10_ms": _percentile(values, 0.10),
        "p90_ms": _percentile(values, 0.90),
        "max_ms": max(values),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=30)
    args = parser.parse_args()

    os.environ["SGLANG_GLM52_OPT"] = "0"
    os.environ["SGLANG_GLM52_OPT_PROFILE"] = "serving_safe"

    import deep_gemm
    import torch

    from serving_native.runner import Runtime, TaskResult
    from serving_native.workloads import get_workload

    workload = get_workload("linear_attn_o_prefill_m4096")
    runtime = Runtime(workload)
    try:
        inputs = runtime.build_inputs()
        m, n, _ = (
            workload.params["m"],
            workload.params["n"],
            workload.params["k"],
        )
        physical_sms = torch.cuda.get_device_properties(runtime.device).multi_processor_count
        if physical_sms != 148:
            raise RuntimeError(f"this oracle is fixed to a 148-SM B200, got {physical_sms}")

        def set_state(num_sms: int, pdl: bool) -> None:
            deep_gemm.set_num_sms(num_sms)
            deep_gemm.set_pdl(pdl)

        def stock() -> TaskResult:
            return runtime.reference(inputs)

        def direct(compiled_dims: str | None) -> TaskResult:
            out = torch.empty((m, n), device=runtime.device, dtype=torch.bfloat16)
            kwargs = {} if compiled_dims is None else {"compiled_dims": compiled_dims}
            deep_gemm.fp8_gemm_nt(
                (inputs["x_fp8"], inputs["x_scale"]),
                (inputs["weight_fp8"], inputs["weight_scale"]),
                out,
                **kwargs,
            )
            return TaskResult(out)

        # Prime every JIT variant before paired timing.
        set_state(physical_sms, True)
        reference_check = stock().observed.clone()
        for config in CONFIGS:
            set_state(config.num_sms, config.pdl)
            candidate_check = direct(config.compiled_dims).observed
            torch.cuda.synchronize(runtime.device)
            if not torch.allclose(
                reference_check.float(),
                candidate_check.float(),
                rtol=2e-2,
                atol=2e-2,
            ):
                diff = (reference_check.float() - candidate_check.float()).abs().max()
                raise RuntimeError(f"{config.name}: correctness failure max_abs={diff.item()}")

        def timed(
            prepare: Callable[[], None], fn: Callable[[], TaskResult]
        ) -> float:
            prepare()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            end.synchronize()
            return float(start.elapsed_time(end))

        rows = []
        for config in CONFIGS:
            ref_prepare = lambda: set_state(physical_sms, True)
            cand_prepare = lambda cfg=config: set_state(cfg.num_sms, cfg.pdl)
            cand_fn = lambda cfg=config: direct(cfg.compiled_dims)

            for index in range(args.warmup):
                arms = (
                    ((ref_prepare, stock), (cand_prepare, cand_fn))
                    if index % 2 == 0
                    else ((cand_prepare, cand_fn), (ref_prepare, stock))
                )
                for prepare, fn in arms:
                    prepare()
                    fn()
                    torch.cuda.synchronize(runtime.device)

            reference_ms: list[float] = []
            candidate_ms: list[float] = []
            ratios: list[float] = []
            for index in range(args.repeat):
                if index % 2 == 0:
                    ref = timed(ref_prepare, stock)
                    cand = timed(cand_prepare, cand_fn)
                else:
                    cand = timed(cand_prepare, cand_fn)
                    ref = timed(ref_prepare, stock)
                reference_ms.append(ref)
                candidate_ms.append(cand)
                ratios.append(ref / cand)

            rows.append(
                {
                    "config": {
                        "name": config.name,
                        "num_sms": config.num_sms,
                        "pdl": config.pdl,
                        "compiled_dims": config.compiled_dims,
                    },
                    "correct": True,
                    "reference": _summary(reference_ms),
                    "candidate": _summary(candidate_ms),
                    "paired_speedup": _summary(ratios),
                    "reference_samples_ms": reference_ms,
                    "candidate_samples_ms": candidate_ms,
                    "paired_ratios": ratios,
                }
            )

        set_state(physical_sms, True)
        result = {
            "schema_version": 1,
            "measurement": "packed int32 UE8M0 DeepGEMM supported-config sweep",
            "reference": {
                "symbol": workload.source_symbol,
                "num_sms": physical_sms,
                "pdl": True,
                "compiled_dims": "SGLang stock default",
            },
            "workload": {
                "name": workload.name,
                "shape": [m, n, workload.params["k"]],
                "world_size": runtime.world_size,
            },
            "warmup": args.warmup,
            "repeat": args.repeat,
            "rows": rows,
        }
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
