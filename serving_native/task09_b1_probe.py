#!/usr/bin/env python3
"""Bounded CUTLASS B1 leaf gate for GLM-5.2 shared-down prefill."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SGLANG_ROOT = Path(
    os.environ.get("SGLANG_ROOT", REPO_ROOT.parent / "sglang")
).resolve(strict=True)
for path in (SGLANG_ROOT / "python", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from serving_native.task08_performance import (  # noqa: E402
    _initialize_production_pdl,
    _module_record,
    _run_lane,
)
from serving_native.task09_a1_probe import (  # noqa: E402
    K,
    M,
    N,
    _abi_record,
    _build_inputs,
    _git_record,
    _identity_neutral,
    _kernel_dirs,
    _kernel_record,
)

VARIANTS = ("128", "256")


def _immutable_record(
    torch: Any,
    inputs: dict[str, Any],
    originals: dict[str, Any],
) -> dict[str, Any]:
    records = {
        name: bool(torch.equal(inputs[name], original))
        for name, original in originals.items()
    }
    return {"passed": all(records.values()), "tensors": records}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jit-cache", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=50)
    args = parser.parse_args()
    if args.warmup < 3 or args.repeat < 50:
        raise ValueError("Task09 promotion requires warmup>=3 and repeat>=50")

    cache = args.jit_cache.resolve(strict=True)
    for name in ("DG_JIT_CACHE_DIR", "SGLANG_DG_CACHE_DIR"):
        configured = Path(os.environ.get(name, "")).resolve(strict=True)
        if configured != cache:
            raise RuntimeError(
                f"--jit-cache {cache} does not match {name} {configured}"
            )

    import deep_gemm
    import torch

    from serving_native.candidates.task09_cutlass_b1 import (
        BUILD_METADATA,
        MODULE,
    )

    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            "Task09 requires one scheduler-selected logical B200"
        )
    if torch.cuda.get_device_capability(0) != (10, 0):
        raise RuntimeError("Task09 B1 requires SM100")
    pdl = _initialize_production_pdl(deep_gemm)
    inputs = _build_inputs(torch, deep_gemm)
    rebound = Path(
        os.environ.get("DG_JIT_CACHE_DIR", "")
    ).resolve(strict=True)
    if rebound != cache:
        raise RuntimeError(
            f"SGLang rebound DG_JIT_CACHE_DIR to {rebound}, expected {cache}"
        )
    originals = {
        name: tensor.clone()
        for name, tensor in inputs.items()
    }
    packed_a = (inputs["x_fp8"], inputs["x_scale"])
    packed_b = (inputs["weight_fp8"], inputs["weight_scale"])
    reference_output = torch.empty(
        (M, N), device="cuda", dtype=torch.bfloat16
    )
    identity_output = torch.empty_like(reference_output)
    candidate_outputs = {
        name: torch.empty_like(reference_output) for name in VARIANTS
    }

    before_jit = _kernel_dirs(cache)
    deep_gemm.fp8_gemm_nt(
        packed_a, packed_b, reference_output, compiled_dims=""
    )
    torch.cuda.synchronize()
    after_jit = _kernel_dirs(cache)
    dynamic_delta = after_jit - before_jit
    if len(after_jit) != 1 or len(dynamic_delta) not in (0, 1):
        raise RuntimeError(
            "Task09 B1 expected exactly one bound stock GEMM JIT directory"
        )
    stock_directory = next(iter(after_jit))

    launches = {
        "128": MODULE.run_128,
        "256": MODULE.run_256,
    }
    for name, launch in launches.items():
        launch(
            inputs["x_fp8"],
            inputs["weight_fp8"],
            inputs["x_scale"],
            inputs["weight_scale"],
            candidate_outputs[name],
        )
    torch.cuda.synchronize()

    calls: dict[str, int] = {}

    def counted(name: str, function: Any):
        def invoke() -> None:
            calls[name] = calls.get(name, 0) + 1
            function()

        return invoke

    def reference() -> None:
        deep_gemm.fp8_gemm_nt(
            packed_a, packed_b, reference_output, compiled_dims=""
        )

    def identity_candidate() -> None:
        deep_gemm.fp8_gemm_nt(
            packed_a, packed_b, identity_output, compiled_dims=""
        )

    prepare_reference = lambda: reference_output.fill_(float("nan"))
    prepare_identity = lambda: identity_output.fill_(float("nan"))
    stream = torch.cuda.Stream(device="cuda")
    stream.wait_stream(torch.cuda.current_stream())
    common_metadata = {
        "boundary": "packed_shared_down_leaf_eager",
        "shape": [M, N, K],
        "reference": "production DeepGEMM compiled_dims=''",
        "same_pdl": True,
        "same_sm_count": True,
        "allocation_inside_target": False,
        "scale_transform_inside_target": False,
        "candidate_fallback": False,
        "candidate_helper_kernel": False,
        "candidate_output_copy": False,
    }
    identity = _run_lane(
        torch,
        lane="a0_stock_identity_before_b1_leaf_eager",
        stream=stream,
        reference=counted("identity:reference", reference),
        candidate=counted("identity:candidate", identity_candidate),
        prepare_reference=prepare_reference,
        prepare_candidate=prepare_identity,
        reference_output=reference_output,
        candidate_output=identity_output,
        warmup=args.warmup,
        repeat=args.repeat,
        identity=True,
        metadata={**common_metadata, "identity": True},
    )
    identity_neutral = _identity_neutral(identity)
    if not identity_neutral:
        raise RuntimeError("Task09 B1 stock identity control is not neutral")

    results: dict[str, Any] = {}
    for name in VARIANTS:
        output = candidate_outputs[name]
        launch = launches[name]

        def candidate(
            output: Any = output,
            launch: Any = launch,
        ) -> None:
            launch(
                inputs["x_fp8"],
                inputs["weight_fp8"],
                inputs["x_scale"],
                inputs["weight_scale"],
                output,
            )

        results[name] = _run_lane(
            torch,
            lane=f"b1_cutlass_{name}_leaf_eager",
            stream=stream,
            reference=counted(f"{name}:reference", reference),
            candidate=counted(f"{name}:candidate", candidate),
            prepare_reference=prepare_reference,
            prepare_candidate=lambda output=output: output.fill_(
                float("nan")
            ),
            reference_output=reference_output,
            candidate_output=output,
            warmup=args.warmup,
            repeat=args.repeat,
            identity=False,
            metadata={
                **common_metadata,
                "candidate": (
                    "CUTLASS 4.2.1 packed-K128 two-SM "
                    f"per-CTA 128x{name}x128"
                ),
                "per_cta_tile": [128, int(name), 128],
                "overall_two_cta_tile": [256, int(name), 128],
                "cluster": [2, 1, 1],
            },
        )

    immutable = _immutable_record(torch, inputs, originals)
    if not immutable["passed"]:
        raise RuntimeError("Task09 B1 mutated an immutable production input")
    module_path = Path(BUILD_METADATA["module_path"]).resolve(strict=True)
    git_status = subprocess.run(
        ["git", "status", "--short"],
        cwd=REPO_ROOT,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    document = {
        "schema": "task09_b1_leaf_probe_v1",
        "valid": True,
        "performance_gate_passed": any(
            result["performance_gate_passed"]
            for result in results.values()
        ),
        "identity_neutral": identity_neutral,
        "dimensions": {"m": M, "n": N, "k": K},
        "abi": _abi_record(inputs),
        "production_pdl": pdl,
        "identity_control": identity,
        "variants": results,
        "immutability": immutable,
        "calls": calls,
        "binaries": {
            "stock_dynamic": _kernel_record(stock_directory),
            "cutlass_module": {
                "path": str(module_path),
                "sha256": BUILD_METADATA["module_sha256"],
                "build": BUILD_METADATA,
            },
        },
        "module": _module_record(deep_gemm),
        "environment": {
            "python": sys.executable,
            "python_version": sys.version,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(0),
            "device_capability": list(
                torch.cuda.get_device_capability(0)
            ),
            "cuda_visible_devices": os.environ.get(
                "CUDA_VISIBLE_DEVICES", ""
            ),
            "dg_jit_cache_dir": str(cache),
            "task09_cutlass_cache_dir": os.environ.get(
                "TASK09_CUTLASS_CACHE_DIR", ""
            ),
            "kernel_harness": _git_record(REPO_ROOT),
            "sglang": _git_record(SGLANG_ROOT),
            "git_status_after_measurement": git_status,
            "timestamp_unix": time.time(),
        },
        "bounded_portfolio": {
            "material_candidate_binaries": 2,
            "variants": list(VARIANTS),
            "refinement_eligible": any(
                result["performance_gate_passed"]
                for result in results.values()
            ),
        },
        "decision": (
            "advance_best_b1_to_apply"
            if any(
                result["performance_gate_passed"]
                for result in results.values()
            )
            else "reject_b1_portfolio_at_leaf"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "valid": document["valid"],
                "performance_gate_passed": document[
                    "performance_gate_passed"
                ],
                "identity_neutral": identity_neutral,
                "variants": {
                    name: {
                        "performance_gate_passed": result[
                            "performance_gate_passed"
                        ],
                        "bitwise": result["post_timing_correctness"][
                            "bitwise"
                        ],
                        "series": [
                            {
                                **series["performance_estimates"],
                                "passed": series[
                                    "passes_3pct_gate"
                                ],
                                "reference_median_ms": series[
                                    "reference"
                                ]["median_ms"],
                                "candidate_median_ms": series[
                                    "candidate"
                                ]["median_ms"],
                            }
                            for series in result["series"]
                        ],
                    }
                    for name, result in results.items()
                },
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
