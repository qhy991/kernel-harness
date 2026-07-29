#!/usr/bin/env python3
"""Bounded current-source DeepGEMM compiled-dimension control for Task 08."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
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
    K,
    M,
    MERGED_N,
    _build_inputs,
    _initialize_production_pdl,
    _module_record,
    _run_lane,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jit-cache", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=10)
    args = parser.parse_args()
    if args.warmup < 3 or args.repeat < 10:
        raise ValueError("final control requires warmup>=3 and repeat>=10")

    import torch
    import deep_gemm

    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            "Task08 A1 requires one scheduler-selected logical GPU"
        )
    pdl = _initialize_production_pdl(deep_gemm)
    inputs = _build_inputs(torch, deep_gemm)
    packed_a = (inputs["x_fp8"], inputs["x_scale"])
    packed_b = (inputs["weight_fp8"], inputs["weight_scale"])
    stream = torch.cuda.Stream(device="cuda")
    stream.wait_stream(torch.cuda.current_stream())
    variants = {}
    identity = None
    calls: dict[str, int] = {}

    def counted(name: str, fn: Any):
        def invoke() -> None:
            calls[name] = calls.get(name, 0) + 1
            fn()

        return invoke

    for compiled_dims in ("nk", "mnk"):
        reference_output = torch.empty(
            (M, MERGED_N), device="cuda", dtype=torch.bfloat16
        )
        candidate_output = torch.empty_like(reference_output)
        identity_output = torch.empty_like(reference_output)

        def reference() -> None:
            deep_gemm.fp8_gemm_nt(
                packed_a,
                packed_b,
                reference_output,
                compiled_dims="",
            )

        def candidate(compiled_dims: str = compiled_dims) -> None:
            deep_gemm.fp8_gemm_nt(
                packed_a,
                packed_b,
                candidate_output,
                compiled_dims=compiled_dims,
            )

        def identity_candidate() -> None:
            deep_gemm.fp8_gemm_nt(
                packed_a,
                packed_b,
                identity_output,
                compiled_dims="",
            )

        prepare_reference = lambda: reference_output.fill_(float("nan"))
        prepare_candidate = lambda: candidate_output.fill_(float("nan"))
        prepare_identity = lambda: identity_output.fill_(float("nan"))
        variants[compiled_dims] = _run_lane(
            torch,
            lane=f"a1_compiled_dims_{compiled_dims}",
            stream=stream,
            reference=counted(f"{compiled_dims}:dynamic", reference),
            candidate=counted(f"{compiled_dims}:candidate", candidate),
            prepare_reference=prepare_reference,
            prepare_candidate=prepare_candidate,
            reference_output=reference_output,
            candidate_output=candidate_output,
            warmup=args.warmup,
            repeat=args.repeat,
            identity=False,
            metadata={
                "boundary": "prequantized_packed_gate_up_leaf",
                "shape": [M, MERGED_N, K],
                "reference_compiled_dims": "",
                "candidate_compiled_dims": compiled_dims,
                "source_delta": False,
                "same_current_source_module": True,
            },
        )
        if identity is None:
            identity = _run_lane(
                torch,
                lane="a1_dynamic_identity",
                stream=stream,
                reference=counted("identity:dynamic_a", reference),
                candidate=counted(
                    "identity:dynamic_b", identity_candidate
                ),
                prepare_reference=prepare_reference,
                prepare_candidate=prepare_identity,
                reference_output=reference_output,
                candidate_output=identity_output,
                warmup=args.warmup,
                repeat=args.repeat,
                identity=True,
                metadata={
                    "boundary": "prequantized_packed_gate_up_leaf",
                    "shape": [M, MERGED_N, K],
                    "reference_compiled_dims": "",
                    "candidate_compiled_dims": "",
                    "same_current_source_module": True,
                },
            )

    jit_cache = args.jit_cache.resolve(strict=True)
    key_by_variant = {
        "dynamic": "24fdc4683c2c208d0a85f71422cbf64c",
        "nk": "8aa34e669a6a31ec3c2facb041e5b0c9",
        "mnk": "264c2452b8ca036962d05ad2b25fc1e3",
    }
    binaries = {}
    for name, key in key_by_variant.items():
        directory = (
            jit_cache
            / f"kernel.sm100_fp8_fp4_gemm_1d1d.{key}"
        )
        source = (directory / "kernel.cu").resolve(strict=True)
        cubin = (directory / "kernel.cubin").resolve(strict=True)
        binaries[name] = {
            "key": key,
            "source": str(source),
            "source_sha256": _sha256(source),
            "cubin": str(cubin),
            "cubin_sha256": _sha256(cubin),
        }
    all_failed = all(
        not item["performance_gate_passed"] for item in variants.values()
    )
    document = {
        "schema": "task08_a1_compiled_dimension_control_v1",
        "passed": True,
        "disposition": "no-current-source-compiled-dimension-replacement",
        "all_variants_failed_3pct_gate": all_failed,
        "variants": variants,
        "identity_control": identity,
        "module": _module_record(deep_gemm),
        "binaries": binaries,
        "calls": calls,
        "dimensions": {"m": M, "n": MERGED_N, "k": K},
        "bounded_portfolio": ["", "nk", "mnk"],
        "broad_sweep": False,
        "production_pdl": pdl,
        "environment": {
            "python": sys.executable,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_visible_devices": os.environ.get(
                "CUDA_VISIBLE_DEVICES", ""
            ),
            "jit_cache": str(jit_cache),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "passed": True,
                "all_variants_failed_3pct_gate": all_failed,
                "variants": {
                    name: {
                        "performance_gate_passed": item[
                            "performance_gate_passed"
                        ],
                        "series": [
                            series["performance_estimates"]
                            for series in item["series"]
                        ],
                    }
                    for name, item in variants.items()
                },
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
