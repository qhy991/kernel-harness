#!/usr/bin/env python3
"""Qualitative Nsys capture for Task 09's exact leaf and local region."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SGLANG_ROOT = Path(
    os.environ.get("SGLANG_ROOT", REPO_ROOT.parent / "sglang")
).resolve(strict=True)
for path in (SGLANG_ROOT / "python", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from serving_native.task08_performance import (  # noqa: E402
    _compare,
    _initialize_production_pdl,
)
from serving_native.task09_a0_boundaries import (  # noqa: E402
    HIDDEN,
    INTERMEDIATE,
    M,
    MERGED_GATE_UP,
    _packed_weight,
    _quantize,
)
from serving_native.task09_a1_probe import (  # noqa: E402
    N,
    _build_inputs,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _nvtx(torch: Any, name: str, invoke: Callable[[], None]) -> None:
    torch.cuda.nvtx.range_push(name)
    try:
        invoke()
    finally:
        torch.cuda.nvtx.range_pop()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jit-cache", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=6)
    args = parser.parse_args()
    if args.iterations < 2:
        raise ValueError("Task09 Nsys capture needs at least two orders")
    cache = args.jit_cache.resolve(strict=True)
    for name in ("DG_JIT_CACHE_DIR", "SGLANG_DG_CACHE_DIR"):
        if Path(os.environ.get(name, "")).resolve(strict=True) != cache:
            raise RuntimeError(
                f"Task09 Nsys cache binding mismatch for {name}"
            )

    import deep_gemm
    import sgl_kernel
    import torch

    from serving_native.candidates.task09_cutlass_b1 import (
        BUILD_METADATA,
        MODULE,
    )

    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            "Task09 Nsys probe requires one scheduler-selected B200"
        )
    if torch.cuda.get_device_capability(0) != (10, 0):
        raise RuntimeError("Task09 Nsys probe requires SM100")
    pdl = _initialize_production_pdl(deep_gemm)
    base = _build_inputs(torch, deep_gemm)
    stream = torch.cuda.Stream(device="cuda")
    stream.wait_stream(torch.cuda.current_stream())
    stock_leaf_out = torch.empty(
        (M, N), device="cuda", dtype=torch.bfloat16
    )
    b1_leaf_out = torch.empty_like(stock_leaf_out)
    packed_a = (base["x_fp8"], base["x_scale"])
    packed_b = (base["weight_fp8"], base["weight_scale"])

    def stock_leaf() -> None:
        deep_gemm.fp8_gemm_nt(
            packed_a, packed_b, stock_leaf_out, compiled_dims=""
        )

    def b1_leaf() -> None:
        MODULE.run_256(
            base["x_fp8"],
            base["weight_fp8"],
            base["x_scale"],
            base["weight_scale"],
            b1_leaf_out,
        )

    generator = torch.Generator(device="cuda")
    generator.manual_seed(20260730092)
    hidden = torch.randn(
        (M, HIDDEN),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    routed = torch.randn(
        (M, HIDDEN),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    gate_weight, gate_scale = _packed_weight(
        torch,
        deep_gemm,
        rows=MERGED_GATE_UP,
        columns=HIDDEN,
        generator=generator,
    )
    gate_ref = torch.empty(
        (M, MERGED_GATE_UP), device="cuda", dtype=torch.bfloat16
    )
    gate_b1 = torch.empty_like(gate_ref)
    activated_ref = torch.empty(
        (M, INTERMEDIATE), device="cuda", dtype=torch.bfloat16
    )
    activated_b1 = torch.empty_like(activated_ref)
    region_ref = torch.empty(
        (M, HIDDEN), device="cuda", dtype=torch.bfloat16
    )
    region_b1 = torch.empty_like(region_ref)
    gate_packed = (gate_weight, gate_scale)

    def stock_region() -> None:
        hidden_packed = _quantize(hidden)
        deep_gemm.fp8_gemm_nt(
            hidden_packed, gate_packed, gate_ref, compiled_dims=""
        )
        sgl_kernel.silu_and_mul(gate_ref, activated_ref)
        down_packed = _quantize(activated_ref)
        deep_gemm.fp8_gemm_nt(
            down_packed, packed_b, region_ref, compiled_dims=""
        )
        region_ref.add_(routed)

    def b1_region() -> None:
        hidden_packed = _quantize(hidden)
        deep_gemm.fp8_gemm_nt(
            hidden_packed, gate_packed, gate_b1, compiled_dims=""
        )
        sgl_kernel.silu_and_mul(gate_b1, activated_b1)
        down_x, down_scale = _quantize(activated_b1)
        MODULE.run_256(
            down_x,
            base["weight_fp8"],
            down_scale,
            base["weight_scale"],
            region_b1,
        )
        region_b1.add_(routed)

    with torch.cuda.stream(stream):
        for invoke in (stock_leaf, b1_leaf, stock_region, b1_region):
            invoke()
    stream.synchronize()

    order_record = []
    torch.cuda.nvtx.range_push("task09/profile_capture")
    try:
        with torch.cuda.stream(stream):
            for index in range(args.iterations):
                order = "AB" if index % 2 == 0 else "BA"
                order_record.append(order)
                leaf_order = (
                    (
                        ("task09/leaf/stock", stock_leaf),
                        ("task09/leaf/b1_256", b1_leaf),
                    )
                    if order == "AB"
                    else (
                        ("task09/leaf/b1_256", b1_leaf),
                        ("task09/leaf/stock", stock_leaf),
                    )
                )
                region_order = (
                    (
                        (
                            "task09/region/stock_shared_mlp_merge",
                            stock_region,
                        ),
                        (
                            "task09/region/b1_256_nonpromotional",
                            b1_region,
                        ),
                    )
                    if order == "AB"
                    else (
                        (
                            "task09/region/b1_256_nonpromotional",
                            b1_region,
                        ),
                        (
                            "task09/region/stock_shared_mlp_merge",
                            stock_region,
                        ),
                    )
                )
                for name, invoke in leaf_order:
                    _nvtx(torch, name, invoke)
                for name, invoke in region_order:
                    _nvtx(torch, name, invoke)
        stream.synchronize()
    finally:
        torch.cuda.nvtx.range_pop()

    leaf_correctness = _compare(torch, stock_leaf_out, b1_leaf_out)
    region_correctness = _compare(torch, region_ref, region_b1)
    passed = leaf_correctness["passed"] and region_correctness["passed"]
    document = {
        "schema": "task09_nsys_probe_v1",
        "passed": passed,
        "qualitative_only": True,
        "performance_claim_permitted": False,
        "reason": (
            "Nsys changes timing; authoritative latency is the paired "
            "CUDA-event series executed earlier in this same GPU lock"
        ),
        "dimensions": {
            "m": M,
            "n": N,
            "k": INTERMEDIATE,
            "hidden": HIDDEN,
            "merged_gate_up": MERGED_GATE_UP,
        },
        "orders": order_record,
        "iterations": args.iterations,
        "production_pdl": pdl,
        "leaf_correctness": leaf_correctness,
        "region_correctness": region_correctness,
        "region_scope": (
            "exact stock gate-up/quant, stock SwiGLU, down quant/GEMM, "
            "and local shared+routed merge arithmetic"
        ),
        "external_overlap_not_recreated": (
            "checkpoint-backed TP8/DP8/EP8 DeepEP critical path unavailable"
        ),
        "module": {
            "path": BUILD_METADATA["module_path"],
            "sha256": BUILD_METADATA["module_sha256"],
        },
        "cuda_visible_devices": os.environ.get(
            "CUDA_VISIBLE_DEVICES", ""
        ),
        "device_name": torch.cuda.get_device_name(0),
        "device_capability": list(torch.cuda.get_device_capability(0)),
        "probe": {
            "path": str(Path(__file__).resolve()),
            "sha256": _sha256(Path(__file__).resolve()),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "passed": passed,
                "orders": order_record,
                "leaf_bitwise": leaf_correctness["bitwise"],
                "region_bitwise": region_correctness["bitwise"],
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
