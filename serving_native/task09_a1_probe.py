#!/usr/bin/env python3
"""Exact-shape A0/A1 probe for GLM-5.2 shared-down prefill.

The reference and candidate are the same installed production DeepGEMM
module.  The only candidate delta is the per-call ``compiled_dims`` value.
The script must run under the campaign GPU scheduler with a fresh task-local
``DG_JIT_CACHE_DIR`` so each measured cubin can be bound to its call.
"""

from __future__ import annotations

import argparse
import hashlib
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

M = 4096
N = 6144
K = 2048
PACKED_SCALE_WORDS = K // 128 // 4
EXPECTED_KERNEL_PREFIX = "kernel.sm100_fp8_fp4_gemm_1d1d."
IDENTITY_LOW = 0.97
IDENTITY_HIGH = 1.03


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_record(root: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args],
            cwd=root,
            check=True,
            text=True,
            capture_output=True,
        ).stdout.strip()

    return {
        "root": str(root),
        "head": run("rev-parse", "HEAD"),
        "status": run("status", "--short"),
    }


def _kernel_dirs(cache: Path) -> set[Path]:
    # DeepGEMM treats DG_JIT_CACHE_DIR as its root and places final artifacts
    # in a ``cache/`` child.  Retain the direct-root fallback for package
    # revisions that already receive the leaf cache path.
    roots = (cache, cache / "cache")
    return {
        path.resolve()
        for root in roots
        for path in root.glob(f"{EXPECTED_KERNEL_PREFIX}*")
        if path.is_dir()
    }


def _artifact(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "sha256": _sha256(path),
        "bytes": path.stat().st_size,
    }


def _kernel_record(directory: Path) -> dict[str, Any]:
    source = (directory / "kernel.cu").resolve(strict=True)
    cubin = (directory / "kernel.cubin").resolve(strict=True)
    return {
        "directory": str(directory),
        "jit_key": directory.name.removeprefix(EXPECTED_KERNEL_PREFIX),
        "source": _artifact(source),
        "cubin": _artifact(cubin),
    }


def _build_inputs(torch: Any, deep_gemm: Any) -> dict[str, Any]:
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )
    from sglang.srt.layers.quantization.fp8_utils import transform_scale_ue8m0

    generator = torch.Generator(device="cuda")
    generator.manual_seed(2026073009)
    x_bf16 = torch.randn(
        (M, K),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    weight_bf16 = (
        torch.randn(
            (N, K),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        * (K**-0.5)
    )
    x_fp8, x_scale = sglang_per_token_group_quant_fp8(
        x_bf16,
        128,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    weight_fp8, weight_scale_blocks = (
        deep_gemm.utils.math.per_block_cast_to_fp8(
            weight_bf16,
            use_ue8m0=True,
            gran_k=128,
        )
    )
    weight_scale = transform_scale_ue8m0(weight_scale_blocks, mn=N)
    del weight_bf16, weight_scale_blocks
    tensors = {
        "x_bf16": x_bf16,
        "x_fp8": x_fp8,
        "x_scale": x_scale,
        "weight_fp8": weight_fp8,
        "weight_scale": weight_scale,
    }
    expected = {
        "x_bf16": (torch.bfloat16, (M, K), (K, 1)),
        "x_fp8": (torch.float8_e4m3fn, (M, K), (K, 1)),
        "x_scale": (torch.int32, (M, PACKED_SCALE_WORDS), (1, M)),
        "weight_fp8": (torch.float8_e4m3fn, (N, K), (K, 1)),
        "weight_scale": (torch.int32, (N, PACKED_SCALE_WORDS), (1, N)),
    }
    for name, (dtype, shape, stride) in expected.items():
        tensor = tensors[name]
        if (
            tensor.dtype != dtype
            or tuple(tensor.shape) != shape
            or tuple(tensor.stride()) != stride
            or tensor.device.type != "cuda"
        ):
            raise RuntimeError(
                f"Task09 packed ABI mismatch for {name}: "
                f"{tensor.dtype=} {tuple(tensor.shape)=} {tuple(tensor.stride())=}"
            )
    return tensors


def _abi_record(inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        name: {
            "dtype": str(tensor.dtype),
            "shape": list(tensor.shape),
            "stride": list(tensor.stride()),
            "storage_offset": int(tensor.storage_offset()),
            "contiguous": bool(tensor.is_contiguous()),
        }
        for name, tensor in inputs.items()
    }


def _identity_neutral(identity: dict[str, Any]) -> bool:
    fields = (
        "pooled_speedup",
        "order_balanced_speedup",
        "ab_median_speedup",
        "ba_median_speedup",
    )
    return all(
        IDENTITY_LOW
        <= float(series["performance_estimates"][field])
        <= IDENTITY_HIGH
        for series in identity["series"]
        for field in fields
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jit-cache", type=Path, required=True)
    parser.add_argument(
        "--compiled-dims",
        choices=("nk", "mnk"),
        default="nk",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=50)
    args = parser.parse_args()
    if args.warmup < 3 or args.repeat < 50:
        raise ValueError("Task09 promotion requires warmup>=3 and repeat>=50")

    cache = args.jit_cache.resolve(strict=True)
    configured_cache = Path(
        os.environ.get("DG_JIT_CACHE_DIR", "")
    ).resolve(strict=True)
    if cache != configured_cache:
        raise RuntimeError(
            f"--jit-cache {cache} does not match DG_JIT_CACHE_DIR "
            f"{configured_cache}"
        )
    configured_sglang_cache = Path(
        os.environ.get("SGLANG_DG_CACHE_DIR", "")
    ).resolve(strict=True)
    if cache != configured_sglang_cache:
        raise RuntimeError(
            f"--jit-cache {cache} does not match SGLANG_DG_CACHE_DIR "
            f"{configured_sglang_cache}; SGLang rewrites DG_JIT_CACHE_DIR "
            "from this value before the first production JIT"
        )
    if _kernel_dirs(cache):
        raise RuntimeError(
            "Task09 A0/A1 requires a fresh JIT cache to bind each call to "
            "its measured cubin"
        )

    import deep_gemm
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            "Task09 requires one scheduler-selected logical B200"
        )
    if torch.cuda.get_device_capability(0) != (10, 0):
        raise RuntimeError("Task09 requires SM100")
    pdl = _initialize_production_pdl(deep_gemm)
    if not deep_gemm.get_pdl():
        raise RuntimeError("Task09 freezes production DeepGEMM PDL=true")

    inputs = _build_inputs(torch, deep_gemm)
    rebound_cache = Path(
        os.environ.get("DG_JIT_CACHE_DIR", "")
    ).resolve(strict=True)
    if rebound_cache != cache:
        raise RuntimeError(
            f"SGLang rebound DG_JIT_CACHE_DIR to {rebound_cache}, expected "
            f"the fresh Task09 cache {cache}"
        )
    packed_a = (inputs["x_fp8"], inputs["x_scale"])
    packed_b = (inputs["weight_fp8"], inputs["weight_scale"])
    reference_output = torch.empty(
        (M, N), device="cuda", dtype=torch.bfloat16
    )
    candidate_output = torch.empty_like(reference_output)
    identity_output = torch.empty_like(reference_output)

    before = _kernel_dirs(cache)
    deep_gemm.fp8_gemm_nt(
        packed_a, packed_b, reference_output, compiled_dims=""
    )
    torch.cuda.synchronize()
    after_dynamic = _kernel_dirs(cache)
    dynamic_delta = after_dynamic - before
    if len(dynamic_delta) != 1:
        raise RuntimeError(
            f"dynamic call emitted {len(dynamic_delta)} JIT directories"
        )
    deep_gemm.fp8_gemm_nt(
        packed_a,
        packed_b,
        candidate_output,
        compiled_dims=args.compiled_dims,
    )
    torch.cuda.synchronize()
    after_candidate = _kernel_dirs(cache)
    candidate_delta = after_candidate - after_dynamic
    if len(candidate_delta) != 1:
        raise RuntimeError(
            f"{args.compiled_dims} call emitted "
            f"{len(candidate_delta)} JIT directories"
        )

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

    def candidate() -> None:
        deep_gemm.fp8_gemm_nt(
            packed_a,
            packed_b,
            candidate_output,
            compiled_dims=args.compiled_dims,
        )

    def identity_candidate() -> None:
        deep_gemm.fp8_gemm_nt(
            packed_a, packed_b, identity_output, compiled_dims=""
        )

    prepare_reference = lambda: reference_output.fill_(float("nan"))
    prepare_candidate = lambda: candidate_output.fill_(float("nan"))
    prepare_identity = lambda: identity_output.fill_(float("nan"))
    stream = torch.cuda.Stream(device="cuda")
    stream.wait_stream(torch.cuda.current_stream())

    metadata = {
        "boundary": "packed_shared_down_leaf_eager",
        "shape": [M, N, K],
        "reference_compiled_dims": "",
        "candidate_compiled_dims": args.compiled_dims,
        "same_current_source_module": True,
        "source_delta": False,
        "same_pdl": True,
        "same_sm_count": True,
        "allocation_inside_target": False,
        "scale_transform_inside_target": False,
        "candidate_fallback": False,
    }
    identity = _run_lane(
        torch,
        lane="a0_stock_identity_leaf_eager",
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
        metadata={
            **metadata,
            "candidate_compiled_dims": "",
            "identity": True,
        },
    )
    identity_neutral = _identity_neutral(identity)
    if not identity_neutral:
        raise RuntimeError(
            "Task09 A0 stock identity escaped the 0.97x-1.03x neutrality "
            "interval; A1 timing is invalid"
        )

    candidate_result = _run_lane(
        torch,
        lane=f"a1_{args.compiled_dims}_leaf_eager",
        stream=stream,
        reference=counted("a1:reference", reference),
        candidate=counted("a1:candidate", candidate),
        prepare_reference=prepare_reference,
        prepare_candidate=prepare_candidate,
        reference_output=reference_output,
        candidate_output=candidate_output,
        warmup=args.warmup,
        repeat=args.repeat,
        identity=False,
        metadata=metadata,
    )
    torch.cuda.synchronize()

    dynamic_dir = next(iter(dynamic_delta))
    candidate_dir = next(iter(candidate_delta))
    document = {
        "schema": "task09_a0_a1_leaf_probe_v1",
        "valid": True,
        "performance_gate_passed": bool(
            candidate_result["performance_gate_passed"]
        ),
        "identity_neutral": identity_neutral,
        "dimensions": {"m": M, "n": N, "k": K},
        "abi": _abi_record(inputs),
        "production_pdl": pdl,
        "identity_control": identity,
        "candidate": candidate_result,
        "calls": calls,
        "binaries": {
            "dynamic": _kernel_record(dynamic_dir),
            args.compiled_dims: _kernel_record(candidate_dir),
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
            "sglang_dg_cache_dir": os.environ.get(
                "SGLANG_DG_CACHE_DIR", ""
            ),
            "torch_extensions_dir": os.environ.get(
                "TORCH_EXTENSIONS_DIR", ""
            ),
            "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR", ""),
            "kernel_harness": _git_record(REPO_ROOT),
            "sglang": _git_record(SGLANG_ROOT),
            "timestamp_unix": time.time(),
        },
        "decision": (
            "advance_to_apply_and_regions"
            if candidate_result["performance_gate_passed"]
            else "reject_a1_variant"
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
                "series": [
                    {
                        **series["performance_estimates"],
                        "passed": series["passes_3pct_gate"],
                        "reference_median_ms": series["reference"][
                            "median_ms"
                        ],
                        "candidate_median_ms": series["candidate"][
                            "median_ms"
                        ],
                    }
                    for series in candidate_result["series"]
                ],
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
