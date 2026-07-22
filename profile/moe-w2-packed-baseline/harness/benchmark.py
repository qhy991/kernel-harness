#!/usr/bin/env python3
"""Paired production-ABI benchmark for GLM-5.2 W2 masked grouped GEMM.

The serving-native runner is useful as a secondary gate, but its grouped-MoE
result materialization performs ``masked_m.tolist()`` inside the timed callable.
This harness keeps all host mask reads outside timing and times only the exact
SGLang production entry point.  It also uses separate, NaN-poisoned outputs for
correctness so a stale-output/no-op candidate cannot pass.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import statistics
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable


HARNESS_ROOT = Path(__file__).resolve().parents[3]
WORKLOADS = (
    "moe_w2_grouped_decode_m16",
    "moe_w2_grouped_decode_m32",
    "moe_w2_grouped_decode_m16_current_source_m5",
    "moe_w2_grouped_decode_m32_current_source_m9",
)
PINNED_SGLANG_ROOT = Path(
    "/home/qinhaiyan/glm52-goal-runs/07-moe_w2_decode_kernel/sglang"
).resolve()
PINNED_DEEP_GEMM_ROOT = (
    PINNED_SGLANG_ROOT / "build/deep-gemm-stock-0.1.4.post1"
).resolve()
PINNED_DEEP_GEMM_VERSION = "0.1.4.post1"
PINNED_DEEP_GEMM_PYTHON_SHA256 = (
    "b33e89deacdce241f01f5070d321918f5e5480e3e6d3af569678d4192db4f2a7"
)
PINNED_DEEP_GEMM_EXTENSION_SHA256 = (
    "cd8beab174071777c972c5948af7706ae2cfb5d2adcdbb7e6fbea253ce3a81bf"
)
PINNED_DEEP_GEMM_DEVICE_SOURCE_SHA256 = (
    "9c1e70677ede6ba09ab98e629482da7874182f8227907382efe0a81658da5a37"
)
EXPECTED_SGLANG_ROOT = Path(os.environ.get("SGLANG_ROOT", PINNED_SGLANG_ROOT)).resolve()
EXPECTED_DEEP_GEMM_ROOT = Path(
    os.environ.get("DEEP_GEMM_ROOT", PINNED_DEEP_GEMM_ROOT)
).resolve()
WORKLOAD_SPECS = {
    "moe_w2_grouped_decode_m16": {
        "decode_m": 16,
        "expected_m": 4,
        "valid_assignments": 128,
        "masked_m": [2, 3, 6, 3, 1, 5, 3, 7, 5, 6, 8, 5, 4, 3, 2, 1, 2, 4, 7, 5, 5, 1, 3, 9, 5, 5, 4, 2, 2, 4, 4, 2],
    },
    "moe_w2_grouped_decode_m32": {
        "decode_m": 32,
        "expected_m": 8,
        "valid_assignments": 256,
        "masked_m": [4, 5, 9, 7, 5, 9, 11, 9, 8, 11, 14, 6, 9, 5, 8, 5, 6, 9, 13, 7, 7, 5, 8, 14, 11, 7, 8, 7, 7, 9, 8, 5],
    },
    "moe_w2_grouped_decode_m16_current_source_m5": {
        "decode_m": 16,
        "expected_m": 5,
        "valid_assignments": 128,
        "masked_m": [2, 3, 6, 3, 1, 5, 3, 7, 5, 6, 8, 5, 4, 3, 2, 1, 2, 4, 7, 5, 5, 1, 3, 9, 5, 5, 4, 2, 2, 4, 4, 2],
    },
    "moe_w2_grouped_decode_m32_current_source_m9": {
        "decode_m": 32,
        "expected_m": 9,
        "valid_assignments": 256,
        "masked_m": [4, 5, 9, 7, 5, 9, 11, 9, 8, 11, 14, 6, 9, 5, 8, 5, 6, 9, 13, 7, 7, 5, 8, 14, 11, 7, 8, 7, 7, 9, 8, 5],
    },
}
TENSOR_ABI = {
    "activation_fp8": ((32, 1024, 2048), (2097152, 2048, 1), "torch.float8_e4m3fn", True),
    "activation_scale": ((32, 1024, 4), (4096, 1, 1024), "torch.int32", False),
    "weight_fp8": ((32, 6144, 2048), (12582912, 2048, 1), "torch.float8_e4m3fn", True),
    "weight_scale": ((32, 6144, 4), (24576, 1, 6144), "torch.int32", False),
    "out": ((32, 1024, 6144), (6291456, 6144, 1), "torch.bfloat16", True),
    "masked_m": ((32,), (1,), "torch.int32", True),
}
SGLANG_PYTHON = EXPECTED_SGLANG_ROOT / "python"
for path in (SGLANG_PYTHON, HARNESS_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import deep_gemm  # noqa: E402
import torch  # noqa: E402
from deep_gemm.utils.layout import (  # noqa: E402
    get_mk_alignment_for_contiguous_layout,
    set_mk_alignment_for_contiguous_layout,
)

from serving_native.runner import Runtime  # noqa: E402
from serving_native.workloads import get_workload  # noqa: E402
from sglang.srt.layers.deep_gemm_wrapper.entrypoint import (  # noqa: E402
    grouped_gemm_nt_f8f8bf16_masked,
)


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(fraction * len(ordered))))
    return ordered[index]


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "min_ms": min(values),
        "p10_ms": _percentile(values, 0.10),
        "median_ms": statistics.median(values),
        "mean_ms": statistics.mean(values),
        "p90_ms": _percentile(values, 0.90),
        "max_ms": max(values),
    }


def _nvidia_smi() -> list[dict[str, str]]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,clocks.sm,clocks.mem,temperature.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ]
    completed = subprocess.run(command, check=True, text=True, capture_output=True)
    keys = ("index", "uuid", "name", "sm_mhz", "mem_mhz", "temp_c", "power_w")
    return [
        dict(zip(keys, (field.strip() for field in line.split(","))))
        for line in completed.stdout.splitlines()
        if line.strip()
    ]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _deep_gemm_extension_path() -> Path:
    # sgl-deep-gemm 0.1.4 exposes _C as a tvm_ffi.Module rather than a Python
    # extension module, so `_C.__file__` does not exist.
    path = Path(deep_gemm.__file__).resolve().parent / "_C.so"
    if not path.is_file():
        raise FileNotFoundError(f"DeepGEMM extension missing: {path}")
    return path


def _deep_gemm_device_source_path() -> Path:
    path = (
        Path(deep_gemm.__file__).resolve().parent
        / "include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh"
    )
    if not path.is_file():
        raise FileNotFoundError(f"DeepGEMM device source missing: {path}")
    return path


def _require_static_contract() -> None:
    required_env = {
        "SGLANG_ROOT": str(PINNED_SGLANG_ROOT),
        "DEEP_GEMM_ROOT": str(PINNED_DEEP_GEMM_ROOT),
        "EXPECTED_DEEP_GEMM_VERSION": PINNED_DEEP_GEMM_VERSION,
        "EXPECTED_DEEP_GEMM_EXTENSION_SHA256": PINNED_DEEP_GEMM_EXTENSION_SHA256,
        "EXPECTED_DEEP_GEMM_DEVICE_SOURCE_SHA256": PINNED_DEEP_GEMM_DEVICE_SOURCE_SHA256,
        "SGLANG_GLM52_OPT": "0",
        "SGLANG_DEEPGEMM_PDL": "true",
        "SGLANG_JIT_DEEPGEMM_PRECOMPILE": "0",
        "SGLANG_JIT_DEEPGEMM_FAST_WARMUP": "0",
        "SGL_DG_USE_NVRTC": "0",
        "DG_JIT_USE_NVRTC": "0",
        "SGLANG_DEEPGEMM_SANITY_CHECK": "0",
        "CUDA_VISIBLE_DEVICES": "0,1,2,3",
        "DG_JIT_WITH_LINEINFO": "1",
        "DG_JIT_PTXAS_VERBOSE": "1",
        "DG_JIT_DUMP_ASM": "1",
        "DG_PRINT_CONFIGS": "1",
        "DG_USE_NVIDIA_TOOLS": "1",
    }
    mismatches = {
        key: {"observed": os.environ.get(key), "expected": expected}
        for key, expected in required_env.items()
        if os.environ.get(key) != expected
    }
    if mismatches:
        raise RuntimeError(f"production benchmark contract mismatch: {mismatches}")
    if EXPECTED_SGLANG_ROOT != PINNED_SGLANG_ROOT:
        raise RuntimeError(f"wrong SGLang root: {EXPECTED_SGLANG_ROOT}")
    if EXPECTED_DEEP_GEMM_ROOT != PINNED_DEEP_GEMM_ROOT:
        raise RuntimeError(f"wrong DeepGEMM root: {EXPECTED_DEEP_GEMM_ROOT}")
    sglang_cache = Path(os.environ.get("SGLANG_DG_CACHE_DIR", "")).resolve()
    deep_gemm_cache = Path(os.environ.get("DG_JIT_CACHE_DIR", "")).resolve()
    if sglang_cache != deep_gemm_cache:
        raise RuntimeError(
            "SGLANG_DG_CACHE_DIR and DG_JIT_CACHE_DIR must identify one cache: "
            f"{sglang_cache} != {deep_gemm_cache}"
        )


def _validate_workload_contract(
    workload: str, runtime: Runtime, inputs: dict[str, Any], counts: list[int]
) -> dict[str, Any]:
    spec = WORKLOAD_SPECS[workload]
    required_params = {
        "decode_m": spec["decode_m"],
        "experts_per_rank": 32,
        "expert_slab": 1024,
        "expected_m": spec["expected_m"],
        "valid_assignments": spec["valid_assignments"],
        "group_size": 128,
        "topk": 8,
        "k": 2048,
        "n": 6144,
    }
    observed_params = {
        key: runtime.workload.params.get(key) for key in required_params
    }
    if observed_params != required_params:
        raise AssertionError(
            f"production workload parameters drifted: {observed_params} != {required_params}"
        )
    if int(inputs["expected_m"]) != spec["expected_m"]:
        raise AssertionError("expected_m drifted")
    if counts != spec["masked_m"]:
        raise AssertionError(f"masked_m drifted for {workload}: {counts}")

    metadata = {}
    for key, (shape, stride, dtype, contiguous) in TENSOR_ABI.items():
        tensor = inputs[key]
        observed = (
            tuple(tensor.shape),
            tuple(tensor.stride()),
            str(tensor.dtype),
            bool(tensor.is_contiguous()),
        )
        expected = (shape, stride, dtype, contiguous)
        if observed != expected or not tensor.is_cuda:
            raise AssertionError(
                f"{key} ABI drifted: observed={observed}, device={tensor.device}; "
                f"expected={expected} on CUDA"
            )
        metadata[key] = _tensor_meta(tensor)
    return metadata


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(text)
    os.replace(temporary, path)


def _git_state(path: Path) -> dict[str, Any]:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=path,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--short"],
        cwd=path,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.splitlines()
    return {"root": str(path), "head": head, "status": status}


def _active_rows(out: torch.Tensor, counts: list[int]) -> torch.Tensor:
    rows = [out[expert, :count] for expert, count in enumerate(counts) if count]
    return torch.cat(rows, dim=0) if rows else out.new_empty((0, out.shape[-1]))


def _call_entrypoint(inputs: dict[str, Any], out: torch.Tensor) -> Any:
    return grouped_gemm_nt_f8f8bf16_masked(
        (inputs["activation_fp8"], inputs["activation_scale"]),
        (inputs["weight_fp8"], inputs["weight_scale"]),
        out,
        inputs["masked_m"],
        inputs["expected_m"],
    )


@contextmanager
def _configured_knobs(*, alignment: int | None, num_sms: int | None):
    original_alignment = int(get_mk_alignment_for_contiguous_layout())
    original_num_sms = int(deep_gemm.get_num_sms())
    try:
        if alignment is not None:
            set_mk_alignment_for_contiguous_layout(alignment)
        if num_sms is not None:
            deep_gemm.set_num_sms(num_sms)
        yield
    finally:
        if num_sms is not None:
            deep_gemm.set_num_sms(original_num_sms)
        if alignment is not None:
            set_mk_alignment_for_contiguous_layout(original_alignment)


def _with_knobs(
    inputs: dict[str, Any],
    out: torch.Tensor,
    *,
    alignment: int | None,
    num_sms: int | None,
) -> Any:
    with _configured_knobs(alignment=alignment, num_sms=num_sms):
        return _call_entrypoint(inputs, out)


def _time_one(fn: Callable[[], Any]) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end))


def _check_correctness(
    inputs: dict[str, Any],
    counts: list[int],
    *,
    alignment: int | None,
    num_sms: int | None,
) -> dict[str, Any]:
    reference_out = torch.full_like(inputs["out"], float("nan"))
    candidate_out = torch.full_like(inputs["out"], float("nan"))
    reference_return = _call_entrypoint(inputs, reference_out)
    candidate_return = _with_knobs(
        inputs,
        candidate_out,
        alignment=alignment,
        num_sms=num_sms,
    )
    torch.cuda.synchronize()
    reference = _active_rows(reference_out, counts).float()
    candidate = _active_rows(candidate_out, counts).float()
    finite = bool(torch.isfinite(candidate).all().item())
    abs_diff = (candidate - reference).abs()
    max_abs = float(abs_diff.max().item()) if abs_diff.numel() else 0.0
    denom = reference.abs().clamp_min(1.0e-12)
    max_rel = float((abs_diff / denom).max().item()) if abs_diff.numel() else 0.0
    allclose = bool(
        torch.allclose(reference, candidate, rtol=2.0e-2, atol=2.0e-2, equal_nan=False)
    )
    try:
        calc_diff = float(deep_gemm.testing.calc_diff(candidate, reference))
    except Exception:
        calc_diff = None
    if not finite or not allclose:
        raise AssertionError(
            f"candidate mismatch: finite={finite} allclose={allclose} "
            f"max_abs={max_abs} max_rel={max_rel} calc_diff={calc_diff}"
        )
    return_contract_matches = (
        type(reference_return) is type(candidate_return)
        and (reference_return is reference_out) == (candidate_return is candidate_out)
    )
    if not return_contract_matches:
        raise AssertionError(
            "candidate return contract differs from stock: "
            f"reference={type(reference_return).__name__}/is_out={reference_return is reference_out}, "
            f"candidate={type(candidate_return).__name__}/is_out={candidate_return is candidate_out}"
        )
    return {
        "finite": finite,
        "allclose_rtol_2e-2_atol_2e-2": allclose,
        "max_abs": max_abs,
        "max_rel": max_rel,
        "calc_diff": calc_diff,
        "active_rows": int(reference.shape[0]),
        "return_contract": {
            "reference_type": type(reference_return).__name__,
            "reference_is_out": reference_return is reference_out,
            "candidate_type": type(candidate_return).__name__,
            "candidate_is_out": candidate_return is candidate_out,
            "matches": return_contract_matches,
        },
    }


def _run_session(
    inputs: dict[str, Any],
    counts: list[int],
    *,
    alignment: int | None,
    num_sms: int | None,
    warmup: int,
    repeat: int,
) -> dict[str, Any]:
    reference_out = torch.empty_like(inputs["out"])
    candidate_out = torch.empty_like(inputs["out"])
    reference_launch = lambda: _call_entrypoint(inputs, reference_out)
    candidate_launch = lambda: _with_knobs(
        inputs,
        candidate_out,
        alignment=alignment,
        num_sms=num_sms,
    )

    for index in range(warmup):
        order = (
            (reference_launch, candidate_launch)
            if index % 2 == 0
            else (candidate_launch, reference_launch)
        )
        for fn in order:
            fn()
            torch.cuda.synchronize()

    def reference_measure() -> float:
        return _time_one(reference_launch)

    def candidate_measure() -> float:
        # Configuration is setup, not kernel work. Apply it before recording
        # the start event and keep it scoped until the measured launch finishes.
        with _configured_knobs(alignment=alignment, num_sms=num_sms):
            return _time_one(lambda: _call_entrypoint(inputs, candidate_out))

    reference_ms: list[float] = []
    candidate_ms: list[float] = []
    for index in range(repeat):
        order = (
            (("reference", reference_measure), ("candidate", candidate_measure))
            if index % 2 == 0
            else (("candidate", candidate_measure), ("reference", reference_measure))
        )
        for label, fn in order:
            value = fn()
            (reference_ms if label == "reference" else candidate_ms).append(value)

    ratios = [ref / cand for ref, cand in zip(reference_ms, candidate_ms)]
    correctness = _check_correctness(
        inputs,
        counts,
        alignment=alignment,
        num_sms=num_sms,
    )
    return {
        "clocks_after": _nvidia_smi(),
        "correctness_after_timing": correctness,
        "reference_ms": reference_ms,
        "candidate_ms": candidate_ms,
        "paired_speedup": ratios,
        "reference": _summary(reference_ms),
        "candidate": _summary(candidate_ms),
        "speedup": _summary(ratios),
        "passes_3pct_paired_median_gate": statistics.median(ratios) >= 1.03,
        "paired_faster_count": sum(value > 1.0 for value in ratios),
        "paired_slower_count": sum(value < 1.0 for value in ratios),
    }


def _tensor_meta(tensor: torch.Tensor) -> dict[str, Any]:
    return {
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "contiguous": tensor.is_contiguous(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", choices=WORKLOADS, required=True)
    parser.add_argument("--alignment", type=int, choices=(16, 32, 64, 96, 128), required=True)
    parser.add_argument("--num-sms", type=int)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--sessions", type=int, default=3)
    parser.add_argument("--campaign-id", required=True)
    parser.add_argument("--log-path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.sessions != 3 or args.repeat != 30 or args.warmup != 5:
        raise RuntimeError(
            "authoritative production evidence requires sessions=3, repeat=30, warmup=5"
        )
    if not args.campaign_id.strip():
        raise RuntimeError("campaign id must be non-empty")
    _require_static_contract()

    package_path = Path(deep_gemm.__file__).resolve()
    distribution_version = importlib.metadata.version("sgl-deep-gemm")
    extension_path = _deep_gemm_extension_path()
    extension_sha256 = _sha256(extension_path)
    device_source_path = _deep_gemm_device_source_path()
    device_source_sha256 = _sha256(device_source_path)
    python_sha256 = _sha256(package_path)
    if EXPECTED_DEEP_GEMM_ROOT not in package_path.parents:
        raise RuntimeError(
            f"wrong DeepGEMM import: {package_path}; "
            f"expected under {EXPECTED_DEEP_GEMM_ROOT}"
        )
    if distribution_version != PINNED_DEEP_GEMM_VERSION:
        raise RuntimeError(
            f"wrong DeepGEMM distribution: {distribution_version}; "
            f"expected {PINNED_DEEP_GEMM_VERSION}"
        )
    if python_sha256 != PINNED_DEEP_GEMM_PYTHON_SHA256:
        raise RuntimeError(f"wrong DeepGEMM Python SHA256: {python_sha256}")
    if extension_sha256 != PINNED_DEEP_GEMM_EXTENSION_SHA256:
        raise RuntimeError(
            f"wrong DeepGEMM extension SHA256: {extension_sha256}; "
            f"expected {PINNED_DEEP_GEMM_EXTENSION_SHA256}"
        )
    if device_source_sha256 != PINNED_DEEP_GEMM_DEVICE_SOURCE_SHA256:
        raise RuntimeError(
            f"wrong DeepGEMM device-source SHA256: {device_source_sha256}; "
            f"expected {PINNED_DEEP_GEMM_DEVICE_SOURCE_SHA256}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    import sglang

    resolved_sglang = Path(sglang.__file__).resolve()
    if EXPECTED_SGLANG_ROOT not in resolved_sglang.parents:
        raise RuntimeError(
            f"wrong SGLang import: {resolved_sglang}; expected under {EXPECTED_SGLANG_ROOT}"
        )
    if int(get_mk_alignment_for_contiguous_layout()) != 128:
        raise RuntimeError("stock DeepGEMM alignment must be 128 before measurement")

    runtime = Runtime(get_workload(args.workload))
    if not bool(deep_gemm.get_pdl()):
        runtime.close()
        raise RuntimeError("production W2 measurement requires DeepGEMM PDL enabled")
    result = None
    try:
        inputs = runtime.build_inputs()
        counts = [int(value) for value in inputs["masked_m"].cpu().tolist()]
        tensor_abi = _validate_workload_contract(
            args.workload, runtime, inputs, counts
        )

        correctness_before = _check_correctness(
            inputs,
            counts,
            alignment=args.alignment,
            num_sms=args.num_sms,
        )
        sessions = []
        for session_index in range(args.sessions):
            sessions.append(
                {
                    "index": session_index,
                    "clocks_before": _nvidia_smi(),
                    **_run_session(
                        inputs,
                        counts,
                        alignment=args.alignment,
                        num_sms=args.num_sms,
                        warmup=args.warmup,
                        repeat=args.repeat,
                    ),
                }
            )

        # Rebuild every allocation after timing and repeat the poisoned-output
        # check.  Runtime's fixed seeds keep the comparison reproducible while
        # distinct storage catches stale output or allocation-identity tricks.
        fresh_inputs = runtime.build_inputs()
        fresh_counts = [int(value) for value in fresh_inputs["masked_m"].cpu().tolist()]
        _validate_workload_contract(args.workload, runtime, fresh_inputs, fresh_counts)
        correctness_fresh = _check_correctness(
            fresh_inputs,
            fresh_counts,
            alignment=args.alignment,
            num_sms=args.num_sms,
        )
        fresh_storage_is_distinct = all(
            fresh_inputs[key].data_ptr() != inputs[key].data_ptr()
            for key in (
                "activation_fp8",
                "activation_scale",
                "weight_fp8",
                "weight_scale",
                "out",
                "masked_m",
            )
        )
        if not fresh_storage_is_distinct:
            raise AssertionError("fresh-input correctness reused input storage")

        all_ratios = [value for session in sessions for value in session["paired_speedup"]]
        result = {
            "schema_version": 2,
            "benchmark": "glm52_production_moe_w2_grouped_decode",
            "campaign_id": args.campaign_id,
            "measurement_contract": {
                "sessions": args.sessions,
                "warmup": args.warmup,
                "repeat": args.repeat,
                "alternating_order": True,
                "gate": "median(reference_ms / candidate_ms) >= 1.03",
            },
            "log_path": str(args.log_path.resolve()) if args.log_path else None,
            "harness_path": str(Path(__file__).resolve()),
            "harness_sha256": _sha256(Path(__file__).resolve()),
            "workload": args.workload,
            "params": runtime.workload.params,
            "masked_m": counts,
            "masked_m_sum": sum(counts),
            "masked_m_max": max(counts),
            "production_call_contract": {
                "entrypoint": (
                    "sglang.srt.layers.deep_gemm_wrapper.entrypoint."
                    "grouped_gemm_nt_f8f8bf16_masked"
                ),
                "expected_m": int(inputs["expected_m"]),
                "overlap_args": None,
                "recipe_a": None,
                "recipe_b": None,
                "max_block_n_default": 256,
                "stream": int(torch.cuda.current_stream().cuda_stream),
                "is_current_stream_capturing": bool(
                    torch.cuda.is_current_stream_capturing()
                ),
            },
            "candidate_knobs": {
                "alignment": args.alignment,
                "num_sms": args.num_sms,
            },
            "stock_knobs": {
                "alignment": int(get_mk_alignment_for_contiguous_layout()),
                "num_sms": int(deep_gemm.get_num_sms()),
                "pdl": bool(deep_gemm.get_pdl()),
            },
            "correctness_before_timing": correctness_before,
            "correctness_after_timing_fresh_inputs": correctness_fresh,
            "fresh_input_storage_distinct": fresh_storage_is_distinct,
            "sessions": sessions,
            "aggregate_paired_speedup": _summary(all_ratios),
            "aggregate_passes_3pct_gate": statistics.median(all_ratios) >= 1.03,
            "tensor_abi": tensor_abi,
            "environment": {
                "torch": torch.__version__,
                "torch_cuda": torch.version.cuda,
                "python": sys.version,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "sglang_root": str(EXPECTED_SGLANG_ROOT),
                "sglang_import": str(resolved_sglang),
                "deep_gemm_import": str(package_path),
                "deep_gemm_version": getattr(deep_gemm, "__version__", None),
                "deep_gemm_distribution_version": distribution_version,
                "deep_gemm_python_sha256": python_sha256,
                "deep_gemm_extension": str(extension_path),
                "deep_gemm_extension_sha256": extension_sha256,
                "deep_gemm_device_source": str(device_source_path),
                "deep_gemm_device_source_sha256": device_source_sha256,
                "dg_jit_cache_dir": os.environ.get("DG_JIT_CACHE_DIR"),
                "sglang_dg_cache_dir": os.environ.get("SGLANG_DG_CACHE_DIR"),
                "active_gpu": _nvidia_smi()[0],
                "contract_environment": {
                    key: os.environ.get(key)
                    for key in (
                        "SGLANG_ROOT",
                        "DEEP_GEMM_ROOT",
                        "SGLANG_GLM52_OPT",
                        "SGLANG_DEEPGEMM_PDL",
                        "SGLANG_JIT_DEEPGEMM_PRECOMPILE",
                        "SGLANG_JIT_DEEPGEMM_FAST_WARMUP",
                        "SGL_DG_USE_NVRTC",
                        "DG_JIT_USE_NVRTC",
                        "SGLANG_DEEPGEMM_SANITY_CHECK",
                        "CUDA_VISIBLE_DEVICES",
                        "DG_JIT_WITH_LINEINFO",
                        "DG_JIT_PTXAS_VERBOSE",
                        "DG_JIT_DUMP_ASM",
                        "DG_PRINT_CONFIGS",
                        "DG_USE_NVIDIA_TOOLS",
                    )
                },
                "gpu": _nvidia_smi(),
                "kernel_harness_git": _git_state(HARNESS_ROOT),
                "sglang_git": _git_state(EXPECTED_SGLANG_ROOT),
            },
        }
    finally:
        pdl_policy = runtime.restore_production_deep_gemm_pdl()
        runtime.close()

    assert result is not None
    result["stock_knobs"]["pdl_policy"] = pdl_policy
    rendered = json.dumps(result, indent=2, sort_keys=True)
    print(rendered, flush=True)
    if args.output:
        if args.output.exists():
            raise FileExistsError(
                f"refusing to overwrite paired evidence: {args.output}"
            )
        _atomic_write_text(args.output, rendered + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
