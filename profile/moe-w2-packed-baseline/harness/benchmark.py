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
EXPECTED_SGLANG_ROOT = Path(
    os.environ.get(
        "SGLANG_ROOT",
        "/home/qinhaiyan/glm52-goal-runs/07-moe_w2_decode_kernel/sglang",
    )
).resolve()
EXPECTED_DEEP_GEMM_ROOT = (
    Path(os.environ["DEEP_GEMM_ROOT"]).resolve()
    if os.environ.get("DEEP_GEMM_ROOT")
    else None
)
EXPECTED_DEEP_GEMM_VERSION = os.environ.get("EXPECTED_DEEP_GEMM_VERSION")
EXPECTED_DEEP_GEMM_EXTENSION_SHA256 = os.environ.get(
    "EXPECTED_DEEP_GEMM_EXTENSION_SHA256"
)
EXPECTED_DEEP_GEMM_DEVICE_SOURCE_SHA256 = os.environ.get(
    "EXPECTED_DEEP_GEMM_DEVICE_SOURCE_SHA256"
)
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
    parser.add_argument("--alignment", type=int, choices=(32, 64, 96, 128))
    parser.add_argument("--num-sms", type=int)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--sessions", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    package_path = Path(deep_gemm.__file__).resolve()
    distribution_version = importlib.metadata.version("sgl-deep-gemm")
    extension_path = _deep_gemm_extension_path()
    extension_sha256 = _sha256(extension_path)
    device_source_path = _deep_gemm_device_source_path()
    device_source_sha256 = _sha256(device_source_path)
    if (
        EXPECTED_DEEP_GEMM_ROOT is not None
        and EXPECTED_DEEP_GEMM_ROOT not in package_path.parents
    ):
        raise RuntimeError(
            f"wrong DeepGEMM import: {package_path}; "
            f"expected under {EXPECTED_DEEP_GEMM_ROOT}"
        )
    if (
        EXPECTED_DEEP_GEMM_VERSION is not None
        and distribution_version != EXPECTED_DEEP_GEMM_VERSION
    ):
        raise RuntimeError(
            f"wrong DeepGEMM distribution: {distribution_version}; "
            f"expected {EXPECTED_DEEP_GEMM_VERSION}"
        )
    if (
        EXPECTED_DEEP_GEMM_EXTENSION_SHA256 is not None
        and extension_sha256 != EXPECTED_DEEP_GEMM_EXTENSION_SHA256
    ):
        raise RuntimeError(
            f"wrong DeepGEMM extension SHA256: {extension_sha256}; "
            f"expected {EXPECTED_DEEP_GEMM_EXTENSION_SHA256}"
        )
    if (
        EXPECTED_DEEP_GEMM_DEVICE_SOURCE_SHA256 is not None
        and device_source_sha256 != EXPECTED_DEEP_GEMM_DEVICE_SOURCE_SHA256
    ):
        raise RuntimeError(
            f"wrong DeepGEMM device-source SHA256: {device_source_sha256}; "
            f"expected {EXPECTED_DEEP_GEMM_DEVICE_SOURCE_SHA256}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    import sglang

    resolved_sglang = Path(sglang.__file__).resolve()
    if EXPECTED_SGLANG_ROOT not in resolved_sglang.parents:
        raise RuntimeError(
            f"wrong SGLang import: {resolved_sglang}; expected under {EXPECTED_SGLANG_ROOT}"
        )

    runtime = Runtime(get_workload(args.workload))
    try:
        inputs = runtime.build_inputs()
        counts = [int(value) for value in inputs["masked_m"].cpu().tolist()]
        if sum(counts) != runtime.workload.params["valid_assignments"]:
            raise AssertionError("masked_m assignment sum changed")
        if inputs["activation_scale"].dtype != torch.int32 or inputs["weight_scale"].dtype != torch.int32:
            raise AssertionError("packed int32 UE8M0 scale ABI is required")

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
            "schema_version": 1,
            "benchmark": "glm52_production_moe_w2_grouped_decode",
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
            "tensor_abi": {
                key: _tensor_meta(inputs[key])
                for key in (
                    "activation_fp8",
                    "activation_scale",
                    "weight_fp8",
                    "weight_scale",
                    "out",
                    "masked_m",
                )
            },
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
                "deep_gemm_python_sha256": _sha256(package_path),
                "deep_gemm_extension": str(extension_path),
                "deep_gemm_extension_sha256": extension_sha256,
                "deep_gemm_device_source": str(device_source_path),
                "deep_gemm_device_source_sha256": device_source_sha256,
                "dg_jit_cache_dir": os.environ.get("DG_JIT_CACHE_DIR"),
                "sglang_dg_cache_dir": os.environ.get("SGLANG_DG_CACHE_DIR"),
                "gpu": _nvidia_smi(),
                "kernel_harness_git": _git_state(HARNESS_ROOT),
                "sglang_git": _git_state(EXPECTED_SGLANG_ROOT),
            },
        }
        rendered = json.dumps(result, indent=2, sort_keys=True)
        print(rendered, flush=True)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n")
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
