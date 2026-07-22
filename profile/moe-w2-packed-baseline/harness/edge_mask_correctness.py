#!/usr/bin/env python3
"""Stress production W2 masked grouped GEMM correctness at mask boundaries.

This is a correctness-only companion to ``benchmark.py``.  Each edge case
builds two independent deterministic production-ABI input sets, poisons both
fresh outputs with NaNs, and compares stock DeepGEMM with one requested
alignment/SM configuration on active rows only.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any


HARNESS_ROOT = Path(__file__).resolve().parents[3]
PINNED_SGLANG_ROOT = Path(
    "/home/qinhaiyan/glm52-goal-runs/07-moe_w2_decode_kernel/sglang"
).resolve()
SGLANG_ROOT = Path(os.environ.get("SGLANG_ROOT", PINNED_SGLANG_ROOT)).resolve()
PINNED_DEEP_GEMM_ROOT = (
    PINNED_SGLANG_ROOT / "build/deep-gemm-stock-0.1.4.post1"
).resolve()
DEEP_GEMM_ROOT = Path(
    os.environ.get("DEEP_GEMM_ROOT", PINNED_DEEP_GEMM_ROOT)
).resolve()
DEFAULT_JIT_CACHE = (
    HARNESS_ROOT / "profile/moe-w2-edge-mask-correctness/cache"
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
WORKLOADS = (
    "moe_w2_grouped_decode_m16",
    "moe_w2_grouped_decode_m32",
    "moe_w2_grouped_decode_m16_current_source_m5",
    "moe_w2_grouped_decode_m32_current_source_m9",
)
EXPECTED_M = {
    "moe_w2_grouped_decode_m16": 4,
    "moe_w2_grouped_decode_m32": 8,
    "moe_w2_grouped_decode_m16_current_source_m5": 5,
    "moe_w2_grouped_decode_m32_current_source_m9": 9,
}
TENSOR_ABI = {
    "activation_fp8": ((32, 1024, 2048), (2097152, 2048, 1), "torch.float8_e4m3fn", True),
    "activation_scale": ((32, 1024, 4), (4096, 1, 1024), "torch.int32", False),
    "weight_fp8": ((32, 6144, 2048), (12582912, 2048, 1), "torch.float8_e4m3fn", True),
    "weight_scale": ((32, 6144, 4), (24576, 1, 6144), "torch.int32", False),
    "out": ((32, 1024, 6144), (6291456, 6144, 1), "torch.bfloat16", True),
    "masked_m": ((32,), (1,), "torch.int32", True),
}
INPUT_KEYS = (
    "activation_fp8",
    "activation_scale",
    "weight_fp8",
    "weight_scale",
)

# Keep the stock SGLang replacement disabled and isolate JIT artifacts before
# importing either SGLang or DeepGEMM.
os.environ["SGLANG_GLM52_OPT"] = "0"
os.environ["SGLANG_DEEPGEMM_PDL"] = "1"
os.environ["SGLANG_JIT_DEEPGEMM_PRECOMPILE"] = "0"
os.environ["SGLANG_JIT_DEEPGEMM_FAST_WARMUP"] = "0"
os.environ["SGL_DG_USE_NVRTC"] = "0"
os.environ["DG_JIT_USE_NVRTC"] = "0"
os.environ["SGLANG_DEEPGEMM_SANITY_CHECK"] = "0"
os.environ.setdefault("SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK", "1024")
os.environ["SGLANG_DG_CACHE_DIR"] = str(DEFAULT_JIT_CACHE)
os.environ["DG_JIT_CACHE_DIR"] = str(DEFAULT_JIT_CACHE)
os.environ.setdefault("DG_PRINT_CONFIGS", "1")
sys.path[:0] = [
    str(DEEP_GEMM_ROOT),
    str(SGLANG_ROOT / "python"),
    str(HARNESS_ROOT),
]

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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def _deep_gemm_extension_path() -> Path:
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


def _validate_provenance() -> dict[str, Any]:
    if SGLANG_ROOT != PINNED_SGLANG_ROOT:
        raise RuntimeError(
            f"wrong SGLang root: {SGLANG_ROOT}; expected {PINNED_SGLANG_ROOT}"
        )
    if DEEP_GEMM_ROOT != PINNED_DEEP_GEMM_ROOT:
        raise RuntimeError(
            f"wrong DeepGEMM overlay: {DEEP_GEMM_ROOT}; "
            f"expected {PINNED_DEEP_GEMM_ROOT}"
        )

    package_path = Path(deep_gemm.__file__).resolve()
    if DEEP_GEMM_ROOT not in package_path.parents:
        raise RuntimeError(
            f"wrong DeepGEMM import: {package_path}; expected under {DEEP_GEMM_ROOT}"
        )
    distribution_version = importlib.metadata.version("sgl-deep-gemm")
    if distribution_version != PINNED_DEEP_GEMM_VERSION:
        raise RuntimeError(
            f"wrong DeepGEMM distribution: {distribution_version}; "
            f"expected {PINNED_DEEP_GEMM_VERSION}"
        )

    extension_path = _deep_gemm_extension_path()
    device_source_path = _deep_gemm_device_source_path()
    observed_hashes = {
        "python": _sha256(package_path),
        "extension": _sha256(extension_path),
        "device_source": _sha256(device_source_path),
    }
    expected_hashes = {
        "python": PINNED_DEEP_GEMM_PYTHON_SHA256,
        "extension": PINNED_DEEP_GEMM_EXTENSION_SHA256,
        "device_source": PINNED_DEEP_GEMM_DEVICE_SOURCE_SHA256,
    }
    if observed_hashes != expected_hashes:
        raise RuntimeError(
            "DeepGEMM provenance hash mismatch: "
            f"observed={observed_hashes} expected={expected_hashes}"
        )

    import sglang

    sglang_import = Path(sglang.__file__).resolve()
    if SGLANG_ROOT not in sglang_import.parents:
        raise RuntimeError(
            f"wrong SGLang import: {sglang_import}; expected under {SGLANG_ROOT}"
        )

    sglang_cache = Path(os.environ["SGLANG_DG_CACHE_DIR"]).resolve()
    deep_gemm_cache = Path(os.environ["DG_JIT_CACHE_DIR"]).resolve()
    if sglang_cache != deep_gemm_cache:
        raise RuntimeError(
            "SGLANG_DG_CACHE_DIR and DG_JIT_CACHE_DIR must resolve to one "
            f"isolated cache: {sglang_cache} != {deep_gemm_cache}"
        )
    if sglang_cache != DEFAULT_JIT_CACHE:
        raise RuntimeError(
            f"edge correctness cache escaped isolation: {sglang_cache} != "
            f"{DEFAULT_JIT_CACHE}"
        )
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,2,3":
        raise RuntimeError(
            "run this CUDA checker through with_all_gpus_lock.sh; expected "
            "CUDA_VISIBLE_DEVICES=0,1,2,3"
        )
    required_env = {
        "SGLANG_GLM52_OPT": "0",
        "SGLANG_DEEPGEMM_PDL": "1",
        "SGLANG_JIT_DEEPGEMM_PRECOMPILE": "0",
        "SGLANG_JIT_DEEPGEMM_FAST_WARMUP": "0",
        "SGL_DG_USE_NVRTC": "0",
        "DG_JIT_USE_NVRTC": "0",
        "SGLANG_DEEPGEMM_SANITY_CHECK": "0",
    }
    drift = {
        key: os.environ.get(key)
        for key, expected in required_env.items()
        if os.environ.get(key) != expected
    }
    if drift:
        raise RuntimeError(f"edge correctness environment drifted: {drift}")
    if torch.cuda.device_count() != 4:
        raise RuntimeError(
            f"four-GPU lock exposure drifted: {torch.cuda.device_count()} devices"
        )
    device_names = [torch.cuda.get_device_name(index) for index in range(4)]
    if any("B200" not in name for name in device_names):
        raise RuntimeError(f"edge checker requires four B200 devices: {device_names}")

    return {
        "sglang_root": str(SGLANG_ROOT),
        "sglang_import": str(sglang_import),
        "deep_gemm_root": str(DEEP_GEMM_ROOT),
        "deep_gemm_import": str(package_path),
        "deep_gemm_distribution_version": distribution_version,
        "deep_gemm_extension": str(extension_path),
        "deep_gemm_device_source": str(device_source_path),
        "sha256": observed_hashes,
        "jit_cache": str(deep_gemm_cache),
        "visible_device_names": device_names,
    }


def _tensor_meta(tensor: torch.Tensor) -> dict[str, Any]:
    return {
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "contiguous": bool(tensor.is_contiguous()),
    }


def _validate_production_tensor_abi(inputs: dict[str, Any]) -> dict[str, Any]:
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
                f"{key} ABI mismatch: observed={observed} device={tensor.device}; "
                f"expected={expected} on CUDA"
            )
        metadata[key] = _tensor_meta(tensor)
    return metadata


def _edge_cases(experts: int, slab: int) -> list[dict[str, Any]]:
    if experts != 32 or slab != 1024:
        raise AssertionError(
            f"edge suite is fixed to E=32, slab=1024; got E={experts}, slab={slab}"
        )

    placements = (
        (
            "front_loaded_boundaries",
            {0: 31, 1: 32, 2: 33, 3: 127, 4: 1024},
        ),
        (
            "scattered_boundaries_with_empty_ends",
            {1: 1024, 7: 127, 15: 33, 23: 32, 30: 31},
        ),
        (
            "small_tile_boundaries_15_16_17",
            {2: 15, 11: 16, 27: 17},
        ),
    )
    cases = []
    required_counts = {0, 15, 16, 17, 31, 32, 33, 127, 1024}
    for name, nonzero in placements:
        counts = [0] * experts
        for expert, count in nonzero.items():
            counts[expert] = count
        if any(count < 0 or count > slab for count in counts):
            raise AssertionError(f"{name} contains a count outside slab={slab}")
        cases.append(
            {
                "name": name,
                "counts": counts,
                "empty_experts": [
                    expert for expert, count in enumerate(counts) if count == 0
                ],
            }
        )
    observed_counts = {count for case in cases for count in case["counts"]}
    if not required_counts.issubset(observed_counts):
        raise AssertionError(
            f"edge suite misses required counts: {sorted(required_counts-observed_counts)}"
        )
    return cases


def _active_rows(out: torch.Tensor, counts: list[int]) -> torch.Tensor:
    rows = [out[expert, :count] for expert, count in enumerate(counts) if count]
    return torch.cat(rows, dim=0) if rows else out.new_empty((0, out.shape[-1]))


def _call_entrypoint(inputs: dict[str, Any]) -> Any:
    return grouped_gemm_nt_f8f8bf16_masked(
        (inputs["activation_fp8"], inputs["activation_scale"]),
        (inputs["weight_fp8"], inputs["weight_scale"]),
        inputs["out"],
        inputs["masked_m"],
        inputs["expected_m"],
    )


@contextmanager
def _configured_candidate(*, alignment: int, num_sms: int | None):
    original_alignment = int(get_mk_alignment_for_contiguous_layout())
    original_num_sms = int(deep_gemm.get_num_sms())
    try:
        set_mk_alignment_for_contiguous_layout(alignment)
        if num_sms is not None:
            deep_gemm.set_num_sms(num_sms)
        yield
    finally:
        if num_sms is not None:
            deep_gemm.set_num_sms(original_num_sms)
        set_mk_alignment_for_contiguous_layout(original_alignment)


def _validate_independent_inputs(
    reference_inputs: dict[str, Any], candidate_inputs: dict[str, Any]
) -> tuple[dict[str, bool], dict[str, bool]]:
    storage_distinct = {
        key: reference_inputs[key].data_ptr() != candidate_inputs[key].data_ptr()
        for key in (*INPUT_KEYS, "out", "masked_m")
    }
    contents_equal = {
        key: bool(torch.equal(reference_inputs[key], candidate_inputs[key]))
        for key in (*INPUT_KEYS, "masked_m")
    }
    if not all(storage_distinct.values()):
        raise AssertionError(f"stock/candidate storage alias: {storage_distinct}")
    if not all(contents_equal.values()):
        raise AssertionError(f"stock/candidate input contents differ: {contents_equal}")
    return storage_distinct, contents_equal


def _return_contract(value: Any, out: torch.Tensor) -> dict[str, Any]:
    return {
        "type": type(value).__name__,
        "is_out": value is out,
        "is_none": value is None,
    }


def _run_case(
    runtime: Runtime,
    case: dict[str, Any],
    *,
    alignment: int,
    num_sms: int | None,
    stock_alignment: int,
    stock_num_sms: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    counts = case["counts"]
    reference_inputs = runtime.build_inputs()
    candidate_inputs = runtime.build_inputs()
    reference_inputs["masked_m"] = torch.tensor(
        counts, device=runtime.device, dtype=torch.int32
    )
    candidate_inputs["masked_m"] = torch.tensor(
        counts, device=runtime.device, dtype=torch.int32
    )
    reference_inputs["out"].fill_(float("nan"))
    candidate_inputs["out"].fill_(float("nan"))

    reference_abi = _validate_production_tensor_abi(reference_inputs)
    candidate_abi = _validate_production_tensor_abi(candidate_inputs)
    if reference_abi != candidate_abi:
        raise AssertionError("stock/candidate tensor ABI differs")
    if reference_inputs["expected_m"] != candidate_inputs["expected_m"]:
        raise AssertionError("stock/candidate expected_m differs")

    storage_distinct, contents_equal = _validate_independent_inputs(
        reference_inputs, candidate_inputs
    )
    reference_active_before = _active_rows(reference_inputs["out"], counts)
    candidate_active_before = _active_rows(candidate_inputs["out"], counts)
    poisoned_active_before = {
        "reference": bool(torch.isnan(reference_active_before).all().item()),
        "candidate": bool(torch.isnan(candidate_active_before).all().item()),
    }
    if not all(poisoned_active_before.values()):
        raise AssertionError("active rows were not NaN-poisoned before launch")

    if int(get_mk_alignment_for_contiguous_layout()) != stock_alignment:
        raise AssertionError("stock alignment changed before reference launch")
    if int(deep_gemm.get_num_sms()) != stock_num_sms:
        raise AssertionError("stock SM allocation changed before reference launch")

    stream_before = int(torch.cuda.current_stream().cuda_stream)
    reference_return = _call_entrypoint(reference_inputs)
    with _configured_candidate(alignment=alignment, num_sms=num_sms):
        candidate_return = _call_entrypoint(candidate_inputs)
    torch.cuda.synchronize()
    stream_after = int(torch.cuda.current_stream().cuda_stream)

    if int(get_mk_alignment_for_contiguous_layout()) != stock_alignment:
        raise AssertionError("candidate alignment was not restored")
    if int(deep_gemm.get_num_sms()) != stock_num_sms:
        raise AssertionError("candidate SM allocation was not restored")
    if stream_after != stream_before:
        raise AssertionError("current CUDA stream changed across the comparison")

    reference_mask_after = [
        int(value) for value in reference_inputs["masked_m"].cpu().tolist()
    ]
    candidate_mask_after = [
        int(value) for value in candidate_inputs["masked_m"].cpu().tolist()
    ]
    mask_unmodified = reference_mask_after == counts == candidate_mask_after
    if not mask_unmodified:
        raise AssertionError("masked_m was modified by a grouped-GEMM call")

    reference = _active_rows(reference_inputs["out"], counts).float()
    candidate = _active_rows(candidate_inputs["out"], counts).float()
    finite = {
        "reference": bool(torch.isfinite(reference).all().item()),
        "candidate": bool(torch.isfinite(candidate).all().item()),
    }
    abs_diff = (candidate - reference).abs()
    max_abs = float(abs_diff.max().item()) if abs_diff.numel() else 0.0
    denom = reference.abs().clamp_min(1.0e-12)
    max_rel = float((abs_diff / denom).max().item()) if abs_diff.numel() else 0.0
    allclose = bool(
        torch.allclose(reference, candidate, rtol=2.0e-2, atol=2.0e-2)
    )
    try:
        calc_diff = float(deep_gemm.testing.calc_diff(candidate, reference))
        calc_diff_error = None
    except Exception as exc:  # diagnostic only; allclose remains the gate
        calc_diff = None
        calc_diff_error = f"{type(exc).__name__}: {exc}"

    reference_contract = _return_contract(
        reference_return, reference_inputs["out"]
    )
    candidate_contract = _return_contract(
        candidate_return, candidate_inputs["out"]
    )
    return_contract_matches = reference_contract == candidate_contract
    passed = all(finite.values()) and allclose and return_contract_matches
    result = {
        "name": case["name"],
        "masked_m": counts,
        "masked_m_sum": sum(counts),
        "masked_m_max": max(counts),
        "empty_experts": case["empty_experts"],
        "expected_m": int(reference_inputs["expected_m"]),
        "independent_storage": storage_distinct,
        "identical_input_contents": contents_equal,
        "nan_poisoned_active_before_launch": poisoned_active_before,
        "masked_m_unmodified": mask_unmodified,
        "active_rows_compared": int(reference.shape[0]),
        "active_values_compared": int(reference.numel()),
        "finite_active_output": finite,
        "allclose_rtol_2e_2_atol_2e_2": allclose,
        "max_abs": max_abs,
        "max_rel": max_rel,
        "calc_diff": calc_diff,
        "calc_diff_error": calc_diff_error,
        "return_contract": {
            "reference": reference_contract,
            "candidate": candidate_contract,
            "matches": return_contract_matches,
        },
        "stream": stream_before,
        "passed": passed,
    }
    return result, reference_abi


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", choices=WORKLOADS, required=True)
    parser.add_argument(
        "--alignment", type=int, choices=(16, 32, 64, 96, 128), required=True
    )
    parser.add_argument("--num-sms", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.num_sms is not None and args.num_sms <= 0:
        parser.error("--num-sms must be positive")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite edge evidence: {args.output}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    provenance = _validate_provenance()
    runtime = Runtime(get_workload(args.workload))
    stock_alignment = int(get_mk_alignment_for_contiguous_layout())
    stock_num_sms = int(deep_gemm.get_num_sms())
    active_pdl = bool(deep_gemm.get_pdl())
    if stock_alignment != 128:
        raise RuntimeError(f"stock DeepGEMM alignment drifted: {stock_alignment}")
    if not active_pdl:
        raise RuntimeError("Runtime did not apply SGLang's production PDL policy")
    try:
        params = runtime.workload.params
        geometry = {
            "experts_per_rank": params["experts_per_rank"],
            "expert_slab": params["expert_slab"],
            "k": params["k"],
            "n": params["n"],
        }
        required_geometry = {
            "experts_per_rank": 32,
            "expert_slab": 1024,
            "k": 2048,
            "n": 6144,
        }
        if geometry != required_geometry:
            raise AssertionError(
                f"W2 production geometry drifted: {geometry}; "
                f"expected {required_geometry}"
            )
        if int(params["expected_m"]) != EXPECTED_M[args.workload]:
            raise AssertionError(
                f"expected_m drifted for {args.workload}: {params['expected_m']} "
                f"!= {EXPECTED_M[args.workload]}"
            )
        cases = _edge_cases(params["experts_per_rank"], params["expert_slab"])
        case_results = []
        tensor_abi = None
        for case in cases:
            case_result, current_abi = _run_case(
                runtime,
                case,
                alignment=args.alignment,
                num_sms=args.num_sms,
                stock_alignment=stock_alignment,
                stock_num_sms=stock_num_sms,
            )
            case_results.append(case_result)
            if tensor_abi is None:
                tensor_abi = current_abi
            elif tensor_abi != current_abi:
                raise AssertionError("production tensor ABI changed between edge cases")
            torch.cuda.empty_cache()

        passed = all(case["passed"] for case in case_results)
        pdl_policy = runtime.restore_production_deep_gemm_pdl()
        if not pdl_policy.get("restored"):
            raise RuntimeError("Runtime did not record DeepGEMM PDL restoration")
        result = {
            "schema_version": 1,
            "check": "glm52_production_moe_w2_edge_mask_correctness",
            "status": "PASS" if passed else "FAIL",
            "workload": args.workload,
            "params": params,
            "candidate_config": {
                "alignment": args.alignment,
                "num_sms": args.num_sms if args.num_sms is not None else stock_num_sms,
            },
            "stock_config": {
                "alignment": stock_alignment,
                "num_sms": stock_num_sms,
                "pdl": active_pdl,
            },
            "deep_gemm_pdl_policy": pdl_policy,
            "required_mask_counts": [0, 15, 16, 17, 31, 32, 33, 127, 1024],
            "correctness_scope": "active rows only",
            "cases": case_results,
            "passes_all_cases": passed,
            "tensor_abi": tensor_abi,
            "harness_path": str(Path(__file__).resolve()),
            "harness_sha256": _sha256(Path(__file__).resolve()),
            "provenance": provenance,
            "environment": {
                "torch": torch.__version__,
                "torch_cuda": torch.version.cuda,
                "python": sys.version,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "sglang_deepgemm_pdl": os.environ.get("SGLANG_DEEPGEMM_PDL"),
                "sglang_jit_deepgemm_precompile": os.environ.get(
                    "SGLANG_JIT_DEEPGEMM_PRECOMPILE"
                ),
                "sglang_jit_deepgemm_fast_warmup": os.environ.get(
                    "SGLANG_JIT_DEEPGEMM_FAST_WARMUP"
                ),
                "sgl_dg_use_nvrtc": os.environ.get("SGL_DG_USE_NVRTC"),
                "dg_jit_use_nvrtc": os.environ.get("DG_JIT_USE_NVRTC"),
                "sglang_deepgemm_sanity_check": os.environ.get(
                    "SGLANG_DEEPGEMM_SANITY_CHECK"
                ),
                "gpu": _nvidia_smi(),
                "kernel_harness_git": _git_state(HARNESS_ROOT),
                "sglang_git": _git_state(SGLANG_ROOT),
            },
        }
        rendered = json.dumps(result, indent=2, sort_keys=True)
        print(rendered, flush=True)
        _atomic_write_text(args.output, rendered + "\n")
        return 0 if passed else 2
    finally:
        deep_gemm.set_num_sms(stock_num_sms)
        set_mk_alignment_for_contiguous_layout(stock_alignment)
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
