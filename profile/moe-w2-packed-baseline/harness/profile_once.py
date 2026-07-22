#!/usr/bin/env python3
"""Launch one production W2 grouped GEMM inside a CUDA-profiler range."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path


HARNESS_ROOT = Path(__file__).resolve().parents[3]
WORKLOADS = (
    "moe_w2_grouped_decode_m16",
    "moe_w2_grouped_decode_m32",
    "moe_w2_grouped_decode_m16_current_source_m5",
    "moe_w2_grouped_decode_m32_current_source_m9",
)
SGLANG_ROOT = Path(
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
for path in (SGLANG_ROOT / "python", HARNESS_ROOT):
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


def _deep_gemm_extension_path() -> Path:
    path = Path(deep_gemm.__file__).resolve().parent / "_C.so"
    if not path.is_file():
        raise FileNotFoundError(f"DeepGEMM extension missing: {path}")
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _deep_gemm_device_source_path() -> Path:
    path = (
        Path(deep_gemm.__file__).resolve().parent
        / "include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh"
    )
    if not path.is_file():
        raise FileNotFoundError(f"DeepGEMM device source missing: {path}")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", choices=WORKLOADS, required=True)
    parser.add_argument("--alignment", type=int, choices=(32, 64, 96, 128))
    parser.add_argument("--num-sms", type=int)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--metadata", type=Path)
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
        raise RuntimeError(f"wrong DeepGEMM extension SHA256: {extension_sha256}")
    if (
        EXPECTED_DEEP_GEMM_DEVICE_SOURCE_SHA256 is not None
        and device_source_sha256 != EXPECTED_DEEP_GEMM_DEVICE_SOURCE_SHA256
    ):
        raise RuntimeError(f"wrong DeepGEMM device-source SHA256: {device_source_sha256}")

    runtime = Runtime(get_workload(args.workload))
    original_alignment = int(get_mk_alignment_for_contiguous_layout())
    original_num_sms = int(deep_gemm.get_num_sms())
    try:
        inputs = runtime.build_inputs()
        out = torch.empty_like(inputs["out"])

        def launch() -> None:
            grouped_gemm_nt_f8f8bf16_masked(
                (inputs["activation_fp8"], inputs["activation_scale"]),
                (inputs["weight_fp8"], inputs["weight_scale"]),
                out,
                inputs["masked_m"],
                inputs["expected_m"],
            )

        if args.alignment is not None:
            set_mk_alignment_for_contiguous_layout(args.alignment)
        if args.num_sms is not None:
            deep_gemm.set_num_sms(args.num_sms)

        for _ in range(args.warmup):
            launch()
            torch.cuda.synchronize()

        cudart = torch.cuda.cudart()
        cudart.cudaProfilerStart()
        launch()
        torch.cuda.synchronize()
        cudart.cudaProfilerStop()

        metadata = {
            "workload": args.workload,
            "params": runtime.workload.params,
            "masked_m": [int(value) for value in inputs["masked_m"].cpu().tolist()],
            "alignment": int(get_mk_alignment_for_contiguous_layout()),
            "num_sms": int(deep_gemm.get_num_sms()),
            "pdl": bool(deep_gemm.get_pdl()),
            "deep_gemm_import": str(Path(deep_gemm.__file__).resolve()),
            "deep_gemm_distribution_version": distribution_version,
            "deep_gemm_extension": str(extension_path),
            "deep_gemm_extension_sha256": extension_sha256,
            "deep_gemm_device_source": str(device_source_path),
            "deep_gemm_device_source_sha256": device_source_sha256,
            "dg_jit_cache_dir": os.environ.get("DG_JIT_CACHE_DIR"),
            "sglang_dg_cache_dir": os.environ.get("SGLANG_DG_CACHE_DIR"),
        }
        rendered = json.dumps(metadata, indent=2, sort_keys=True)
        print(rendered, flush=True)
        if args.metadata:
            args.metadata.parent.mkdir(parents=True, exist_ok=True)
            args.metadata.write_text(rendered + "\n")
        return 0
    finally:
        deep_gemm.set_num_sms(original_num_sms)
        set_mk_alignment_for_contiguous_layout(original_alignment)
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
