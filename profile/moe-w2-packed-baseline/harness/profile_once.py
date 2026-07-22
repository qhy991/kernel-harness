#!/usr/bin/env python3
"""Launch one pinned production W2 grouped GEMM in a CUDA-profiler range."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path

import benchmark as contract


deep_gemm = contract.deep_gemm
torch = contract.torch
Runtime = contract.Runtime
get_workload = contract.get_workload
grouped_gemm_nt_f8f8bf16_masked = contract.grouped_gemm_nt_f8f8bf16_masked
get_mk_alignment_for_contiguous_layout = (
    contract.get_mk_alignment_for_contiguous_layout
)
set_mk_alignment_for_contiguous_layout = (
    contract.set_mk_alignment_for_contiguous_layout
)


def _validate_provenance() -> dict:
    contract._require_static_contract()
    package_path = Path(deep_gemm.__file__).resolve()
    extension_path = contract._deep_gemm_extension_path()
    device_source_path = contract._deep_gemm_device_source_path()
    distribution_version = importlib.metadata.version("sgl-deep-gemm")
    observed = {
        "python": contract._sha256(package_path),
        "extension": contract._sha256(extension_path),
        "device_source": contract._sha256(device_source_path),
    }
    expected = {
        "python": contract.PINNED_DEEP_GEMM_PYTHON_SHA256,
        "extension": contract.PINNED_DEEP_GEMM_EXTENSION_SHA256,
        "device_source": contract.PINNED_DEEP_GEMM_DEVICE_SOURCE_SHA256,
    }
    if contract.PINNED_DEEP_GEMM_ROOT not in package_path.parents:
        raise RuntimeError(f"wrong DeepGEMM import: {package_path}")
    if distribution_version != contract.PINNED_DEEP_GEMM_VERSION:
        raise RuntimeError(
            f"wrong DeepGEMM distribution: {distribution_version}; "
            f"expected {contract.PINNED_DEEP_GEMM_VERSION}"
        )
    if observed != expected:
        raise RuntimeError(
            f"DeepGEMM provenance mismatch: observed={observed} expected={expected}"
        )

    import sglang

    sglang_import = Path(sglang.__file__).resolve()
    if contract.PINNED_SGLANG_ROOT not in sglang_import.parents:
        raise RuntimeError(f"wrong SGLang import: {sglang_import}")
    if int(get_mk_alignment_for_contiguous_layout()) != 128:
        raise RuntimeError("stock DeepGEMM alignment must be 128 before the probe")
    if not bool(deep_gemm.get_pdl()):
        raise RuntimeError("production W2 profiling requires DeepGEMM PDL enabled")
    return {
        "sglang_import": str(sglang_import),
        "deep_gemm_import": str(package_path),
        "deep_gemm_distribution_version": distribution_version,
        "deep_gemm_extension": str(extension_path),
        "deep_gemm_device_source": str(device_source_path),
        "sha256": observed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", choices=contract.WORKLOADS, required=True)
    parser.add_argument("--alignment", type=int, choices=(16, 32, 64, 96, 128), required=True)
    parser.add_argument("--num-sms", type=int)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--campaign-id", required=True)
    parser.add_argument("--config-log-path", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    args = parser.parse_args()
    if not args.campaign_id.strip():
        raise RuntimeError("campaign id must be non-empty")
    if args.metadata.exists():
        raise FileExistsError(f"refusing to overwrite config metadata: {args.metadata}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    runtime = Runtime(get_workload(args.workload))
    original_alignment = int(get_mk_alignment_for_contiguous_layout())
    original_num_sms = int(deep_gemm.get_num_sms())
    metadata = None
    try:
        provenance = _validate_provenance()
        inputs = runtime.build_inputs()
        counts = [int(value) for value in inputs["masked_m"].cpu().tolist()]
        tensor_abi = contract._validate_workload_contract(
            args.workload, runtime, inputs, counts
        )
        out = torch.empty_like(inputs["out"])

        def launch() -> None:
            grouped_gemm_nt_f8f8bf16_masked(
                (inputs["activation_fp8"], inputs["activation_scale"]),
                (inputs["weight_fp8"], inputs["weight_scale"]),
                out,
                inputs["masked_m"],
                inputs["expected_m"],
            )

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
            "schema_version": 2,
            "probe": "glm52_production_moe_w2_candidate_first_config",
            "campaign_id": args.campaign_id,
            "config_log_path": str(args.config_log_path.resolve()),
            "harness_path": str(Path(__file__).resolve()),
            "harness_sha256": contract._sha256(Path(__file__).resolve()),
            "workload": args.workload,
            "params": runtime.workload.params,
            "masked_m": counts,
            "alignment": int(get_mk_alignment_for_contiguous_layout()),
            "num_sms": int(deep_gemm.get_num_sms()),
            "stock_alignment": original_alignment,
            "stock_num_sms": original_num_sms,
            "pdl": bool(deep_gemm.get_pdl()),
            "tensor_abi": tensor_abi,
            "provenance": provenance,
            "dg_jit_cache_dir": os.environ["DG_JIT_CACHE_DIR"],
            "sglang_dg_cache_dir": os.environ["SGLANG_DG_CACHE_DIR"],
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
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
            "active_gpu": contract._nvidia_smi()[0],
            "kernel_harness_git": contract._git_state(contract.HARNESS_ROOT),
            "sglang_git": contract._git_state(contract.PINNED_SGLANG_ROOT),
        }
    finally:
        deep_gemm.set_num_sms(original_num_sms)
        set_mk_alignment_for_contiguous_layout(original_alignment)
        pdl_policy = runtime.restore_production_deep_gemm_pdl()
        runtime.close()

    assert metadata is not None
    metadata["pdl_policy"] = pdl_policy
    rendered = json.dumps(metadata, indent=2, sort_keys=True)
    print(rendered, flush=True)
    contract._atomic_write_text(args.metadata, rendered + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
