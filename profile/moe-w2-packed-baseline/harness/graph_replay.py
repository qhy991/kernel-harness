#!/usr/bin/env python3
"""Validate one pinned production-W2 candidate under CUDA Graph replay."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any

import benchmark as contract


deep_gemm = contract.deep_gemm
torch = contract.torch
Runtime = contract.Runtime
get_workload = contract.get_workload
get_mk_alignment_for_contiguous_layout = (
    contract.get_mk_alignment_for_contiguous_layout
)
set_mk_alignment_for_contiguous_layout = (
    contract.set_mk_alignment_for_contiguous_layout
)


def _return_contract(value: Any, out: torch.Tensor) -> dict[str, Any]:
    return {
        "type": type(value).__name__,
        "is_out": value is out,
    }


def _validate_provenance() -> dict[str, Any]:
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
    parser.add_argument(
        "--alignment", type=int, choices=(16, 32, 64, 96, 128), required=True
    )
    parser.add_argument("--num-sms", type=int)
    parser.add_argument("--replays", type=int, default=30)
    parser.add_argument("--campaign-id", required=True)
    parser.add_argument("--log-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.replays != 30:
        raise RuntimeError("authoritative graph evidence requires exactly 30 replays")
    if not args.campaign_id.strip():
        raise RuntimeError("campaign id must be non-empty")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite graph evidence: {args.output}")
    contract._require_static_contract()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    runtime = Runtime(get_workload(args.workload))
    original_alignment = int(get_mk_alignment_for_contiguous_layout())
    original_num_sms = int(deep_gemm.get_num_sms())
    result = None
    try:
        provenance = _validate_provenance()
        if original_alignment != 128:
            raise RuntimeError("stock DeepGEMM alignment must be 128 before graph setup")
        if not bool(deep_gemm.get_pdl()):
            raise RuntimeError("production graph replay requires DeepGEMM PDL enabled")

        inputs = runtime.build_inputs()
        counts = [int(value) for value in inputs["masked_m"].cpu().tolist()]
        tensor_abi = contract._validate_workload_contract(
            args.workload, runtime, inputs, counts
        )
        stock_candidate_correctness = contract._check_correctness(
            inputs,
            counts,
            alignment=args.alignment,
            num_sms=args.num_sms,
        )

        eager_out = torch.full_like(inputs["out"], float("nan"))
        graph_out = torch.full_like(inputs["out"], float("nan"))

        def launch(out: torch.Tensor) -> Any:
            return contract._call_entrypoint(inputs, out)

        set_mk_alignment_for_contiguous_layout(args.alignment)
        if args.num_sms is not None:
            deep_gemm.set_num_sms(args.num_sms)

        eager_return = launch(eager_out)
        torch.cuda.synchronize()
        warmup_return = launch(graph_out)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        capturing_during_launch = False
        capture_return = None
        with torch.cuda.graph(graph):
            capturing_during_launch = bool(torch.cuda.is_current_stream_capturing())
            capture_return = launch(graph_out)
        torch.cuda.synchronize()

        return_contracts = {
            "eager": _return_contract(eager_return, eager_out),
            "warmup": _return_contract(warmup_return, graph_out),
            "capture": _return_contract(capture_return, graph_out),
        }
        return_contract_matches = (
            return_contracts["eager"]["type"]
            == return_contracts["warmup"]["type"]
            == return_contracts["capture"]["type"]
            and return_contracts["eager"]["is_out"]
            == return_contracts["warmup"]["is_out"]
            == return_contracts["capture"]["is_out"]
        )
        if not return_contract_matches:
            raise AssertionError(
                f"return contract changed across graph setup: {return_contracts}"
            )

        elapsed_ms: list[float] = []
        first_active = None
        for replay_index in range(args.replays):
            graph_out.fill_(float("nan"))
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            elapsed_ms.append(float(start.elapsed_time(end)))
            active = contract._active_rows(graph_out, counts).float()
            if not torch.isfinite(active).all():
                raise AssertionError(
                    f"non-finite active output after replay {replay_index}"
                )
            if first_active is None:
                first_active = active.clone()
            elif not torch.equal(first_active, active):
                raise AssertionError(
                    f"non-deterministic graph output at replay {replay_index}"
                )

        eager_active = contract._active_rows(eager_out, counts).float()
        assert first_active is not None
        max_abs = float((eager_active - first_active).abs().max().item())
        calc_diff = float(deep_gemm.testing.calc_diff(first_active, eager_active))
        allclose = bool(
            torch.allclose(
                eager_active,
                first_active,
                rtol=2.0e-2,
                atol=2.0e-2,
                equal_nan=False,
            )
        )
        if not allclose:
            raise AssertionError(
                f"graph mismatch: max_abs={max_abs} calc_diff={calc_diff}"
            )

        result = {
            "schema_version": 2,
            "check": "glm52_production_moe_w2_graph_replay",
            "campaign_id": args.campaign_id,
            "log_path": str(args.log_path.resolve()),
            "harness_path": str(Path(__file__).resolve()),
            "harness_sha256": contract._sha256(Path(__file__).resolve()),
            "workload": args.workload,
            "params": runtime.workload.params,
            "masked_m": counts,
            "tensor_abi": tensor_abi,
            "candidate_knobs": {
                "alignment": args.alignment,
                "num_sms": args.num_sms,
                "active_num_sms": int(deep_gemm.get_num_sms()),
            },
            "stock_knobs": {
                "alignment": original_alignment,
                "num_sms": original_num_sms,
                "pdl": bool(deep_gemm.get_pdl()),
            },
            "stock_candidate_correctness": stock_candidate_correctness,
            "return_contracts": {
                **return_contracts,
                "matches": return_contract_matches,
            },
            "capturing_during_launch": capturing_during_launch,
            "replays": args.replays,
            "elapsed_ms": elapsed_ms,
            "median_ms": statistics.median(elapsed_ms),
            "p10_ms": sorted(elapsed_ms)[int(0.10 * len(elapsed_ms))],
            "p90_ms": sorted(elapsed_ms)[int(0.90 * len(elapsed_ms))],
            "deterministic": True,
            "finite_active_output": True,
            "eager_graph_allclose": allclose,
            "max_abs": max_abs,
            "calc_diff": calc_diff,
            "environment": {
                "torch": torch.__version__,
                "torch_cuda": torch.version.cuda,
                "python": sys.version,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "sglang_import": provenance["sglang_import"],
                "deep_gemm_import": provenance["deep_gemm_import"],
                "deep_gemm_distribution_version": provenance[
                    "deep_gemm_distribution_version"
                ],
                "deep_gemm_python_sha256": provenance["sha256"]["python"],
                "deep_gemm_extension": provenance["deep_gemm_extension"],
                "deep_gemm_extension_sha256": provenance["sha256"]["extension"],
                "deep_gemm_device_source": provenance["deep_gemm_device_source"],
                "deep_gemm_device_source_sha256": provenance["sha256"][
                    "device_source"
                ],
                "dg_jit_cache_dir": os.environ["DG_JIT_CACHE_DIR"],
                "sglang_dg_cache_dir": os.environ["SGLANG_DG_CACHE_DIR"],
                "active_gpu": contract._nvidia_smi()[0],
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
                "gpu": contract._nvidia_smi(),
                "kernel_harness_git": contract._git_state(contract.HARNESS_ROOT),
                "sglang_git": contract._git_state(contract.PINNED_SGLANG_ROOT),
            },
        }
    finally:
        deep_gemm.set_num_sms(original_num_sms)
        set_mk_alignment_for_contiguous_layout(original_alignment)
        pdl_policy = runtime.restore_production_deep_gemm_pdl()
        runtime.close()

    assert result is not None
    result["stock_knobs"]["pdl_policy"] = pdl_policy
    rendered = json.dumps(result, indent=2, sort_keys=True)
    print(rendered, flush=True)
    contract._atomic_write_text(args.output, rendered + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
