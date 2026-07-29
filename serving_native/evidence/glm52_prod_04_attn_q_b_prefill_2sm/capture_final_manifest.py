#!/usr/bin/env python3
"""Capture Task 04's final environment, source, binary, and cache manifest."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
KH_ROOT = HERE.parents[2]
TASK_ROOT = KH_ROOT.parent
SGLANG_ROOT = TASK_ROOT / "sglang"
CAMPAIGN_ROOT = Path("/home/qinhaiyan/glm52-v2-goal-runs")
CACHE_ROOT = CAMPAIGN_ROOT / "cache/04-attn_q_b_prefill"
CHECKPOINT_ROOT = (
    Path.home()
    / ".cache/huggingface/hub/models--nvidia--GLM-5.2-NVFP4"
)
KH_BASE = "c153bced679f4e502792890557bfaa89ade31453"
SGLANG_BASE = "7ab48410199c87abd78bc6761d495bcc835069c9"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _file(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    return {
        "path": str(resolved),
        "size": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _command(argv: list[str], *, cwd: Path | None = None) -> dict[str, Any]:
    completed = subprocess.run(
        argv,
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
    )
    return {
        "argv": argv,
        "cwd": str(cwd) if cwd is not None else None,
        "exit_code": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def _git(root: Path, expected_base: str) -> dict[str, Any]:
    head = _command(["git", "rev-parse", "HEAD"], cwd=root)
    branch = _command(
        ["git", "branch", "--show-current"], cwd=root
    )
    status = _command(
        ["git", "status", "--short", "--untracked-files=all"], cwd=root
    )
    merge_base = _command(
        ["git", "merge-base", "HEAD", expected_base], cwd=root
    )
    return {
        "root": str(root.resolve()),
        "expected_base": expected_base,
        "head": head["stdout"].strip(),
        "branch": branch["stdout"].strip(),
        "merge_base_with_expected": merge_base["stdout"].strip(),
        "status_short": status["stdout"].splitlines(),
        "commands": {
            "head": head,
            "branch": branch,
            "status": status,
            "merge_base": merge_base,
        },
    }


def _tree_size(root: Path) -> tuple[int, int]:
    total = 0
    files = 0
    for path in root.rglob("*"):
        if path.is_file():
            total += path.stat().st_size
            files += 1
    return total, files


def _files(paths: list[Path]) -> list[dict[str, Any]]:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"required manifest files missing: {missing}")
    return [_file(path) for path in paths]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import deep_gemm
    import torch
    import triton

    if not torch.cuda.is_available():
        raise RuntimeError("final manifest must run on a wrapper-leased B200")
    torch.cuda.init()
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)

    deep_gemm_root = Path(deep_gemm.__file__).resolve().parent
    deep_gemm_files = [
        deep_gemm_root / "__init__.py",
        deep_gemm_root / "_C.so",
    ]

    required_documents = [
        CAMPAIGN_ROOT / "plans/04_attn_q_b_prefill.md",
        CAMPAIGN_ROOT / "plans/COMMON_RULES_V2.md",
        CAMPAIGN_ROOT / "ENVIRONMENT_AUDIT.md",
        Path(
            "/home/qinhaiyan/Kernel-Harness/goal_plans/"
            "glm52_production/COMMON_RULES.md"
        ),
        CAMPAIGN_ROOT / "plans/00_serving_native_v2_contract.md",
    ]
    task03_root = (
        CAMPAIGN_ROOT
        / "worktrees/03-attn-q-b-decode-1sm/kernel-harness/"
        "serving_native/evidence/glm52_prod_03_attn_q_b_decode_1sm"
    )
    prior_evidence = [
        task03_root / "REPORT.md",
        task03_root / "DISPOSITION.json",
        task03_root / "SOURCE.md",
        task03_root
        / "a0_leaf_identity_20260729a/stock_reachability_run1.json",
        task03_root
        / "a0_leaf_identity_20260729a/stock_reachability_run2.json",
        task03_root
        / "a0_leaf_identity_20260729a/stock_topology/m16_kernel.cubin",
        task03_root
        / "a0_leaf_identity_20260729a/stock_topology/m32_kernel.cubin",
        CAMPAIGN_ROOT
        / "worktrees/03-attn-q-b-decode-1sm/sglang/"
        "docs/glm52_task03_attn_q_b_decode_1sm.md",
        SGLANG_ROOT
        / "third_party/kernel-archive/0720-Best-GLM-52/q_b_prefill.py",
        KH_ROOT
        / "archive/0720-Best-GLM-52/llm_flops_style/results/"
        "glm5_prefill_swapped_perf.json",
    ]

    source_paths = [
        KH_ROOT / "serving_native/workloads.py",
        KH_ROOT / "serving_native/runner.py",
        KH_ROOT / "serving_native/contract_v2.py",
        KH_ROOT / "serving_native/test_task04_prefill.py",
        KH_ROOT
        / "serving_native/candidates/"
        "attn_q_b_prefill_deepgemm_common.py",
        KH_ROOT
        / "serving_native/candidates/"
        "attn_q_b_prefill_deepgemm_dynamic.py",
        KH_ROOT
        / "serving_native/candidates/attn_q_b_prefill_deepgemm_nk.py",
        KH_ROOT
        / "serving_native/candidates/attn_q_b_prefill_deepgemm_mnk.py",
        KH_ROOT
        / "serving_native/candidates/"
        "attn_q_b_prefill_cutlass_b1_common.py",
        KH_ROOT
        / "serving_native/candidates/"
        "attn_q_b_prefill_cutlass_b1_direct128.py",
        KH_ROOT
        / "serving_native/candidates/"
        "attn_q_b_prefill_cutlass_b1_direct256.py",
        KH_ROOT
        / "serving_native/candidates/"
        "attn_q_b_prefill_cutlass_b1_transpose128.py",
        KH_ROOT
        / "serving_native/candidates/task04_cutlass_b1.py",
        KH_ROOT
        / "serving_native/candidates/task04_cutlass_packed_k128.cu",
        SGLANG_ROOT
        / "python/sglang/kernels/ops/quantization/fp8_kernel.py",
        SGLANG_ROOT
        / "python/sglang/srt/layers/quantization/fp8.py",
        SGLANG_ROOT
        / "python/sglang/srt/layers/glm52_opt/context.py",
        SGLANG_ROOT
        / "python/sglang/srt/layers/glm52_opt/registry.py",
        SGLANG_ROOT
        / "python/sglang/srt/models/glm4_moe.py",
        SGLANG_ROOT
        / "third_party/DeepGEMM-GLM52/deep_gemm/include/deep_gemm/"
        "impls/sm100_fp8_fp4_gemm_1d1d.cuh",
        SGLANG_ROOT
        / "third_party/DeepGEMM-GLM52/csrc/jit_kernels/impls/"
        "sm100_fp8_fp4_gemm_1d1d.hpp",
        SGLANG_ROOT
        / "third_party/DeepGEMM-GLM52/deep_gemm/include/deep_gemm/"
        "ptx/tcgen05.cuh",
    ]

    binary_paths = [
        HERE
        / "a0_leaf_identity_20260729a/stock_topology/"
        "stock_kernel.cubin",
        HERE / "a1_deepgemm_20260729/topology/nk/kernel.cubin",
        HERE / "a1_deepgemm_20260729/topology/mnk/kernel.cubin",
        HERE
        / "b1_cutlass_20260729/topology/"
        "task04_cutlass_packed_k128.sm_100a.cubin",
        HERE / "b1_cutlass_20260729/topology/task04_cutlass_b1.so",
    ]

    cutlass_root = (
        SGLANG_ROOT
        / "third_party/DeepGEMM-GLM52/third-party/cutlass"
    )
    cutlass_files = [
        SGLANG_ROOT
        / "third_party/DeepGEMM-GLM52/provenance/bootstrap.json",
        cutlass_root / "include/cutlass/version.h",
        cutlass_root
        / "include/cute/arch/copy_sm100.hpp",
        cutlass_root
        / "include/cute/arch/mma_sm100.hpp",
        cutlass_root
        / "include/cute/arch/tmem_allocator_sm100.hpp",
    ]

    cache_size, cache_files = _tree_size(CACHE_ROOT)
    cache_variables = {
        name: os.environ.get(name)
        for name in (
            "DG_JIT_CACHE_DIR",
            "SGLANG_DG_CACHE_DIR",
            "TRITON_CACHE_DIR",
            "TORCH_EXTENSIONS_DIR",
            "CUDA_CACHE_PATH",
        )
    }
    cache_paths_valid = all(
        value is not None
        and Path(value).resolve().is_relative_to(CACHE_ROOT.resolve())
        for value in cache_variables.values()
    )

    disk = shutil.disk_usage("/")
    checkpoint_files = (
        sorted(
            str(path.relative_to(CHECKPOINT_ROOT))
            for path in CHECKPOINT_ROOT.rglob("*")
            if path.is_file() or path.is_symlink()
        )
        if CHECKPOINT_ROOT.exists()
        else []
    )
    weight_shards = [
        path
        for path in checkpoint_files
        if path.endswith((".safetensors", ".bin", ".pt", ".pth"))
    ]

    repositories = {
        "kernel_harness": _git(KH_ROOT, KH_BASE),
        "sglang": _git(SGLANG_ROOT, SGLANG_BASE),
    }
    exact_bases = (
        repositories["kernel_harness"]["head"] == KH_BASE
        and repositories["kernel_harness"][
            "merge_base_with_expected"
        ]
        == KH_BASE
        and repositories["sglang"]["head"] == SGLANG_BASE
        and repositories["sglang"]["merge_base_with_expected"]
        == SGLANG_BASE
    )

    document = {
        "schema": "task04_final_manifest_v1",
        "captured_utc": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ).isoformat(),
        "task": "glm52_prod_04_attn_q_b_prefill_2sm",
        "promotional_bucket": {
            "m": 4096,
            "n": 16384,
            "k": 2048,
            "activation": "FP8 E4M3",
            "weight": "FP8 E4M3",
            "scales": "packed int32 UE8M0 K128",
            "output": "BF16",
        },
        "repositories": repositories,
        "exact_requested_base_heads_before_campaign_commit": exact_bases,
        "hardware": {
            "wrapper_visible_device": device,
            "physical_cuda_visible_devices": os.environ.get(
                "CUDA_VISIBLE_DEVICES"
            ),
            "name": properties.name,
            "compute_capability": [
                properties.major,
                properties.minor,
            ],
            "total_memory_bytes": properties.total_memory,
            "multiprocessor_count": properties.multi_processor_count,
            "logical_device_count": torch.cuda.device_count(),
            "all_physical_gpus": _command(
                [
                    "nvidia-smi",
                    (
                        "--query-gpu=index,uuid,name,driver_version,"
                        "memory.total,compute_cap"
                    ),
                    "--format=csv,noheader,nounits",
                ]
            ),
        },
        "toolchain": {
            "python": sys.version,
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "triton": triton.__version__,
            "sgl_deep_gemm_distribution": importlib.metadata.version(
                "sgl-deep-gemm"
            ),
            "nvcc": _command(["nvcc", "--version"]),
            "ncu": _command(["ncu", "--version"]),
            "nsys": _command(["nsys", "--version"]),
            "ninja": _command(["ninja", "--version"]),
            "cmake": _command(
                [
                    str(
                        KH_ROOT
                        / ".venv/lib/python3.12/site-packages/cmake/"
                        "data/bin/cmake"
                    ),
                    "--version",
                ]
            ),
        },
        "installed_deep_gemm": {
            "import_path": str(Path(deep_gemm.__file__).resolve()),
            "files": _files(deep_gemm_files),
        },
        "cutlass": {
            "expected_version": "4.2.1",
            "expected_commit": (
                "f3fde58372d33e9a5650ba7b80fc48b3b49d40c8"
            ),
            "files": _files(cutlass_files),
        },
        "required_documents": _files(required_documents),
        "named_prior_evidence": _files(prior_evidence),
        "current_sources": _files(source_paths),
        "selected_binaries": _files(binary_paths),
        "cache": {
            "root": str(CACHE_ROOT.resolve()),
            "bytes": cache_size,
            "files": cache_files,
            "environment": cache_variables,
            "all_environment_paths_task_local": cache_paths_valid,
            "deep_gemm_jit_keys": sorted(
                path.name
                for path in (
                    CACHE_ROOT / "sglang_deep_gemm/cache"
                ).glob("kernel.*")
                if path.is_dir()
            ),
        },
        "disk": {
            "root_total_bytes": disk.total,
            "root_used_bytes": disk.used,
            "root_free_bytes": disk.free,
            "minimum_required_free_bytes": 8 * 1024**3,
            "threshold_passed": disk.free >= 8 * 1024**3,
        },
        "external_acceptance": {
            "physical_gpu_count": len(
                [
                    line
                    for line in _command(
                        [
                            "nvidia-smi",
                            "--query-gpu=index",
                            "--format=csv,noheader,nounits",
                        ]
                    )["stdout"].splitlines()
                    if line.strip()
                ]
            ),
            "tp8_available": False,
            "checkpoint_root": str(CHECKPOINT_ROOT),
            "checkpoint_files": checkpoint_files,
            "weight_shards": weight_shards,
            "checkpoint_weights_available": bool(weight_shards),
        },
        "passed": bool(
            exact_bases
            and properties.name == "NVIDIA B200"
            and [properties.major, properties.minor] == [10, 0]
            and cache_paths_valid
            and disk.free >= 8 * 1024**3
            and not weight_shards
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "passed": document["passed"],
                "gpu": document["hardware"]["name"],
                "cc": document["hardware"]["compute_capability"],
                "disk_free_bytes": disk.free,
                "cache_bytes": cache_size,
                "exact_bases": exact_bases,
                "checkpoint_weights": len(weight_shards),
            },
            sort_keys=True,
        )
    )
    return 0 if document["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
