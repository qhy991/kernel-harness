#!/usr/bin/env python3
"""Capture the stock DeepEP overlay and four/eight-rank config identities."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_state(path: Path) -> dict:
    def command(*args: str) -> str:
        return subprocess.run(
            args, cwd=path, check=True, text=True, capture_output=True
        ).stdout.strip()

    return {
        "root": str(path),
        "head": command("git", "rev-parse", "HEAD"),
        "status": command("git", "status", "--short").splitlines(),
    }


def main() -> int:
    import deep_ep
    import deep_ep_cpp
    import deep_gemm
    import torch

    root = Path(__file__).resolve().parents[2]
    sglang_root = Path(
        os.environ.get(
            "SGLANG_ROOT",
            "/home/qinhaiyan/glm52-goal-runs/07-moe_w2_decode_kernel/sglang",
        )
    ).resolve()
    extension = Path(deep_ep_cpp.__file__).resolve()
    deep_gemm_python = Path(deep_gemm.__file__).resolve()
    deep_gemm_extension = deep_gemm_python.parent / "_C.so"
    deep_gemm_device_source = (
        deep_gemm_python.parent
        / "include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh"
    )
    properties = torch.cuda.get_device_properties(0)
    result = {
        "schema_version": 1,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "visible_device_count": torch.cuda.device_count(),
        "device_0": {
            "name": properties.name,
            "capability": list(torch.cuda.get_device_capability(0)),
            "multi_processor_count": properties.multi_processor_count,
        },
        "deep_ep_module": str(Path(deep_ep.__file__).resolve()),
        "deep_ep_version": getattr(deep_ep, "__version__", None),
        "deep_ep_extension": str(extension),
        "deep_ep_extension_sha256": sha256(extension),
        "deep_gemm": {
            "distribution_version": importlib.metadata.version("sgl-deep-gemm"),
            "python": str(deep_gemm_python),
            "python_sha256": sha256(deep_gemm_python),
            "extension": str(deep_gemm_extension),
            "extension_sha256": sha256(deep_gemm_extension),
            "device_source": str(deep_gemm_device_source),
            "device_source_sha256": sha256(deep_gemm_device_source),
            "pdl_before_worker_runtime_setup": bool(deep_gemm.get_pdl()),
            "pdl_environment_policy": os.environ.get("SGLANG_DEEPGEMM_PDL"),
            "precompile_environment_policy": os.environ.get(
                "SGLANG_JIT_DEEPGEMM_PRECOMPILE"
            ),
            "fast_warmup_environment_policy": os.environ.get(
                "SGLANG_JIT_DEEPGEMM_FAST_WARMUP"
            ),
            "nvrtc_environment_policy": os.environ.get("SGL_DG_USE_NVRTC"),
            "sanity_check_environment_policy": os.environ.get(
                "SGLANG_DEEPGEMM_SANITY_CHECK"
            ),
            "sglang_dg_cache_dir": os.environ.get("SGLANG_DG_CACHE_DIR"),
            "dg_jit_cache_dir": os.environ.get("DG_JIT_CACHE_DIR"),
        },
        "git": {
            "kernel_harness": git_state(root),
            "sglang": git_state(sglang_root),
        },
        "configs": {
            "ep4_dispatch": str(deep_ep.Buffer.get_dispatch_config(4)),
            "ep4_combine": str(deep_ep.Buffer.get_combine_config(4)),
            "ep8_dispatch": str(deep_ep.Buffer.get_dispatch_config(8)),
            "ep8_combine": str(deep_ep.Buffer.get_combine_config(8)),
        },
    }
    output = Path(sys.argv[1]).resolve()
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
