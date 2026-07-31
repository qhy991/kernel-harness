"""Loader + identity record for the CUDA fused norm+quant kernel.

Compilation happens at import time, outside every timed window. The cubin/PTX
SHA-256 and the launch geometry are recorded so the binary that produced a
timing can be proved to be the one claimed (gate 5).
"""
from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

HERE = Path(__file__).resolve().parent
_SRC = HERE / "fused_nq_cuda.cu"
_BUILD = HERE / (".cuda_build_nofm" if os.environ.get("GLM52_NO_FAST_MATH") else ".cuda_build_fm")
_BUILD.mkdir(exist_ok=True)

_mod = load(
    name="glm52_fused_nq" + ("_nofm" if os.environ.get("GLM52_NO_FAST_MATH") else "_fm"),
    sources=[str(_SRC)],
    # -use_fast_math is NOT a performance choice here, it is a FIDELITY choice:
    # flashinfer builds its norm kernel with it (flashinfer/jit/core.py:433), and
    # fast math permits fp reassociation, so nvcc is free to restructure the 8
    # sequential `sum_sq += x*x` FMAs into a tree. Compiling the identical source
    # structure with a different flag yields a different reduction order and a
    # ~1e-7 rms difference — which is exactly the 1.2e-5 rate of 1-ulp bf16 flips
    # observed. Same source + same flags is the only way to the same arithmetic.
    extra_cuda_cflags=(["-O3", "-lineinfo",
                        "-gencode=arch=compute_100,code=sm_100"]
                       + ([] if os.environ.get("GLM52_NO_FAST_MATH") else
                          ["-use_fast_math"])),
    build_directory=str(_BUILD),
    verbose=False,
)


def identity() -> dict:
    """Everything needed to prove which binary was timed."""
    so = next((p for p in _BUILD.glob("*.so")), None)
    obj = next((p for p in _BUILD.glob("*.cuda.o")), None)
    rec = {
        "source_sha256": hashlib.sha256(_SRC.read_bytes()).hexdigest(),
        "so_path": str(so) if so else None,
        "so_sha256": hashlib.sha256(so.read_bytes()).hexdigest() if so else None,
        "object_sha256": hashlib.sha256(obj.read_bytes()).hexdigest() if obj else None,
        "torch": torch.__version__,
    }
    # cubin + SASS identity and register usage straight from the built object
    if obj is not None:
        try:
            cubin = subprocess.run(["cuobjdump", "-xelf", "all", str(obj)],
                                   cwd=_BUILD, capture_output=True, text=True,
                                   timeout=120)
            cub = next((p for p in _BUILD.glob("*.sm_100.cubin")), None)
            if cub:
                rec["cubin_name"] = cub.name
                rec["cubin_sha256"] = hashlib.sha256(cub.read_bytes()).hexdigest()
            r = subprocess.run(["cuobjdump", "-res-usage", str(obj)],
                               capture_output=True, text=True, timeout=120)
            rec["res_usage"] = r.stdout.strip()
            _ = cubin
        except Exception as exc:                                  # pragma: no cover
            rec["identity_error"] = f"{type(exc).__name__}: {exc}"
    return rec


def launch_geometry(M: int, K: int) -> dict:
    vec = 8
    nthreads = K // vec
    return {"grid": (M,), "block": (32, nthreads // 32),
            "threads_per_cta": nthreads, "vec": vec,
            "smem_bytes": ((nthreads // 32 + 3) // 4 * 4) * 4,
            "rows_per_cta": 1, "elems_per_thread": vec}


def fused_add_rmsnorm_quant_cuda(hidden, residual, norm_weight, eps, x_fp8,
                                 s_base, s_view, divmode=0, summode=0, yb_out=None, dbg_out=None):
    """In-place on ``residual``; writes ``x_fp8`` + packed scales. ``hidden`` is
    read only — the normalised activation never reaches HBM."""
    _mod.fused_add_rmsnorm_quant_ue8m0(
        hidden, residual, norm_weight, x_fp8, s_base.view(torch.uint8),
        s_base.stride(0), eps, divmode, summode, yb_out, dbg_out)
    return x_fp8, s_view


_ = os.environ  # keep the import meaningful for linters
