"""Loader + identity record for the CuTe-DSL-faithful fused norm+quant kernel."""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

HERE = Path(__file__).resolve().parent
_SRC = HERE / "fused_nq_cute.cu"
_BUILD = HERE / ".cuda_build_cute"
_BUILD.mkdir(exist_ok=True)

_mod = load(
    name="glm52_fused_nq_cute",
    sources=[str(_SRC)],
    # -use_fast_math matches how the reference half of this arithmetic is built;
    # the reduction order is pinned explicitly in the source (flat FMA order,
    # ascending butterfly) so it does not depend on the flag.
    extra_cuda_cflags=["-O3", "-lineinfo", "-use_fast_math",
                       "-gencode=arch=compute_100,code=sm_100"],
    build_directory=str(_BUILD),
    verbose=False,
)


def identity() -> dict:
    so = next((p for p in _BUILD.glob("*.so")), None)
    obj = next((p for p in _BUILD.glob("*.cuda.o")), None)
    rec = {
        "source_sha256": hashlib.sha256(_SRC.read_bytes()).hexdigest(),
        "so_sha256": hashlib.sha256(so.read_bytes()).hexdigest() if so else None,
        "object_sha256": hashlib.sha256(obj.read_bytes()).hexdigest() if obj else None,
        "torch": torch.__version__,
    }
    if obj is not None:
        try:
            subprocess.run(["cuobjdump", "-xelf", "all", str(obj)], cwd=_BUILD,
                           capture_output=True, text=True, timeout=120)
            cub = next((p for p in _BUILD.glob("*.sm_100.cubin")), None)
            if cub:
                rec["cubin_name"] = cub.name
                rec["cubin_sha256"] = hashlib.sha256(cub.read_bytes()).hexdigest()
            r = subprocess.run(["cuobjdump", "-res-usage", str(obj)],
                               capture_output=True, text=True, timeout=120)
            rec["res_usage"] = r.stdout.strip()
        except Exception as exc:                                # pragma: no cover
            rec["identity_error"] = f"{type(exc).__name__}: {exc}"
    return rec


def launch_geometry(M: int, K: int) -> dict:
    vec, tpr, rpb = 8, 64, 2
    return {"grid": ((M + rpb - 1) // rpb,), "block": (tpr * rpb,),
            "threads_per_row": tpr, "rows_per_block": rpb, "vec_size": vec,
            "num_vec_blocks": K // (vec * tpr), "smem_bytes": rpb * 2 * 4}


def fused_add_rmsnorm_quant_cute(hidden, residual, norm_weight, eps, x_fp8,
                                 s_base, s_view, yb_out=None):
    """In-place on ``residual``; writes ``x_fp8`` + packed scales. ``hidden`` is
    read only — the normalised activation never reaches HBM."""
    _mod.fused_nq_cute(hidden, residual, norm_weight, x_fp8,
                       s_base.view(torch.uint8), s_base.stride(0), eps, yb_out)
    return x_fp8, s_view
