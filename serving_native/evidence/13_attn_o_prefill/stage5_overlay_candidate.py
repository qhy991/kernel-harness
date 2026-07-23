"""Isolated DeepGEMM five-stage source experiment for attention O prefill.

The experimental package is loaded side-by-side with stock DeepGEMM.  Its
commit-partitioned manifest points at SGLang commit 68e047c9a, whose only
behavioral change caps the exact M4096/N6144/K16384 packed kernel at five
pipeline stages.  Stock site-packages are never replaced.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch


SGLANG_ROOT = Path(
    os.environ.get(
        "SGLANG_ROOT",
        "/home/qinhaiyan/glm52-goal-runs/13-attn_o_prefill/sglang",
    )
).resolve()
MANIFEST = SGLANG_ROOT / "third_party/deepgemm_glm52/manifest.json"
EXPECTED_COMMIT = "68e047c9a9a19f70ff10e62457ca642863f84d53"

if str(SGLANG_ROOT) not in sys.path:
    sys.path.insert(0, str(SGLANG_ROOT))

from third_party.deepgemm_glm52.loader import load_dual


stock_deep_gemm, experimental_deep_gemm = load_dual(MANIFEST)
manifest = experimental_deep_gemm.__dg_glm52_manifest__
if manifest["active_commit"] != EXPECTED_COMMIT:
    raise RuntimeError(
        "wrong DeepGEMM overlay: "
        f"{manifest['active_commit']} != {EXPECTED_COMMIT}"
    )

for module in (stock_deep_gemm, experimental_deep_gemm):
    module.set_num_sms(148)
    module.set_pdl(True)


def _prime_exact_jit() -> None:
    """Compile the exact source variant during candidate import, not timing."""

    m, n, k = 4096, 6144, 16384
    x_fp8 = torch.empty((m, k), device="cuda", dtype=torch.float8_e4m3fn)
    weight_fp8 = torch.empty((n, k), device="cuda", dtype=torch.float8_e4m3fn)
    # Packed UE8M0 scales are column-major views with shape [MN, K/512].
    x_scale = torch.zeros((k // 512, m), device="cuda", dtype=torch.int32).T
    weight_scale = torch.zeros((k // 512, n), device="cuda", dtype=torch.int32).T
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    experimental_deep_gemm.fp8_gemm_nt(
        (x_fp8, x_scale),
        (weight_fp8, weight_scale),
        out,
    )
    torch.cuda.synchronize()
    del x_fp8, weight_fp8, x_scale, weight_scale, out


_prime_exact_jit()


def run(inputs, runtime):
    out = runtime.torch.empty(
        (inputs["x_fp8"].shape[0], inputs["weight_fp8"].shape[0]),
        device=runtime.device,
        dtype=runtime.torch.bfloat16,
    )
    experimental_deep_gemm.fp8_gemm_nt(
        (inputs["x_fp8"], inputs["x_scale"]),
        (inputs["weight_fp8"], inputs["weight_scale"]),
        out,
    )
    return out
