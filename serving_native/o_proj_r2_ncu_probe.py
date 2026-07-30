"""Launch exactly one decode o_proj GEMM per arm for Nsight Compute capture.

One survivor question only.  The round-2 identity (``bn64``) doubles M=16's
occupied tiles from 48 to 96 at constant weight traffic and gains nothing
(24.83 -> 24.51 us), even though the layout screen measured a flat ~81 GB/s per
occupied tile from 28 to 48 tiles.  So M=16 sits at ~4.1 TB/s -- about 51% of the
B200's 8 TB/s -- and tile count is no longer what holds it there.

**What holds it there?**  If the answer is a bounded, addressable defect, it is
worth the round's second identity.  If it is a property of the access pattern
(block-scaled FP8 forces BLOCK_K=128, so the weight is read as 128-byte segments
strided by K=16384), then no bit-exact identity can move M=16 and the round ends
honestly at no-replacement.

Run under a ``with_hotspot_gpu.sh`` lease, e.g.

    ncu --kernel-name-base demangled --launch-count 2 \\
        --metrics <set> python o_proj_r2_ncu_probe.py --m 16
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

N = 6144
K = 16384
BLOCK = [128, 128]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=16, choices=(16, 32))
    parser.add_argument(
        "--arms", default="nk148,bn64", help="comma-separated schedule names"
    )
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()

    os.environ.setdefault("SGLANG_JIT_DEEPGEMM_PRECOMPILE", "0")
    os.environ["SGLANG_GLM52_OPT"] = "1"
    os.environ["SGLANG_GLM52_OPT_PROFILE"] = "e2e_candidates"
    os.environ["SGLANG_GLM52_OPT_OPS"] = "o_proj"

    import torch

    from sglang.srt.layers.deep_gemm_wrapper import compile_utils

    compile_utils._ENABLE_JIT_DEEPGEMM_PRECOMPILE = False

    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )
    from sglang.srt.layers import deep_gemm_wrapper
    from sglang.srt.layers.glm52_opt.config import _O_PROJ_DECODE_SCHEDULES
    from sglang.srt.layers.glm52_opt.fp8_gemm import _run_packed_fp8_gemm

    device = torch.device("cuda:0")
    m = args.m
    torch.manual_seed(0)
    x = torch.randn((m, K), device=device, dtype=torch.bfloat16)
    weight = torch.randn((N, K), device=device, dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    )
    weight_scale = torch.full(
        (K // 128 // 4, N), 0x7F7F7F7F, device=device, dtype=torch.int32
    ).T
    q, s = sglang_per_token_group_quant_fp8(
        x,
        BLOCK[1],
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
    )
    out = torch.empty((m, N), device=device, dtype=torch.bfloat16)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for arm in arms:
        num_sms, compiled_dims, bn64 = _O_PROJ_DECODE_SCHEDULES[arm]
        # Warm (JIT-compile) OUTSIDE the profiled region.
        for _ in range(args.warmup):
            _run_packed_fp8_gemm(
                q, weight, s, weight_scale, out,
                compiled_dims=compiled_dims, num_sms=num_sms, bn64=bn64,
            )
        torch.cuda.synchronize()

    # One profiled launch per arm, in declared order.
    for arm in arms:
        num_sms, compiled_dims, bn64 = _O_PROJ_DECODE_SCHEDULES[arm]
        print(f"[probe] launching arm={arm} m={m}", file=sys.stderr, flush=True)
        _run_packed_fp8_gemm(
            q, weight, s, weight_scale, out,
            compiled_dims=compiled_dims, num_sms=num_sms, bn64=bn64,
        )
        torch.cuda.synchronize()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
