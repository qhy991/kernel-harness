"""Does matching flashinfer's rsqrt.approx.ftz.f32 remove the fp8 flips?

The harness rejected the candidate on its ELEMENTWISE layer (89 / 307 / 2072
elements over both tolerances) while calc_diff stayed at 1e-9..1e-8 — the
aggregate metric cannot see this class of bug, so count bit-exactness directly.

flashinfer norm.cuh:452  rms_rcp = math::rsqrt(smem[0]/float(d) + eps)
flashinfer math.cuh:119  math::rsqrt -> asm("rsqrt.approx.ftz.f32")

so the reference rms is the ~2-ulp PTX approximation, not 1/sqrt(x).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ops = _load("_glm52_ops", REPO / "testbench/harness/glm52_ops.py")

from variants import run_variant                                   # noqa: E402
from fused_nq_cuda import fused_add_rmsnorm_quant_cuda             # noqa: E402
from fused_nq_cute import fused_add_rmsnorm_quant_cute             # noqa: E402
from fused_nq import make_scale_buffers, split_groups              # noqa: E402
from sgl_kernel import fused_add_rmsnorm                           # noqa: E402
from sglang.srt.layers.quantization import fp8_kernel as fk        # noqa: E402
from sglang.jit_kernel.per_token_group_quant_8bit_v2 import (      # noqa: E402
    per_token_group_quant_8bit_v2)
import deep_gemm                                                   # noqa: E402

device = torch.device("cuda:0")

print(f"{'M':>6} {'rsqrt':>6} {'resid_bad':>10} {'q_bad':>8} {'scale_bad':>10} "
      f"{'elemwise_fail':>14} {'calc_diff':>11}")

for M in (1024, 2048, 4096):
    inputs = ops.build_inputs("norm_quant_qkv", "prefill", M, ops.DEFAULT_S, device, 0)
    K, N = inputs["K"], inputs["N"]
    h0, r0 = inputs["_hidden0"], inputs["_residual0"]
    w, eps, gsz = inputs["norm_weight"], inputs["eps"], inputs["group_size"]
    ng0, ng1 = split_groups(K // 128)

    h_ref, r_ref = h0.clone(), r0.clone()
    fused_add_rmsnorm(h_ref, r_ref, w, eps)
    q_ref = torch.empty((M, K), device=device, dtype=torch.float8_e4m3fn)
    sb_ref, sv_ref = make_scale_buffers(M, K, device)
    per_token_group_quant_8bit_v2(h_ref, q_ref, sv_ref, gsz, 1e-10, fk.fp8_min,
                                  fk.fp8_max, scale_ue8m0=True,
                                  fuse_silu_and_mul=False, masked_m=None)
    out_ref = torch.empty(M, N, dtype=torch.bfloat16, device=device)
    deep_gemm.fp8_gemm_nt((q_ref, sv_ref), (inputs["w_fp8"], inputs["w_scale"]), out_ref)
    torch.cuda.synchronize()

    hid, res = inputs["hidden"], inputs["residual"]
    q_c = torch.empty((M, K), device=device, dtype=torch.float8_e4m3fn)
    sb_c, sv_c = make_scale_buffers(M, K, device)
    out_c = torch.empty_like(out_ref)

    for rs in ("cuda0", "cute"):
        hid.copy_(h0); res.copy_(r0)
        if rs == "cute":
            fused_add_rmsnorm_quant_cute(hid, res, w, eps, q_c, sb_c, sv_c)
        elif isinstance(rs, str):
            fused_add_rmsnorm_quant_cuda(hid, res, w, eps, q_c, sb_c, sv_c,
                                         summode=int(rs[-1]))
        else:
            run_variant(hid, res, w, eps, q_c, sb_c, sv_c, ng0, ng1,
                        wmode=1, pack=1, rsqrt=rs, num_warps=4)
        deep_gemm.fp8_gemm_nt((q_c, sv_c), (inputs["w_fp8"], inputs["w_scale"]), out_c)
        torch.cuda.synchronize()

        resid_bad = int((res.view(torch.int16) != r_ref.view(torch.int16)).sum())
        q_bad = int((q_c.view(torch.int8) != q_ref.view(torch.int8)).sum())
        s_bad = int((sv_c.contiguous() != sv_ref.contiguous()).sum())

        # replicate the harness's layer-2 elementwise gate exactly
        r = torch.cat([out_ref.reshape(-1).float(), r_ref.reshape(-1).float()])
        c = torch.cat([out_c.reshape(-1).float(), res.reshape(-1).float()])
        abs_tol = max(ops.ABS_TOL_FACTOR * r.abs().max().item(), ops.NEAR_ZERO_FLOOR)
        ae = (c - r).abs()
        re_ = ae / r.abs().clamp_min(1e-30)
        fails = int(((ae >= abs_tol) & (re_ >= ops.REL_TOL)).sum())
        cd = ops.calc_diff(c, r)
        print(f"{M:6d} {str(rs):>6s} {resid_bad:10d} {q_bad:8d} {s_bad:10d} "
              f"{fails:14d} {cd:11.2e}  {'PASS' if fails == 0 else 'FAIL'}")
