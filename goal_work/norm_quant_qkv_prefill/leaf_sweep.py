"""Leaf-level tuning of the fused norm+quant kernel + the identity record.

Reports, for every configuration actually timed: register count, spill bytes,
shared memory, launch geometry and the SHA-256 of the compiled cubin and PTX —
so the binary that produced a number can be proved to be the one claimed.

Achieved bandwidth uses the byte model in fused_nq's docstring against an
INDEPENDENT streaming rate (a >L2 bf16 copy), never this kernel's own bytes
divided by its own time.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import statistics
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
tb_timing = _load("_tb_timing", REPO / "testbench/harness/timing.py")

import fused_nq  # noqa: E402
from fused_nq import fused_add_rmsnorm_quant, make_scale_buffers  # noqa: E402
from sgl_kernel import fused_add_rmsnorm  # noqa: E402
from sglang.srt.layers.quantization import fp8_kernel as fk  # noqa: E402
from sglang.jit_kernel.per_token_group_quant_8bit_v2 import (  # noqa: E402
    per_token_group_quant_8bit_v2)

device = torch.device("cuda:0")


def stream_bw(nbytes=int(512e6)):
    n = nbytes // 2
    a = torch.empty(n, dtype=torch.bfloat16, device=device)
    b = torch.empty(n, dtype=torch.bfloat16, device=device)
    for _ in range(5):
        b.copy_(a)
    torch.cuda.synchronize()
    ts = []
    for _ in range(20):
        s, e = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        s.record(); b.copy_(a); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return (2 * n * 2) / (statistics.median(ts) * 1e-3)


def kernel_identity(jit_fn):
    """(n_regs, n_spills, smem, cubin_sha256, ptx_sha256, name) of the single
    compiled variant currently in the JIT cache."""
    out = []
    for k in jit_fn.device_caches.values() if hasattr(jit_fn, "device_caches") else []:
        pass
    cache = getattr(jit_fn, "cache", None)
    kernels = []
    if cache:
        for per_dev in cache.values():
            kernels.extend(per_dev.values())
    else:
        for per_dev in jit_fn.device_caches.values():
            kernels.extend(per_dev[0].values())
    for k in kernels:
        md = k.metadata
        cub = getattr(k, "asm", {}).get("cubin", b"")
        ptx = getattr(k, "asm", {}).get("ptx", "")
        out.append(dict(
            name=getattr(md, "name", "?"),
            n_regs=getattr(md, "num_regs", None) or getattr(md, "n_regs", None),
            n_spills=getattr(md, "num_spills", None) or getattr(md, "n_spills", None),
            shared=getattr(md, "shared", None),
            num_warps=getattr(md, "num_warps", None),
            cubin_sha256=hashlib.sha256(cub).hexdigest() if cub else None,
            ptx_sha256=hashlib.sha256(ptx.encode()).hexdigest() if ptx else None,
        ))
    return out


BW = stream_bw()
print(f"independent stream bandwidth (>L2 bf16 copy, read+write): {BW/1e12:.3f} TB/s\n")

report = {"stream_bw_bytes_per_s": BW, "shapes": {}}

for M in (1024, 2048, 4096):
    inputs = ops.build_inputs("norm_quant_qkv", "prefill", M, ops.DEFAULT_S, device, 0)
    K = inputs["K"]
    hidden, residual, w = inputs["hidden"], inputs["residual"], inputs["norm_weight"]
    eps, gsz = inputs["eps"], inputs["group_size"]
    x_fp8 = torch.empty((M, K), device=device, dtype=torch.float8_e4m3fn)
    s_base, s_view = make_scale_buffers(M, K, device)

    B = 2  # bf16
    bytes_stock = M * (4 * K * B + K * B + K + (K // 128) * 4)
    bytes_fused = M * (3 * K * B + K + (K // 128) * 4)

    def t(fn):
        return tb_timing.time_runnable(fn, warmup=10, rep=50, device=device) * 1e3

    t_norm = t(lambda: fused_add_rmsnorm(hidden, residual, w, eps))
    t_quant = t(lambda: per_token_group_quant_8bit_v2(
        hidden, x_fp8, s_view, gsz, 1e-10, fk.fp8_min, fk.fp8_max,
        scale_ue8m0=True, fuse_silu_and_mul=False, masked_m=None))
    t_pair = t_norm + t_quant
    print(f"M={M:5d}  stock norm {t_norm:7.3f}us  quant {t_quant:7.3f}us  "
          f"pair {t_pair:7.3f}us   -> {bytes_stock/t_pair/1e6:6.3f} TB/s "
          f"({100*bytes_stock/t_pair/1e6/(BW/1e12):.0f}% of stream)")

    rows = []
    for nw in (4, 8, 16, 32):
        fused_nq._fused_add_rmsnorm_quant_ue8m0.cache.clear() \
            if hasattr(fused_nq._fused_add_rmsnorm_quant_ue8m0, "cache") else None
        try:
            fused_add_rmsnorm_quant(hidden, residual, w, eps, x_fp8, s_base, s_view,
                                    num_warps=nw)
            torch.cuda.synchronize()
        except Exception as exc:
            print(f"   num_warps={nw:2d}  FAILED {type(exc).__name__}: {exc}"[:140])
            continue
        tt = t(lambda: fused_add_rmsnorm_quant(hidden, residual, w, eps, x_fp8,
                                               s_base, s_view, num_warps=nw))
        ids = [i for i in kernel_identity(fused_nq._fused_add_rmsnorm_quant_ue8m0)
               if i["num_warps"] == nw]
        idr = ids[-1] if ids else {}
        bw = bytes_fused / tt / 1e6
        rows.append({**idr, "num_warps": nw, "us": round(tt, 3),
                     "tbps": round(bw / 1e3, 4),
                     "speedup_vs_pair": round(t_pair / tt, 4)})
        print(f"   num_warps={nw:2d}  {tt:7.3f}us  {bw/1e3:6.3f} TB/s  "
              f"({100*bw*1e9/BW:.0f}% of stream)  leaf {t_pair/tt:.3f}x   "
              f"regs={idr.get('n_regs')} spills={idr.get('n_spills')} "
              f"smem={idr.get('shared')}")
    report["shapes"][str(M)] = dict(
        M=M, t_norm_us=t_norm, t_quant_us=t_quant, t_pair_us=t_pair,
        bytes_stock=bytes_stock, bytes_fused=bytes_fused, configs=rows)
    print()

Path(HERE / "leaf_sweep.json").write_text(json.dumps(report, indent=2))
print(f"wrote {HERE / 'leaf_sweep.json'}")
