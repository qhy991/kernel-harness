"""Bounded latency tuning sweep for the single-CTA Triton FP8 block GEMM.

Ranks (num_warps, num_stages) configs with the harness's own CUPTI cold-L2 timer
so the ranking matches evaluate.py. Not part of the timed solution. Run:

    CUDA_VISIBLE_DEVICES=3 PYTHONPATH=testbench \
        /home/qinhaiyan/Kernel-Harness/.venv/bin/python kda/tune_triton.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
TASK = ROOT / "testbench" / "tasks" / "glm52" / "index_k_proj_decode"
sys.path.insert(0, str(ROOT / "testbench"))
from harness.timing import clone_args, time_runnable  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    import triton  # noqa: F401

    ref = _load("_ref", TASK / "reference.py")
    # Materialize the same kernel solution.py ships.
    sol_src = (TASK / "solution.py").read_text()
    sol_ns = {"__name__": "solution.py", "__file__": "solution.py"}
    exec(compile(sol_src, "solution.py", "exec"), sol_ns)
    kernel = sol_ns["_KERNEL_MODULE"].block_fp8_gemm_kernel
    _GROUP = sol_ns["_GROUP"]

    def make_launch(num_warps, num_stages):
        def launch(args):
            x_fp8, x_scale, w_fp8, w_scale = args
            M, K = x_fp8.shape
            N = w_fp8.shape[0]
            out = torch.empty((M, N), dtype=torch.bfloat16, device=x_fp8.device)
            bm = max(16, triton.next_power_of_2(M))
            kernel[(1,)](
                x_fp8, w_fp8, x_scale, w_scale, out, M, K,
                x_fp8.stride(0), x_fp8.stride(1),
                w_fp8.stride(0), w_fp8.stride(1),
                x_scale.stride(0), x_scale.stride(1), w_scale.stride(1),
                out.stride(0), out.stride(1),
                BLOCK_M=bm, BLOCK_N=N, BLOCK_K=_GROUP, K_GROUPS=K // _GROUP,
                num_warps=num_warps, num_stages=num_stages,
            )
            return out
        return launch

    configs = [(nw, ns) for nw in (8, 16, 32) for ns in (2, 3)]
    for M in (16, 32):
        inp = ref.get_inputs({"M": M, "K": 6144, "N": 128}, torch.device("cuda"))
        args = [inp[k] for k in ("x_fp8", "x_scale", "w_fp8", "w_scale")]
        print(f"\n=== M={M} (cold-L2 median us; lower is better) ===")
        results = []
        for nw, ns in configs:
            launch = make_launch(nw, ns)
            launch(clone_args(args))  # compile
            torch.cuda.synchronize()
            ms = time_runnable(fn=lambda a: launch(a),
                               setup=lambda: clone_args(args), warmup=8, rep=20)
            results.append((ms * 1e3, nw, ns))
            print(f"  num_warps={nw} num_stages={ns}: {ms*1e3:8.2f} us")
        best = min(results)
        print(f"  BEST M={M}: {best[0]:.2f} us at num_warps={best[1]} num_stages={best[2]}")


if __name__ == "__main__":
    main()
