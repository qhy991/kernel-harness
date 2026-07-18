"""D5b deploy-and-measure benchmark (R18): time the verified grouped-masked D5b CuTe-DSL kernel
against the shipped Triton kernel on the real task shapes, and check correctness vs the reference.

This is the WIN-protecting de-risk step: it answers "is D5b even competitive with the Triton path
(~46/46/74 us)?" before wiring any dispatch into solution.py. Compile/warm once, then time steady
state (no per-call JIT). Run: CUDA_VISIBLE_DEVICES=3 <venv-python> kda/bench_d5b.py
"""
import os
import sys
import importlib.util

import torch

_TASK_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "testbench", "tasks", "glm52", "moe_gate_proj_prefill")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # for `import d5b_gemm`


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _time(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters * 1000.0  # us


def main():
    dev = torch.device("cuda")
    ref = _load("_ref", os.path.join(_TASK_DIR, "reference.py"))
    sol = _load("_sol", os.path.join(_TASK_DIR, "solution.py"))
    import d5b_gemm

    print(f"{'M':>6} {'Mp':>4} | {'triton_us':>10} {'d5b_us':>10} {'d5b/tri':>8} | "
          f"{'correct':>7} {'max_abs':>9} {'matched':>8}")
    for M in (1024, 2048, 4096):
        d = ref._build_masked({"E": 8, "M": M, "K": 6144, "N": 2048}, dev)
        a_fp8, a_s, b_fp8, b_s = d["a_fp8"], d["a_s"], d["b_fp8"], d["b_s"]
        masked_m = d["masked_m"].to(torch.int32)
        Mp = d["out"].shape[1]

        # Correctness: D5b vs the dev reference (BF16-rounded), on written blocks.
        out_d5b = d["out"].clone()
        d5b_gemm._run_d5b(a_fp8, a_s, b_fp8, b_s, out_d5b, masked_m)
        torch.cuda.synchronize()
        ref_out = sol._dequant_matmul_reference(a_fp8, a_s, b_fp8, b_s, d["out"].clone(), masked_m)
        # Compare only WRITTEN rows (skipped rows are the input buffer in both).
        blocks = ((masked_m.to(torch.int64) + 127) // 128) * 128
        row_ids = torch.arange(Mp, device=dev)
        wmask = (row_ids[None, :] < blocks[:, None].clamp(max=Mp)).unsqueeze(-1)
        diff = ((out_d5b.float() - ref_out.float()).abs() * wmask.float())
        max_abs = diff.max().item()
        matched = ((diff <= (0.1 + 0.05 * ref_out.float().abs())) | ~wmask).float().mean().item()
        correct = (max_abs <= 0.015625 * 1.0001) and (matched >= 0.999)

        # Latency: steady-state (compiled/warmed) D5b vs Triton run().
        out_t = d["out"].clone()
        tri_us = _time(lambda: sol.run(a_fp8, a_s, b_fp8, b_s, out_t, masked_m,
                                       d["expected_m"], d["m_indices"], d["layout"]))
        out_b = d["out"].clone()
        d5b_us = _time(lambda: d5b_gemm._run_d5b(a_fp8, a_s, b_fp8, b_s, out_b, masked_m))
        print(f"{M:>6} {Mp:>4} | {tri_us:>10.2f} {d5b_us:>10.2f} {d5b_us/tri_us:>8.2f} | "
              f"{str(correct):>7} {max_abs:>9.5f} {matched:>8.5f}", flush=True)
    print("BENCH_D5B_DONE", flush=True)


if __name__ == "__main__":
    main()
