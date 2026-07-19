#!/usr/bin/env python3
"""Geometry sweep for the native pack, using the harness CUPTI cold-L2 device-span timer.
For each (tpb, split), measures pack-only and e2e span for M=16 and M=32, and checks the
pack stays byte-identical to the seed. Prints a table sorted by the binding M=16 e2e.
DIAGNOSTIC — the winning geometry is re-measured through run.sh authoritatively later.
"""
import os, sys, statistics, importlib.util
import torch, deep_gemm
sys.path.insert(0, "/home/qinhaiyan/Kernel-Harness/testbench/harness")
import glm52_ops
import timing as tbtiming

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
# Load the ARCHIVED native CUDA pack (has _EXT / tunable pack_scales_cuda); the shipped
# candidate/ is the Triton seed after the no-go revert and has no _EXT.
cand = load(os.path.join(ROOT, "results", "attempts", "cuda_native_pack", "candidate.py"), "cuda_cand")
seed = load(os.path.join(ROOT, "results", "attempts", "seed_candidate.py"), "seed_cand")
EXT = cand._EXT

DEV = "cuda:0"; REP = 50; WARMUP = 15
BYTES = {16: 102531072.0, 32: 104374272.0}
CEIL43 = {16: 29.806, 32: 30.342}

def med_us(fn):
    ms = tbtiming.bench_gpu_time_with_cupti(fn, warmup=WARMUP, rep=REP, cold_l2_cache=True, device=DEV)
    return statistics.median(ms) * 1000.0

def bytes_equal(a, b):
    return a.shape == b.shape and a.stride() == b.stride() and torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))

def build(M):
    inp = glm52_ops.build_inputs("moe_down", "decode", M, 65536, DEV, 0)
    n = inp["w_fp8"].shape[1]
    xs_seed, ws_seed = seed._pack_scales(inp["x_scale"], inp["w_scale"], n)
    return inp, n, xs_seed, ws_seed

def hbm(M, us): return 100.0 * BYTES[M] / (us * 1e-6) / 8.0e12

TPBS = [64, 128, 256, 512]
SPLITS = [1, 2, 4]

shapes = {M: build(M) for M in (16, 32)}
rows = []
for tpb in TPBS:
    for split in SPLITS:
        rec = {"tpb": tpb, "split": split}
        okbytes = True
        for M in (16, 32):
            inp, n, xs_seed, ws_seed = shapes[M]
            xs, ws = cand._alloc_packed(inp["x_scale"], inp["w_scale"], n)
            def do_pack():
                EXT.pack_scales_cuda(inp["x_scale"], inp["w_scale"], xs, ws, n, tpb, split, 0)
            do_pack()
            okbytes = okbytes and bytes_equal(xs, xs_seed) and bytes_equal(ws, ws_seed)
            def do_e2e():
                EXT.pack_scales_cuda(inp["x_scale"], inp["w_scale"], xs, ws, n, tpb, split, 0)
                deep_gemm.fp8_m_grouped_gemm_nt_masked((inp["x_fp8"], xs), (inp["w_fp8"], ws), inp["out"], inp["masked_m"], inp["expected_m"], disable_ue8m0_cast=True)
            rec[f"pack{M}"] = med_us(do_pack)
            rec[f"e2e{M}"] = med_us(do_e2e)
        rec["ok"] = okbytes
        rows.append(rec)
        print(f"tpb={tpb:4d} split={split}  pack16={rec['pack16']:.3f} e2e16={rec['e2e16']:.3f}({hbm(16,rec['e2e16']):.2f}%)  pack32={rec['pack32']:.3f} e2e32={rec['e2e32']:.3f}({hbm(32,rec['e2e32']):.2f}%)  bytesOK={okbytes}")

print("\n=== sorted by e2e16 (binding shape) ===")
for r in sorted(rows, key=lambda r: r["e2e16"]):
    m16 = "<=43%" if r["e2e16"] <= CEIL43[16] else "     "
    m32 = "<=43%" if r["e2e32"] <= CEIL43[32] else "     "
    both = "  *** BOTH>=43% ***" if r["e2e16"] <= CEIL43[16] and r["e2e32"] <= CEIL43[32] else ""
    print(f"tpb={r['tpb']:4d} split={r['split']}  e2e16={r['e2e16']:.3f} {m16}  e2e32={r['e2e32']:.3f} {m32}  pack16={r['pack16']:.3f} pack32={r['pack32']:.3f}{both}")
