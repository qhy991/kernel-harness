"""AC-4 floor decomposition for moe_gate packed-UE8M0 candidate.

Times, per shape, with L2 flushed cold before each measured launch:
  * pack-only  : the fused CUDA scale-pack kernel (fresh alloc each call)
  * gemm-only  : fp8_m_grouped_gemm_nt_masked(disable_ue8m0_cast=True, PDL) on
                 PRE-PACKED scales (the irreducible matmul floor)
  * e2e        : pack + gemm + PDL  (== what run() does)

Reports device-kernel medians and the implied HBM% so we can see the pack is a
negligible fraction of the ~31 us span and the GEMM floor already clears 40%.
"""
import os, sys, statistics
sys.path.insert(0, "/home/qinhaiyan/Kernel-Harness/testbench/harness")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "candidate"))
import torch, deep_gemm, glm52_ops as ops
import candidate as C

DEV = "cuda:0"
BYTES = {16: 102_023_168.0, 32: 103_358_464.0}
PEAK = 8.0e12
ITERS, WARMUP = 200, 30
_flush = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.int32, device=DEV)  # 256MB > L2

def _cold_time(fn):
    # warmup
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(ITERS):
        _flush.zero_()  # evict L2
        torch.cuda.synchronize()
        s = torch.cuda.Event(True); e = torch.cuda.Event(True)
        s.record(); fn(); e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1e3)  # ms -> us
    return statistics.median(ts)

def main():
    assert C._pack_scales is not None, "CUDA extension not built"
    print(f"{'shape':>5} {'pack_us':>8} {'gemm_us':>8} {'e2e_us':>8} "
          f"{'gemm_HBM%':>9} {'e2e_HBM%':>8} {'pack_frac':>9}")
    for M in (16, 32):
        inp = ops.build_inputs("moe_gate", "decode", M, 65536, DEV, 0)
        x_fp8, w_fp8 = inp["x_fp8"], inp["w_fp8"]
        xs, ws, out = inp["x_scale"], inp["w_scale"], inp["out"]
        mm, em = inp["masked_m"], inp["expected_m"]
        xp, wp = C._pack_scales(xs, ws)  # pre-packed for gemm-only

        saved = C._get_pdl()
        def pack_only():
            C._pack_scales(xs, ws)
        def gemm_only():
            C._set_pdl(True)
            deep_gemm.fp8_m_grouped_gemm_nt_masked((x_fp8, xp), (w_fp8, wp), out, mm, em,
                                                   disable_ue8m0_cast=True)
            C._set_pdl(saved)
        def e2e():
            C.run(inp)

        t_pack = _cold_time(pack_only)
        t_gemm = _cold_time(gemm_only)
        t_e2e  = _cold_time(e2e)
        hbm_gemm = BYTES[M] / (t_gemm * 1e-6) / PEAK * 100
        hbm_e2e  = BYTES[M] / (t_e2e  * 1e-6) / PEAK * 100
        print(f"{('M'+str(M)):>5} {t_pack:8.3f} {t_gemm:8.3f} {t_e2e:8.3f} "
              f"{hbm_gemm:9.2f} {hbm_e2e:8.2f} {t_pack/t_e2e*100:8.1f}%")

if __name__ == "__main__":
    main()
