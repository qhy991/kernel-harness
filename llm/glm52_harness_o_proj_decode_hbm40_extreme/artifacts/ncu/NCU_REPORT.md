# NCU / nsys Decomposition — o_proj_decode extreme (AC-2)

Environment: NVIDIA B200 (SM100, cap 10.0), driver 610.43.02, CUDA 13.0, torch 2.11.0+cu130,
deep_gemm 0.1.4, HBM peak 8.0 TB/s. GPU 0, verified idle. Profilers: ncu 2026.1.1, nsys 2025.6.3.
Raw files: `artifacts/ncu/pack_M{16,32}.txt`, `artifacts/ncu/gemm_M{16,32}.txt`,
`artifacts/nsys/kernsum_M{16,32}.txt`, `artifacts/nsys/cand_M{16,32}.nsys-rep`,
`artifacts/probes/floor_probe_run1.log`.

## The candidate launches exactly two device kernels per call

`fused_pack_kernel` (the scale pack) → `deep_gemm::sm100_fp8_fp4_gemm_1d1d_impl` (the GEMM).
The authoritative CUPTI device-kernel span covers pack.start → GEMM.end, so it includes the
pack kernel, the pack→GEMM gap, and the GEMM. (The other kernels nsys shows — elementwise/
reduce/copy/fill — are one-time `build_inputs`/clone setup in the profile driver, NOT the timed
`run()` path.)

## 1. `fused_pack_kernel` — the optimization target (launch/occupancy/latency-bound)

| metric | M=16 | M=32 | reading |
|---|---|---|---|
| DRAM Throughput | **0.10%** | **0.12%** | moves ~0.77 MB — ~1/28th of HBM; nowhere near bandwidth-bound |
| Memory Throughput | 2.40% (7.58 GB/s) | 2.59% (9.08 GB/s) | idem |
| Compute (SM) Throughput | 6.66% | 7.06% | not compute-bound either |
| Grid / Block | 1568 / 128 | 1568 / 128 | 200,704 threads, 4 reads + 1 scalar int32 store each |
| **Waves Per SM** | **0.66** | **0.66** | does not fill even one wave across 148 SMs |
| Achieved Occupancy | 49.8% | 50.4% | half of theoretical |
| Registers/thread | 18 | 18 | not register-limited |
| Duration (NCU, serialized) | 4.86 µs | 4.96 µs | inflated by NCU replay |
| Duration (nsys, warm) | ~2.30 µs | ~2.37 µs | matches the timed `pack_only` |

**Named bottleneck:** the pack kernel is **launch/latency- and occupancy-bound**, not
bandwidth-bound. It writes only ~0.77 MB yet costs ~2.3–2.7 µs (~285 GB/s effective), because
(a) the grid is a sub-one-wave scatter (0.66 waves/SM), (b) each thread does trivial work
(4 strided 4-byte reads → one scalar 4-byte store), and (c) the 128 threads of each weight
row-block redundantly re-read the same 4 source floats. This is the metric a CUDA/CuTe rewrite
must target: raise bytes-per-launch and store width (128-bit vectorized, coalesced stores),
collapse the grid to work-dense blocks, and remove redundant reads — i.e. turn a latency-bound
scatter into a short bandwidth-bound burst. (Satisfies AC-2's "named NCU metric" gate for t5.)

## 2. `deep_gemm::sm100_fp8_fp4_gemm_1d1d_impl` — NOT the target (memory-bound, near achievable)

| metric | M=16 | M=32 | reading |
|---|---|---|---|
| DRAM Throughput | **52.21%** | **49.03%** | memory-bound: DRAM ≫ compute |
| Compute (SM) Throughput | 14.83% | 27.65% | far from compute-bound |
| Duration (NCU, cold-L2) | 26.24 µs | 28.19 µs | the ~100 MB weight stream dominates |
| Duration (nsys, warm) | 24.67 µs | 26.46 µs | partial L2 reuse back-to-back |

The GEMM streams the fixed ~100 MB weight and is memory-bound at ~50% of peak HBM — this is
DeepGEMM's tcgen05 behavior for small-M decode. It is already the near-optimal production body;
no roofline case supports hand-rolling it, and the GEMM floor (below) already clears 40%.
**BL-20260718-dont-handroll-fp8-gemm applies: no GEMM-side change (t11 stays off).**

## 3. Authoritative floor decomposition (CUPTI cold-L2 device-kernel median, repeat=10×rep=30)

| M | end2end | GEMM floor | pack_only | residual (pack+gap) | GEMM-floor HBM% | 40% ceiling |
|---|---|---|---|---|---|---|
| 16 | 33.168 µs | **30.720 µs** | 2.720 µs | 2.448 µs | **41.16%** | 31.611 µs |
| 32 | 34.488 µs | **31.184 µs** | 2.712 µs | 3.304 µs | **40.73%** | 31.757 µs |

- **The GEMM floor clears 40% on BOTH shapes** → 40% HBM is physically reachable by pack-side
  work alone. This is NOT a no-go.
- pack→GEMM gap ≈ residual − pack_only ≈ **−0.27 µs (M=16, pack tail overlaps GEMM prologue)**
  and **+0.59 µs (M=32)** → PDL/graph gap-removal helps mainly M=32; the dominant lever on both
  shapes is making the pack kernel itself much cheaper.

## 4. Target math (what t5/t6 must achieve)

| M | e2e now | ceiling | must remove from span | ⇒ pack+gap budget |
|---|---|---|---|---|
| 16 | 33.168 | 31.611 | 1.557 µs | ≤ 0.891 µs |
| 32 | 34.488 | 31.757 | 2.731 µs | ≤ 0.573 µs |

Reaching 40% means cutting pack+gap from ~2.4–3.3 µs to ≤0.57–0.89 µs — plausible for a 0.77 MB
write once it runs bandwidth-bound instead of launch-bound.

**42% stretch is unreachable within scope:** it needs e2e ≤ 30.106 µs (M=16), below the
30.720 µs GEMM floor. Only a GEMM rewrite (out of scope) could reach it, so 40% is the real target.
