# Floor Table & Roofline (AC-2, t4)

Authoritative timer: CUPTI cold-L2 device-kernel median, repeat=10 × rep=30 × warmup=3, idle GPU 0.
HBM peak 8.0 TB/s. Raw: `artifacts/probes/floor_probe_run1.log`, `artifacts/probes/kernel_floor_probe.log`,
`artifacts/ncu/NCU_REPORT.md`. Codex roofline read: `docs/codex_t4_floor_analysis.md`.

## Floor decomposition (device-kernel median, µs)

| M | end2end | GEMM floor¹ | pack_only | residual² | GEMM-floor HBM% | 40% ceiling | must remove | pack+gap budget |
|---|---|---|---|---|---|---|---|---|
| 16 | 33.168 | 30.720 | 2.720 | 2.448 | 41.16% | 31.611 | 1.557 µs | ≤ 0.891 µs |
| 32 | 34.488 | 31.184 | 2.712 | 3.304 | 40.73% | 31.757 | 2.731 µs | ≤ 0.573 µs |

¹ GEMM floor = `deep_gemm.fp8_gemm_nt` with scales pre-packed OUTSIDE the timed window — a
non-accepted oracle, the hard lower bound. ² residual = end2end − GEMM floor = pack + pack→GEMM gap.

## Single-kernel launch/duration floor (the irreducible pack overhead)

| probe | µs | note |
|---|---|---|
| minimal kernel (zero 32 int32) | **2.136** | one trivial device kernel in this metric |
| write 0.77 MB (copy 6144×32 int32) | 2.688 | the packed weight-scale write size |
| fill 0.77 MB | 2.032 | pure store |
| add_ 0.77 MB | 2.592 | store + compute |

**A single legal device kernel floors at ~2.0 µs in this cold-L2 device-kernel-span metric** —
independent of how little work it does. (To be re-confirmed with a hand-written trivial kernel in
t5, in case `torch.zero_()` carries framework overhead.)

## Roofline interpretation

- **The GEMM is not the problem.** Prepacked DeepGEMM already reaches 41.16% (M=16) / 40.73%
  (M=32); it is memory-bound (DRAM 49–52%, compute 15–28%) and near its achievable bandwidth for
  small-M decode. No roofline case supports a rewrite (`BL-20260718-dont-handroll-fp8-gemm`).
- **The pack is the entire gap, and its cost is a launch floor, not work.** NCU: 0.10–0.12% DRAM,
  0.66 waves/SM — the ~0.77 MB write is ~0.1 µs of bandwidth, but the kernel costs ~2.3 µs because
  a device kernel cannot go below ~2 µs here.
- **Budgets are below the floor.** M=16 needs pack+gap ≤ 0.891 µs and M=32 ≤ 0.573 µs, both under
  the ~2 µs single-kernel floor. A better pack kernel (vectorized broadcast stores, one-wave grid,
  no redundant reads) reduces *work*, not the *launch floor*, so the residual cannot drop under
  budget while the pack remains a separate legal kernel.
- **The two allowed levers don't reach it.** Reused scratch (DEC-1) is a no-op in this metric
  (host-side alloc is outside the device span). PDL / launch-artifact CUDA graph (DEC-2) can only
  recover the M=32 +0.59 µs inter-kernel gap, not the pack kernel's own ~2 µs.
- **42% stretch is out of scope** (needs e2e ≤ 30.106 < 30.720 GEMM floor).

## Provisional disposition (to be confirmed empirically in t5/t6)

Evidence points to an **evidence-backed no-go on both shapes** under the fixed contract, because
`GEMM floor + irreducible single-kernel pack overhead` ≈ 30.72 + ~2.0 = ~32.7 µs (M=16) and
31.18 + ~2.0 = ~33.2 µs (M=32), both above the 40% ceilings. Per the plan's mandate to *exhaust
realistic pack-side headroom* and DEC-3's requirement to *measure* the irreducible overhead, t5
builds the best legal optimized pack (vectorized broadcast, one-wave grid) + a hand-written trivial
kernel to nail the true floor, and t6 tests PDL for the M=32 gap. The no-go is only declared if the
best measured pack+gap still exceeds budget on a shape.
