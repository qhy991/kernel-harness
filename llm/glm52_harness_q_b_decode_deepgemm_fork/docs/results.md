# Results — q_b_decode DeepGEMM-GLM52 fork

## Verdict

**TARGET MET** — strictly **>35%** B200 HBM on both frozen decode shapes, via ONE
new DeepGEMM source mechanism (device-side fused UE8M0 scale pack). The mechanism
is correct for the full instantiable envelope (any `block_m`/`block_n`), not just
the frozen shapes.

Three idle-GPU CUPTI cold-L2 device-kernel-span gates (NVIDIA B200), medians
(fork commit `3b883898`, supersedes round-0 `4c2c22f`):

| M | median cand µs | ceiling µs (35%) | median HBM | pass |
|---:|---:|---:|---:|:---:|
| 16 | 11.81 | `<12.185966` | 36.11% | yes |
| 32 | 11.92 | `<12.385280` | 36.37% | yes |

Per-gate (all three pass on both shapes; per-gate CV 0.43–0.74%):

| gate | M16 µs | M16 HBM | M32 µs | M32 HBM |
|---:|---:|---:|---:|---:|
| 1 | 11.81 | 36.11% | 11.94 | 36.31% |
| 2 | 11.80 | 36.14% | 11.90 | 36.43% |
| 3 | 11.85 | 35.99% | 11.92 | 36.37% |

All gates: correctness PASS, `calc_diff = 0` (bit-exact vs stock oracle),
post-timing recheck passed, performance gate MET, geomean speedup vs stock 2.87×.

**Envelope correctness.** `fp8_gemm_nt_fused` is bit-exact (`calc_diff = 0` vs
stock and vs the pre-pack path) for M ∈ {16, 32, 64, 128} — i.e. `BLOCK_M` ∈ {16,
32, 64, 128}, exercising `BLOCK_M > 32` where the round-0 kernel packed only SFA
rows 0–31. Host asserts bound the fused entry to the fp8-e4m3 / per-128-block /
dense envelope its in-kernel pack implements.

## Shared fork registration

| Field | Value |
|---|---|
| Fork root | `/home/qinhaiyan/DeepGEMM-GLM52` |
| Branch | `glm52-experiments` |
| Registered commit | `3b883898b77302ba76daeb3fb33947291e2e2083` |
| Upstream base | `v0.1.4` / `731e7c7a97d269e4b9f482ea18d0e709a948f293` |
| Import alias | `deep_gemm_experimental` |
| Overlay | `overlays/3b883898.../site/deep_gemm_experimental` |
| JIT cache | `overlays/3b883898.../jit_cache` |
| Stock | untouched `sgl-deep-gemm==0.1.4` in Kernel-Harness `.venv` (mtime Jul 14, pre-campaign) |

## Mechanism (single new fork source change)

**Device-fused UE8M0 scale pack** — opt-in `fp8_gemm_nt_fused` entry.

*Why it was needed.* The op is a 32 MiB weight stream (`out[M,16384] =
x[M,2048] @ w[16384,2048].T`, FP8). The GEMM alone already streams at ~35.9%
HBM (M16 11.87 µs), but the mandatory per-call UE8M0 scale repack ran as a
**separate kernel** whose ~1.3–2 µs launch-overhead floor cannot be hidden
(pipeline depth caps pre-sync overlap), dragging the timed device-kernel span to
~29%. The pack budget to clear 35% is only ~0.3 µs — below any separate launch.
So >35% *requires* removing the separate pack, i.e. fusing it into the GEMM.

*What changed.* `fp8_gemm_nt_fused` takes the raw f32 per-128-block scales and
packs them to the UE8M0 SF layout **inside** the kernel. A first naive attempt
that packed in the single-lane weight-stream producer was *slower* (the cold f32
reads + smem writes landed on warp 0's critical path; M32 regressed to 23%). The
working design packs in **warp 2 (the UTCCP transposer)** — 32 lanes,
coalesced f32 reads, in the SF warp's existing slack and off the weight-stream
producer's path — writing the byte-identical pre-transpose SF smem the TMA would
have. Consumers (transpose + UTCCP + MMA) are unchanged, so `calc_diff = 0`.
Each N-tile's SFB is CTA-local, so no grid sync is needed. Existing entrypoints
are untouched (`kFuseScalePack` defaults false; SF-TMA path unchanged).

Files: `deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh`,
`csrc/jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp`, `csrc/apis/gemm.hpp`,
`csrc/tvm_ffi_api.cpp`, `sgl_deep_gemm/__init__.py`.

## Diagnostics that drove the mechanism

- Span decomposition (CUPTI cold-L2): `full = pack(2.6µs) + gemm(11.9µs)`;
  `gemm_only` = 35.9% (M16) / 35.7% (M32) — the pack was the entire deficit.
- NCU (cold-L2, base clock): GEMM is DRAM-bound but only ~25% of DRAM peak —
  latency/overhead-bound, not BW-saturated (headroom exists; the wall is not
  physical here, unlike the extreme-HBM span-floor no-go cases).
- Separate-kernel launch floor (~1.3–2 µs) proves a separate pack can never fit
  the ~0.3 µs budget → fusion is mandatory.

## Artifacts

- Gates: `results/gates_fused/gate{1,2,3}.log`, `results/gates_fused/summary.json`
- Diagnostics: `diag/{diag_decompose,gemm_only,test_fused_correctness,time_fused}.py`
- Prior (29.3%) baseline gates: `results/gates/`
- Tooling: `llm/scripts/deepgemm_glm52/{build_overlay.sh,loader.py,smoke_dual.py}`

## Evidence closure (phase decomposition, per-gate CV, idle GPU, NCU)

- **Span phase decomposition (AC-3).** Opt-in kernel `%globaltimer` probe
  (`kProfile` template, compiled out of production so `prof=nullptr` calls are
  byte-identical to the shipped kernel), aggregated over the launched CTAs
  (`diag/phase_decomp.py` → `diag/phase_decomp.json`). For the fused span the
  fixed serial cost is tiny and the rest is the overlapped memory-bound pipeline:

  | phase (fused, M16) | share of span |
  |---|---:|
  | prologue / launch (kernel-start → mainloop) | ~2.8% |
  | producer TMA-issue window (weight stream) | ~59% |
  | post-producer pipeline drain (MMA + epilogue) | ~31% |
  | CTA tail (slowest-CTA spread) | ~1–6% |

  So after fusing away the separate pack kernel there is **no large removable
  serial fixed cost** left — the span is the productive, warp-overlapped weight
  stream + MMA + epilogue. This is why the pack-launch floor (a separate kernel)
  was the whole >35% deficit and fusion was the correct and sufficient lever. It
  also bounds the stretch: gemm-only is already ~36%, so 40% is out of reach.
  (`%globaltimer` step is ~256 ns; treat the split as ratios.)

## Evidence closure (per-gate CV, idle GPU, NCU)

- **Per-gate stability (CV).** From the three authoritative gate logs
  (median/lo/hi), per-shape CV estimate is **0.43–0.74%** — far tighter than the
  ~2–3% HBM margins, so the 3-gate median >35% is robust. A 200-sample cold-L2
  re-run gives median 11.62 µs (36.7%) M16 / 12.03 µs (36.0%) M32; full-sample CV
  (incl. cold-start tail) 2.8%/2.0%. Recorded in
  `results/gates_fused/cv_idle_evidence.json`.
- **Idle-GPU evidence.** `run_gates.sh` selects the lowest-memory GPU; snapshots
  before/after show the selected GPU at 0% util / 120 MHz idle pre-run and
  boost-pinned (1965 MHz) during measurement, with the other three GPUs untouched
  (`cv_idle_evidence.json`).
- **NCU on the fused SM100 kernel.** `results/ncu/qb_decode_fused_m16.ncu-rep`
  (+ `..._metrics.txt`). Kernel signature confirms the fused path
  (`sm100_fp8_fp4_gemm_1d1d_impl<... kFuseScalePack=1 ...>`, extra
  `const float*, const float*, int×4` SF params), grid (128,1,1). Cold-L2 base
  clock: DRAM 26% of peak (Compute 12.5%, L2 25%) — still latency/overhead-bound,
  i.e. the warp-2 fused pack adds negligible DRAM traffic vs the 25% pre-fuse
  baseline (confirms the pack is nearly free and off the weight-stream path).
- Byte model (fixed, from `glm52_ops.cost`): M16 34,120,704 B, M32 34,678,784 B
  (32 MiB weight dominates); HBM% = byte model / CUPTI median span ÷ 8.0e12.

## Rollback

```bash
cd /home/qinhaiyan/DeepGEMM-GLM52
git checkout glm52-experiments
git revert 3b883898b77302ba76daeb3fb33947291e2e2083     # or reset --hard 0b39e972...
/home/qinhaiyan/KDA-Pilot-Exp/llm/scripts/deepgemm_glm52/build_overlay.sh
```

The candidate auto-falls back to the pre-pack `fp8_gemm_nt` path (proven ~29%)
if a loaded overlay lacks `fp8_gemm_nt_fused`. Stock Harness package never
overwritten.
