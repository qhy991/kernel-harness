# Results — glm52 / dsa_prefill_attn (Prefill) : reviewed NO-GO

**Verdict:** Correct on every shape; **≥1.15×-all-shapes TARGET NOT MET** — evidence-backed
reviewed **NO-GO**. Candidate restored to the pristine stock seed
(sha256 `05201e7e6fb059fa95f21eeb4b81eeaca06ac02c9ffb6ff58f3d9b4a01982083`, calc_diff 0).

Idle B200 GPU 0, CUPTI cold-L2 device-kernel median. Harness git `621586c`, sgl_kernel
0.4.4, torch 2.11.0+cu130, CUDA 13.2 (build) / 13.0 (torch). Seed=0, S=65536.

## Baseline (AC1) — stock `flash_mla_sparse_fwd`
| M | ref_us | bound | MFU | BW | calc_diff |
|---:|---:|---|---:|---:|---:|
| 1024 | 281.88 | compute | 46.05% | 10.0% | 0.0 |
| 2048 | 556.44 | compute | 46.67% | 8.5% | 0.0 |
| 4096 | 1109.64 | compute | 46.80% | 7.7% | 0.0 |

Compute-bound (AI 1289–1719 ≫ ridge 281). **Opposite regime to the dsa-decode NO-GO**
(which was BW/occupancy-starved at grid=M=16/32); prefill fills the grid (M CTAs, 6.9–27.7
waves/SM), so fresh evidence was gathered rather than reusing the decode argument.

## Span + NCU (AC3)
Committed evidence: `docs/artifacts/nsys/nsys_m1024_kern_sum.txt`,
`docs/artifacts/ncu/ncu_m{1024,4096}_details.txt` (raw `docs/ncu/*.ncu-rep`/`*.nsys-rep`
are local-only — repo-root ignores those extensions; regen commands in `docs/floor_evidence.md`).
- nsys: **exactly one launch per `run()`**: `sm100::fwd::head64::sparse_attn_fwd_kernel`
  (CuTe/tcgen05, TMA) = 7 instances for 7 calls. All radix_sort/randperm kernels
  (1024–5120 instances) are `build_inputs` construction, outside the timed window. No
  multi-launch host gap to remove.
- NCU: **Compute(TC) 68–71% SoL**
  (top pipe = Tensor Core), DRAM 22%, L2 hit 72% → not memory bound. Occupancy 17.6%
  (theoretical 18.75%), **Block Limit registers=1, smem=1** → 1 CTA/SM. 2.83 active
  warps/scheduler; **59.9% no-eligible-warp cycles**; 43% of 7.05 stall cycles are
  short-scoreboard waits on shared memory (MMA operands not staged).

## Source attempt (AC2/AC4) — isolated FlashMLA fork
Built a task-local FlashMLA fork from the EXACT pinned source sgl-kernel uses
(FlashMLA @`05e26647` + CUTLASS @`147f5673`), sm100-only, loaded ONLY by the candidate
(`fork_candidate/candidate.py`); the harness `.venv` was never touched. Fixed two
standalone-build issues (CUDA-13 `cccl` include for host TUs; `pybind11/stl.h` +
`torch/extension.h` at::Tensor caster in `api.cpp`).

- **Bit-exact reproduction**: `torch.equal(fork_out, stock_out) == True` on all 3 shapes
  (max_abs_diff 0.0). Contamination gate PASSED.
- **No free lunch**: through the gate on an idle GPU the fork is **0.986–0.996×**
  (`docs/logs/fork_reproduce_clean.log`) — a faithful rebuild is marginally *slower*
  (FlashMLA setup.py adds `-lineinfo --source-in-ptx`; the shipped `.so` omits them).
- **Variant probe — NUM_BUFS=4**: built to test "more buffering hides the MMA→smem
  stall". Compiles, but **fails at launch** (`cudaFuncSetAttribute` 293KB > 233KB cap,
  `phase1.cuh:667`, "invalid argument"). Empirical proof of the smem wall.

## Why 1.15× is unreachable (AC6) — see `docs/artifacts/occupancy_wall.md`
The kernel is a SOTA warp-specialized tcgen05/TMEM Blackwell kernel **already specialized
to our exact shapes** (D_Q=576, D_V=512, B_H=64, B_TOPK=64, NUM_BUFS=3 triple-buffered K,
dual-GEMM). It is TC-bound at 68–71% SoL, warp-starved at 1 CTA/SM. The three standard
cures for that starvation are ALL blocked, with hard evidence:
1. **More CTAs/SM** — register-hard (128×384=49,152; 2 CTAs=98,304 > 65,536/SM).
2. **More K buffers** — smem-hard (NUM_BUFS=3 saturates ~229KB; NUM_BUFS=4=293KB fails to
   launch on the 233KB B200 cap — proven).
3. **Smaller independent head tiles** — compile-time impossible: the UMMA atom asserts
   `M ∈ {64,128}` (`mma_sm100_umma.hpp:88`).

The only residual lever is a heroic rewrite of the vendor kernel's barrier/stage schedule
at fixed 1 CTA/SM to shave the scoreboard bubble — Codex-rated ~25–35% and "likely
net-loses" MMA efficiency; not a credible required next round for a +15% production target
against a pinned SOTA FlashMLA kernel. Codex independently confirmed the NO-GO
(`.humanize/skill/2026-07-20_07-30-08-*/output.md`).

Consistent with both sibling **prefill** tasks (o_proj, index_k) which also concluded
evidence-backed NO-GO on the all-shape hard target (GEMM/pipeline-floor bound).
