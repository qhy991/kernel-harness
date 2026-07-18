# Phase-2 Closeout — glm52/moe_gate_proj_prefill (B200, sm_100)

**Status: CLOSED / ARCHIVED — measured no-improvement campaign (AC-5 NOT MET; not "COMPLETE" under
the original ACs). The shipped Triton kernel is the Phase-2 deliverable (drop-in-verified WIN over
the DeepGEMM baseline). `solution.py` is byte-identical to the Phase-1 WIN across all of Phase 2 —
no promoted change, no regression.**

This document consolidates the full Phase-2 performance campaign (Rounds 0–19). It is the single
durable record; per-round detail lives in `kda/docs/d5b-feasibility.md` (§1–§18), the knowledge
entries `glm52--moe_gate_proj_prefill--b200--20260716{a..r}.json`, and the RLCR round summaries.

## 1. Goal and outcome
- **Goal (plan §7):** increase the WIN margin of the shipped independent single-launch Triton masked
  FP8 grouped GEMM on every sweep shape (esp. M=4096), primary target geomean ≥1.8× and M=4096 ≥1.4×.
- **Outcome:** every planned lever (D1/D2/D3, D4, D5a, D5b) was implemented and measured; **none is
  promotable**. AC-5's improvement-over-the-WIN target is not reachable within the explored+plausible
  design space. The shipped kernel — already a correct, independent, ~1.6× geomean WIN — is retained.

## 2. The retained deliverable (shipped Triton kernel)
`testbench/tasks/glm52/moe_gate_proj_prefill/solution.py` — a **single** Triton launch that:
- decodes the packed UE8M0 int32 scales **inline** in the GEMM (`2^(byte-127)` via bit-shift/bitcast,
  no host-side unpack) — the structural advantage that makes it hard to beat on this tiny problem;
- accumulates FP8×FP8 in FP32 with per-128-K block scaling;
- reads `masked_m` **on device** and honors the 128-row block-granular write (skipped blocks kept
  byte-identical); stores BF16 into `out`. Config `BLOCK_M=64, BLOCK_N=128, BLOCK_K=128, nw4, ns4`.
- **Independence (AC-2):** no `deep_gemm.fp8_m_grouped_gemm_nt_masked` in `run()`.

Reproduced Phase-2 floor (device 3, `evaluate.py --repeat 3`): **geomean 1.6188× / min-conservative
1.2427×** (M=1024 1.826×, M=2048 1.862×, M=4096 1.248×). Across the campaign the kernel latency was
unchanged (sol_us ~46/46/74); the geomean/min-cons fluctuate ±few% purely with the cold-L2 baseline
denominator (measured range ~1.5988–1.7049 on the byte-identical kernel).

## 3. Levers explored — all measured non-promotable
| Lever | What | Result | Evidence |
|-------|------|--------|----------|
| **D1/D2/D3** | Triton config sweep — BLOCK_M∈{32,64,128}×BLOCK_N∈{64,128}×nw∈{4,8}×ns∈{2..8} (52 configs) | Shipped `BLOCK_M=64/N=128/nw4/ns4` OPTIMAL on every shape | `kda/sweep_configs.py`, `kda/sweep_results.json`; NCU `kda/profile/shipped_M{1024,4096}.ncu-rep` (244 regs/thread, block-limit 2, ~10.6% occ) |
| **D4** | Persistent / grouped scheduling for M=4096 | TIE (waves 1.73→1.30 but occupancy unchanged — register-capped) | `kda/d4_persistent.py`, NCU `kda/profile/d4_persistent_M4096.ncu-rep` |
| **D5a** | Split-K over K=6144 (+ FP32 reduction) | SLOWER every shape (reduction/2nd-launch overhead) | `kda/d5a_splitk.py`, `kda/candidates.jsonl` |
| **D5b** | CUTLASS/CuTe-DSL tcgen05 MMA + TMEM accumulator, native UE8M0 block scaling | Built end-to-end, correctness-verified, but measured **4–7× SLOWER** | `kda/d5b_gemm.py`, `kda/bench_d5b.py`, feasibility §7–§18 |

**Root cause (confirms the R0/R2 roofline caveat):** this is a tiny **launch/overhead-bound**
problem. The ~2.7× SM-throughput headroom from a TMEM accumulator does not convert to lower latency;
the Triton win is low launch overhead, not a compute-efficiency gap.

## 4. D5b — the full build and its measured no-win (the deepest lever)
DEC-1 (user, R5): continue the D5b CUTLASS build for the higher ceiling. It was built and verified
in stages, each a reproduced boundary cleared (see feasibility §7–§17):
R10 dense BF16 tcgen05+TMEM tile → R13 FP8 e4m3 block-scaled tile (key fix: `filter_zeros=True` on
the SFA/SFB TMA copies) → R14 real packed-UE8M0→CUTLASS-SFA/SFB scale mapping → R15 K=6144 pipelined
48-tile mainloop → R16 E=8 grouped BF16 output → R17 device `masked_m` 128-row block-granular write +
Mp=256 → R18 deployable `_run_d5b` (compile-once per Mp + cached scatter indices + vectorized
host-sync-free scale remap). **All self-checks pass** (`D5B_*_OK`, max_abs ≤ 0.01562).

**R18 deploy-and-measure (`kda/bench_d5b.py`, steady state, device 3):** D5b is correct on all shapes
but 4–7× slower — full D5b ~285/285/281 µs vs Triton ~40/40/67 µs (M=1024/2048/4096). The split is
decisive: the **tcgen05+TMEM kernel alone** is ~46 µs (Mp=128) / ~77 µs (Mp=256) — already ≥ Triton
on **every** shape, so even a zero-cost remap could not win — and the mandatory DeepGEMM-packed →
CUTLASS-SFA/SFB scale remap adds ~207 µs (CUTLASS's block-scaled MMA needs pre-laid-out SFA/SFB
operands, an overhead Triton avoids by fusing the inline decode). Wiring D5b into `run()` would
regress the WIN (AC-4), so it is **not deployed**. The D5b library is preserved in `kda/d5b_gemm.py`
+ `kda/bench_d5b.py` as reusable building blocks and negative-result evidence.

## 5. Acceptance criteria at closeout
- **AC-1 / AC-1.1 (correctness / block-granular write):** MET (retained Triton; `evaluate.py`
  correct all shapes, `max_abs_err=0.015625`; drop-in verified).
- **AC-2 (independence):** MET (no DeepGEMM grouped-GEMM in `run()`).
- **AC-3 (no host value syncs / no per-call JIT / no result caching):** MET.
- **AC-4 (no regression):** MET (`solution.py` byte-identical; retained WIN ≥ floor within baseline
  noise; `integrate.py` → DROP-IN VERIFIED).
- **AC-5 (improvement over the WIN):** NOT MET, and **not reachable within the exhausted D1-D5 plan**
  — every lever measured non-promotable. This is the campaign's terminal result, not an open task.
- **AC-6 (evidence):** MET for the retained/non-promoted path — closeout knowledge entry
  `...20260716r` (+ per-round a..q); `integrate.py` DROP-IN VERIFIED; NCU for the shipped kernel and
  D4. Promotion artifacts (`benchmark.csv`/`candidates.jsonl`/NCU for a changed production path) are
  not required because nothing was promoted.

## 6. Verification trail (device 3)
- `integrate.py testbench/tasks/glm52/moe_gate_proj_prefill` → **DROP-IN VERIFIED** (invoked=1,
  match_ratio=1.0, max_abs_err≈1e-7..1e-5, restored, no nan/inf).
- `evaluate.py --repeat 3` → **WIN**, correct all shapes (representative R19: M=1024 1.833× / M=2048
  1.857× / M=4096 1.266×, geo 1.6379).
- `knowledge.py lint` → 0 problems (33 entries at closeout).
- `check_env.py` → passed (repo `.venv`, B200 sm_100, torch 2.11.0+cu130, CUDA 13.0, SGLang 7e229e2a).

## 7. If Phase 2 is ever re-opened (out of scope here — requires a NEW plan; DEC-2)
**DEC-2 RESOLVED (R22): the user accepted the no-improvement closeout and chose to retain the shipped
Triton WIN.** No new-hypothesis plan is authorized; the campaign is closed. The directions below are
recorded only as future research options should the task be re-opened under a new plan.

The only remaining ideas need a materially different kernel design, and are **low-confidence** given
the D5b kernel is already par-or-slower than Triton *before* any remap:
- a **persistent, dead-block-skipping** D5b kernel (skip the compute for masked-out row blocks, not
  just the store) to push the kernel below Triton; AND
- a **fully fused device-side scale application** (avoid CUTLASS's block-scaled MMA / the ~207 µs
  packed→SFA/SFB remap) — essentially re-deriving the kernel without the block-scaled MMA primitive.

Both together might close the gap, but neither is justified under the current (exhausted) plan.
**Outcome (user decision): accept the closeout and retain the shipped Triton WIN.**
