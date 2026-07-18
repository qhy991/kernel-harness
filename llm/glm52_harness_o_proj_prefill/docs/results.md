# Results — GLM-5.2 o_proj prefill FP8 GEMM (Kernel-Harness bridge)

**Terminal verdict: PARTIAL WIN delivered · EVIDENCE-BACKED NO-GO on the all-shape hard target.**

The vendored candidate passes the authoritative harness (exit 0: correct on all three shapes, 3 wins, 0 regressions, median-of-3) but misses every hard per-shape latency/utilization target. NCU + nsys evidence shows the hard targets require exceeding DeepGEMM's already-near-speed-of-light SM100 FP8 GEMM kernel, which is not achievable under the frozen f32-block-scale contract and the stateless (DEC-3) constraint.

## Environment
Idle B200 GPU 0 · driver 610.43.02 · CUDA 13.0 (nvcc 13.2) · torch 2.11.0+cu130 · deep_gemm 0.1.4 · harness `7d79e5e`. Full packet in `run_log.md`. Implied FP8 dense peak = 4500 TFLOPS.

## Final candidate (vendored: `candidates/candidate_final.py`, live at task `candidate.py`)
`deep_gemm.fp8_gemm_nt(..., compiled_dims="mnk")` + `deep_gemm.set_pdl(True)` at import; 148 SMs; stateless (no cached/transformed operand copies, DEC-3-compliant).

## Authoritative median-of-3 gate (candidate.py, exit 0 ×3, all correct pre+post-timing)

| M | baseline median µs | candidate median µs | speedup (live) | user-approx target speedup | util% | target µs | target util | **meets hard target?** |
|---:|---:|---:|---:|---:|---:|---:|---:|:--:|
| 1024 | 90.592 | 87.753 | **1.032×** | ~1.38× | 52.21 | 65.4 | 70% | ❌ |
| 2048 | 142.161 | 139.416 | **1.020×** | ~1.17× | 65.72 | 122.2 | 75% | ❌ |
| 4096 | 272.424 | 268.834 | **1.013×** | ~1.20× | 68.17 | 229.1 | 80% | ❌ |

Harness verdict: 3 wins / 0 regressions → exit 0 (PARTIAL WIN). Both denominators reported: live same-run baseline (90.59/142.16/272.42 µs) and the user-stated approximate targets (~1.38/1.17/1.20×). Required same-run speedups to MEET target: 1.385× / 1.163× / 1.189×.

### Note on latency ⟺ utilization
At the fixed 4500 TFLOPS peak, util = FLOPs/(time·peak), so each latency target maps exactly to its util target (65.4µs↔70.05%, 122.2µs↔74.98%, 229.1µs↔79.99%). Meeting one meets the other; DEC-2 ("both strictly required") is satisfied by construction. Gate on latency.

## Named bound (NCU application-replay on the isolated DeepGEMM GEMM kernel + nsys per-call breakdown)

`fp8_gemm_nt` per call = a fixed **~20 µs f32→ue8m0 scale-layout transform** (`transpose_and_pack_fp32_into_ue8m0`, `pack_fp32_into_ue8m0`, gather, arange, div_floor) **then** the GEMM. The transform is ~M-independent, so it is ~22% of runtime at M=1024 and ~7% at M=4096 — this, not GEMM slowness, is why overall util rises with M. Both candidate and reference pay it identically.

Isolated GEMM kernel (`sm100_fp8_fp4_gemm_1d1d_impl`, 128×128 tile, 148 persistent CTAs = 1/SM):

| M | GEMM-only µs | tensor-pipe active% | SM throughput% | achieved FP8 util% | vs target µs |
|---:|---:|---:|---:|---:|---|
| 1024 | 67.6 | 81.7 | 76.1 | 67.8 | GEMM alone (67.6) **> 65.4 target** |
| 2048 | 121.8 | 91.7 | 86.8 | 75.2 | GEMM alone (121.8) **< 122.2 target** |
| 4096 | 250.7 | **95.6** | 91.5 | 73.1 | GEMM alone (250.7) **> 229.1 target** |

Per-shape bound:
- **M=1024** — GEMM alone (67.6 µs) is already above the 65.4 µs target. Meeting it needs beating DeepGEMM's GEMM by >3.4% *and* removing all ~20 µs transform overhead. Tensor pipe 81.7% active leaves some room, but small-M scheduling + scale work make it fragile. (Custom-kernel odds ~10–20%.)
- **M=2048** — GEMM alone (121.8 µs) already beats the 122.2 µs target by 0.4 µs. Blocked ONLY by the ~20 µs transform. Reachable if the transform is removed without slowing the GEMM — which requires caching packed scales (forbidden by DEC-3) or a fused custom kernel matching a 91.7%-tensor-active GEMM with near-free in-kernel scale packing. (Odds ~35–50%, only if DEC-3 relaxed.)
- **M=4096** — GEMM is 95.6% tensor-pipe-active / 91.5% SM throughput. The 73.1%→80% achieved-util gap is not recoverable slack; the pipe is nearly continuously active. Needs a ~9.4% faster-than-DeepGEMM GEMM. (Odds ~5–10%.)

## Escalation decision (Codex, `docs/artifacts/codex/escalation_decision.txt`)
**NO_GO.** Do not continue knobs (ceiling ~1.01–1.03× vs required 1.16–1.39×). Do not escalate to a custom SM100 kernel as the campaign path: it would have to match/beat an already 91.7–95.6% tensor-pipe-active DeepGEMM kernel on all three shapes under DEC-3 — not a credible all-shape median-of-3 strategy. A research-only spike could test the M=2048 DEC-3-fusion idea, but it is not worth a campaign round against the all-shape target.

## DEC-3 impact (surfaced for user reconsideration)
DEC-3 (stateless; no cached packed ue8m0 scales) is the sole blocker for **M=2048** (GEMM-only 121.8 µs < 122.2 µs target). Relaxing DEC-3 to allow precomputing the packed scales once per frozen shape (outside the timed region; correctness re-checked pre+post-timing) would plausibly bring M=2048 to target. **However, relaxing DEC-3 does not unblock M=1024 (still needs a faster-than-DeepGEMM GEMM) or M=4096 (near-saturated tensor pipe).** See Pending User Decision DEC-4 in `.humanize/kernel-agent/refined-plan.md`/goal-tracker.

## Attempt ledger / candidate DAG

| # | Config | Shapes result (median/probe) | Correct | Exit | Disposition |
|---|--------|------------------------------|:--:|:--:|---|
| A0 | reference `fp8_gemm_nt()` defaults (baseline) | 90.59/142.16/272.42 µs (median-of-3) | ✅ | 1 | baseline denominator |
| A1 | `compiled_dims=""` | 0.999/1.001/1.002× | ✅ | 1 | neutral — rejected |
| A2 | `compiled_dims="n"` | 0.999/1.001/1.002× | ✅ | 1 | neutral — rejected |
| A3 | `compiled_dims="k"` | 1.012/1.006/1.005× | ✅ | 0 | small win, superseded |
| A4 | `compiled_dims="nk"` | 1.011/1.006/1.005× | ✅ | 0 | small win, superseded |
| A5 | `compiled_dims="mn"` | 1.001/1.002/1.003× | ✅ | 1 | neutral — rejected |
| A6 | `compiled_dims="mnk"` | 1.016/1.008/1.006× | ✅ | 0 | best compiled_dims |
| A7 | `mnk` + `disable_ue8m0_cast=True` | — | ❌ | 2 | **correctness fail** (calc_diff vs ue8m0 reference) — rejected |
| A8 | `""` + `disable_ue8m0_cast=True` | — | ❌ | 2 | correctness fail — rejected |
| A9 | `mnk` + PDL (148 SMs) | 1.031/1.019/1.011× | ✅ | 0 | **best overall** |
| A10 | `mnk` + `num_sms=132` | 0.963/0.943/0.949× | ✅ | 0(w) | regressive vs A9 — rejected (compute-bound; SM loss unrecovered) |
| A11 | `mnk` + `num_sms=128` | 0.954/0.919/0.966× | ✅ | 0 | wave-quant hypothesis falsified — rejected |
| A12 | `mnk` + `num_sms=96` | 0.816/0.794/0.797× | ✅ | 0 | much worse — rejected |
| **FINAL** | **`mnk` + PDL, 148 SMs (median-of-3)** | **1.032/1.020/1.013×** | ✅ | **0** | **vendored** |

## Reproduce
```bash
cd $KDA_HARNESS_ROOT/testbench/tasks/glm52/o_proj_prefill
CUDA_VISIBLE_DEVICES=0 REMOTE_GPU_ID=0 ./run.sh        # exit 0, 3 wins, 0 regressions
```
Artifacts: `docs/artifacts/{baseline,gate,ncu,nsys,codex}/`.
