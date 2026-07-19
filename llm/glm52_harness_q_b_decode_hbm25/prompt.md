# KDA-Pilot-Exp: GLM-5.2 q_b_decode — strictly >25% HBM

Run a fresh KDA-Pilot + Humanize RLCR campaign on one idle NVIDIA B200 using
the frozen Kernel-Harness `glm52/q_b_decode` contract and API billing.

## Target

- Math: `out[M,16384] = x_fp8[M,2048] @ w_fp8[16384,2048].T`
- Frozen shapes: `M in {16, 32}`.
- Oracle: `glm52_ops.reference('q_b', 'decode', inputs)`, DeepGEMM
  `fp8_gemm_nt` with float32 block scales.
- Hard target: **strictly greater than 25% of B200 HBM peak on both shapes**.
- Stretch target: at least 27% HBM on both shapes.
- B200 denominator: 8.0 TB/s.

Under the frozen byte model:

| M | bytes_hbm | strict 25% latency ceiling |
|---:|---:|---:|
| 16 | 34,120,704 | `<17.060352 us` |
| 32 | 34,678,784 | `<17.339392 us` |

Treat equality with 25% as a miss. A Harness WIN alone does not satisfy this
campaign unless both shapes exceed 25%.

## Measured starting point

Measured on 2026-07-19 with idle B200 GPU 2, Kernel-Harness commit `7d79e5e`,
using the default candidate (the reference call):

| M | candidate | reference | HBM utilization | correctness |
|---:|---:|---:|---:|---|
| 16 | 34.216 us | 34.121 us | 12.47% | PASS, calc_diff 0 |
| 32 | 35.449 us | 35.264 us | 12.23% | PASS, calc_diff 0 |

The required latency reductions are roughly 50% and 51%. The task-local seed
must be copied from the shared Harness candidate and its SHA-256 recorded.

## Optimization strategy

Apply BitLessons `BL-20260718-deepgemm-ue8m0-prepack`,
`BL-20260718-fused-repack-single-launch`,
`BL-20260718-dont-handroll-fp8-gemm`, and
`BL-20260719-single-kernel-span-floor`.

1. Reproduce the baseline and profile it with NCU before selecting kernel work.
2. Investigate SGLang/DeepGEMM production-layout dispatch: exact per-call
   conversion of the supplied float32 power-of-two block scales into the
   packed UE8M0 layout, followed by packed DeepGEMM with
   `disable_ue8m0_cast=True`.
3. Fuse activation- and weight-scale repacking into one launch where legal.
   Measure pack, launch gap, prepacked GEMM floor, and end-to-end time
   separately; quantify the ~2 µs single-kernel cold-L2 span floor before
   investing in a custom pack rewrite.
4. Sweep justified public DeepGEMM launch controls (`compiled_dims`, PDL,
   `num_sms`, `tc_util`) as combinations, with globals saved/restored after
   every call.
5. Use CUDA C++/CuTe-DSL/Triton only where profiler evidence identifies
   recoverable pack/launch headroom. Do not hand-roll the main FP8 GEMM by
   default.

## Hard rules

- Never edit the shared Kernel-Harness tree; optimize only the task-local
  candidate and test it with `run.sh --candidate`.
- Do not re-quantize/rebuild frozen tensors, cache transformed operands across
  calls, mutate inputs, return unwritten output, manipulate timers, or exploit
  host-side work excluded by the metric.
- Every timed call must perform any required exact scale packing. Packed bytes
  must match DeepGEMM's UE8M0 layout helper.
- Candidate state must not leak DeepGEMM globals into reference timing.
- All anomaly, elementwise, and `calc_diff <= 5e-6` checks must pass before and
  after timing.
- Confirm TARGET MET through three complete authoritative idle-GPU gates,
  taking the per-shape median across gates.
- If the hard target is unreachable, preserve the best correct candidate and
  provide an evidence-backed no-go with NCU, measured floors, and attempt DAG.

## Required artifacts

- `candidate/` — seed, then best executable candidate.
- `docs/run_log.md`, `docs/results.md`, `docs/attempt_dag.md`.
- Three-gate confirmation and raw NCU/nsys evidence for major directions.
- Task-local layer-swap acceptance when the final candidate is available.

## Humanize commands

```text
/humanize:gen-plan --input .humanize/kernel-agent/draft.md \
  --output .humanize/kernel-agent/refined-plan.md --direct

/humanize:start-rlcr-loop .humanize/kernel-agent/refined-plan.md \
  --skip-quiz --claude-answer-codex --max 12 \
  --codex-model gpt-5.5:xhigh --codex-timeout 5400
```

Use the exact `--base-branch` printed by the launcher.
