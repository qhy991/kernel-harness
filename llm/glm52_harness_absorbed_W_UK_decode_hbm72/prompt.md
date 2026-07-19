# KDA-Pilot-Exp: GLM-5.2 absorbed_W_UK_decode — strictly >72% HBM

Run a fresh KDA-Pilot + Humanize RLCR campaign on one idle NVIDIA B200 using
the frozen Kernel-Harness `glm52/absorbed_W_UK_decode` contract.

## Target

- Math: `out[64,M,512] = A_fp8[64,M,192] @ B_fp8[64,192,512]`.
- Scales: per-tensor float32; baseline is `sgl_kernel.bmm_fp8`.
- Frozen shapes: M in {16, 32}.
- Hard target: **strictly greater than 72% of B200 HBM peak on both shapes**.
- Stretch target: at least 75% HBM on both shapes.
- B200 HBM denominator: 8.0 TB/s.

| M | bytes_hbm | strict 72% latency ceiling |
|---:|---:|---:|
| 16 | 7,536,640 | `<1.308444444 us` |
| 32 | 8,781,824 | `<1.524622222 us` |

Equality with 72% is a miss. A normal Harness WIN is insufficient unless both
shapes exceed 72%.

## Measured baseline

Measured 2026-07-19 on idle B200 GPU 3, Kernel-Harness commit `7d79e5e`:

| M | candidate | reference | HBM utilization | correctness |
|---:|---:|---:|---:|---|
| 16 | 4.936 us | 4.936 us | 19.09% | PASS, calc_diff 0 |
| 32 | 5.168 us | 5.160 us | 21.24% | PASS, calc_diff 0 |

The hard target requires about 3.4–3.8x lower latency. Its ceilings are below
the approximately 2 us single-kernel floor seen in prior B200 CUPTI cold-L2
campaigns, so this campaign must test that physical bound before broad search.

## Required strategy

Apply `BL-20260719-single-kernel-span-floor` and any additional BitLessons
selected for this FP8 BMM.

1. Copy and hash the complete task-local seed; reproduce three idle-GPU gates.
2. Measure same-protocol trivial/no-op kernel duration and the best possible
   single-kernel span. If the measured floor exceeds a target ceiling, use it
   as the primary no-go bound rather than claiming target feasibility.
3. Profile `sgl_kernel.bmm_fp8` with NCU/nsys: identify backend, kernel count,
   launch floor, waves/SM, TMA/DRAM traffic, tensor-core utilization, tail and
   epilogue cost.
4. If the floor leaves legal headroom, evaluate native SM100 BMM directions:
   CUTLASS/FlashInfer configurations, swap-AB for M<=64, persistent scheduling
   across 64 heads, CuTe-DSL, and shape-specialized tiles.
5. Compare against relevant KernelWiki evidence:
   `sources/prs/vllm/PR-27284.md` (SM100 FP8 swap-AB for M<=64),
   `sources/prs/vllm/PR-19566.md` (SM100 FP8 CUTLASS tuning), and
   `sources/prs/sglang/PR-3056.md` (native FP8 BMM integration).

## Hard rules

- Never edit the shared Kernel-Harness tree; optimize only task-local files and
  test through `run.sh --candidate`.
- Do not change shapes, bytes model, peaks, oracle, scales, inputs, output
  dtype, timing protocol, or correctness tolerance.
- No input mutation, cached transformed operands/results, host-timing exploits,
  timer manipulation, reference fallback as target proof, or precomputed output.
- The candidate must compute every call from supplied inputs and both scales.
- Confirm TARGET MET with three complete authoritative idle-GPU runs and the
  per-shape median across runs.
- If 72% is physically unreachable, finish with measured floor decomposition,
  best correct candidate, attempt DAG, NCU evidence, and independently reviewed
  evidence-backed no-go.

## Required artifacts

- `candidate/` — seed, then best executable candidate.
- `docs/run_log.md`, `docs/results.md`, `docs/attempt_dag.md`.
- Raw NCU/nsys reports, single-kernel floor evidence, three-gate confirmation,
  and task-local layer-swap acceptance.

## Humanize commands

```text
/humanize:gen-plan --input .humanize/kernel-agent/draft.md \
  --output .humanize/kernel-agent/refined-plan.md --direct

/humanize:start-rlcr-loop .humanize/kernel-agent/refined-plan.md \
  --skip-quiz --claude-answer-codex --max 12 \
  --codex-model gpt-5.5:xhigh --codex-timeout 5400
```

Use the exact `--base-branch` printed by the launcher.
