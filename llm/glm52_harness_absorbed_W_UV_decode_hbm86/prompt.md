# KDA-Pilot-Exp: GLM-5.2 absorbed_W_UV_decode — strictly >86% HBM

Run a fresh KDA-Pilot + Humanize RLCR campaign on one idle NVIDIA B200 using
the frozen Kernel-Harness `glm52/absorbed_W_UV_decode` contract and API billing.

## Target

- Math: `out[64,M,256] = A_fp8[64,M,512] @ B_fp8[64,512,256]`.
- Scales: per-tensor float32; baseline is `sgl_kernel.bmm_fp8`.
- Frozen shapes: M in {16, 32}.
- Hard target: **strictly greater than 86% of B200 HBM peak on both shapes**.
- Stretch target: at least 90% HBM on both shapes.
- B200 HBM denominator: 8.0 TB/s.

| M | bytes_hbm | strict 86% latency ceiling | 90% stretch ceiling |
|---:|---:|---:|---:|
| 16 | 9,437,184 | `<1.371683721 us` | `<1.310720000 us` |
| 32 | 10,485,760 | `<1.524093023 us` | `<1.456355556 us` |

Equality with 86% is a miss. A normal Harness WIN is insufficient unless both
shapes exceed 86%.

## Measured baseline

Measured 2026-07-19 on idle B200 GPU 2, Kernel-Harness commit `7d79e5e`:

| M | candidate | reference | HBM utilization | correctness |
|---:|---:|---:|---:|---|
| 16 | 5.408 us | 5.408 us | 21.81% | PASS, calc_diff 0 |
| 32 | 5.728 us | 5.728 us | 22.88% | PASS, calc_diff 0 |

Seed SHA-256:
`d4fccc4ae38c1a942c8fbd1fb0c291b88e5ce2b2387879c433f0ebbcb1619a6c`.

The hard target needs about 3.8–3.9x lower latency. Both target ceilings are
below the approximately 2 us single-kernel CUPTI cold-L2 floor observed in
prior B200 campaigns, so a rigorously measured physical no-go is a likely,
acceptable outcome—not a failure of the campaign.

## Required strategy

Apply `BL-20260719-single-kernel-span-floor`.

1. Copy/hash the complete task-local seed and reproduce the baseline on the
   selected idle GPU.
2. Measure same-protocol empty/trivial kernel duration and the shortest legal
   single-kernel span. Compare the floor directly with both 86% ceilings before
   broad implementation search.
3. NCU/nsys-profile `sgl_kernel.bmm_fp8`: identify actual backend/kernel
   (today: FlashInfer/cuBLASLt via `sgl-kernel/csrc/gemm/bmm_fp8.cu`), launch
   floor, 64-batch scheduling, waves/SM, DRAM/TMA traffic, tensor-core
   utilization, tails and epilogue.
4. If the floor leaves legal headroom, pursue **source-level** optimization as a
   first-class path (not only candidate wrappers / launch knobs):
   - Task-local native SM100 BMM in `candidate/` (CUDA C++ / CuTe-DSL /
     CUTLASS / FlashInfer template configs), including swap-AB for M<=64,
     persistent scheduling across 64 heads, and shape-specialized tiles.
   - Optional isolated fork of the backend that implements `bmm_fp8`
     (`sglang/sgl-kernel` and/or FlashInfer GEMM), loaded only by the
     candidate; never overwrite Kernel-Harness `.venv` stock `sgl_kernel`.
   - One mechanism per attempt; rebuild/reload after each source change;
     keep attempt DAG and rollback commits.
5. Use KernelWiki prior art as mechanism hints:
   `sources/prs/vllm/PR-27284.md`, `PR-19566.md`,
   `sources/prs/sglang/PR-3056.md`, and
   `sources/prs/flashinfer/PR-1397.md`.
6. Keep an attempt DAG and preserve the fastest correct candidate.

## Hard rules

- Never edit shared Kernel-Harness; optimize task-local candidate files and/or
  an isolated backend fork, then test with `run.sh --candidate`.
- Source edits are allowed and expected when NCU names recoverable BMM
  headroom. Stock reference must remain the frozen Harness `sgl_kernel.bmm_fp8`.
- Do not alter shapes, byte model, peak, oracle, scales, output dtype, timing
  protocol or correctness tolerance.
- No input mutation, cached transformed inputs/results, timer manipulation,
  precomputed outputs, host-timing exploits, or fallback as target proof.
- Candidate computes every call from supplied FP8 inputs and both scales.
- TARGET MET requires three complete authoritative idle-GPU gates and the
  per-shape median across gates.
- If 86% is physically unreachable, finish with a measured floor decomposition,
  NCU evidence, best correct candidate, attempt DAG, and independently reviewed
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
