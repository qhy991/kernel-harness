# KDA-Pilot-Exp Prompt: GLM-5.2 index_k_prefill — 70% HBM

Target GPU: **NVIDIA B200**. Use KDA-Pilot launchers, Humanize planning, and the
RLCR implementation/review loop through API billing. The correctness and timing
contract is the current Kernel-Harness `glm52/index_k_prefill` task.

## Optimization Target

- Operator: GLM-5.2 Indexer K Projection, prefill
- Math: `out[65536,128] = x_fp8[65536,6144] @ w_fp8[128,6144].T`
- FP8 inputs with float32 1x128 / 128x128 block scales; BF16 output
- Frozen workload labels: M in {1024, 2048, 4096}
- Hard target: **>=70% B200 HBM bandwidth utilization on every workload**
- Harness HBM peak: 8.0 TB/s

Important: prefill rows are fixed at S=65536, not M. All three workload labels
build the same GEMM and have the same tensor shapes and cost model. Do not fake
shape specialization or cache work across labels.

The frozen HBM byte model is 432,799,936 bytes. Therefore 70% HBM corresponds
to a latency ceiling of:

```text
432,799,936 / (0.70 * 8e12) = 77.29 us
```

## Preserve Current Harness State

The shared Kernel-Harness checkout is dirty before this campaign:

- `testbench/tasks/glm52/index_k_proj_decode/candidate.py` — pre-existing
  unrelated decode modification
- `testbench/tasks/glm52/o_proj_decode/candidate.py` — pre-existing unrelated
  decode modification
- `testbench/tasks/glm52/index_k_prefill/candidate.py` — clean default reference
  candidate at campaign start

Do not modify the shared Harness tree. Copy the clean prefill candidate
byte-for-byte into this campaign worktree as `candidate/candidate.py`, record
both hashes, then optimize only the task-local copy. Evaluate with:

```bash
cd "$KDA_HARNESS_ROOT/testbench/tasks/glm52/index_k_prefill"
./run.sh --candidate "$CLAUDE_PROJECT_DIR/candidate/candidate.py"
```

## Live Baseline (2026-07-18)

Idle B200 GPU 2, default candidate/reference:

| workload label | candidate us | reference us | HBM utilization | correctness |
|---|---:|---:|---:|---|
| M=1024 | 99.86 | 99.90 | 54.17% | PASS |
| M=2048 | 100.35 | 99.95 | 53.91% | PASS |
| M=4096 | 100.06 | 100.13 | 54.07% | PASS |

The small apparent differences are measurement noise: all three are the same
physical GEMM. Reaching 77.29 us requires roughly a 22.7% latency reduction, or
about 1.29x versus the live reference.

## Acceptance Criteria

1. All workload labels pass anomaly-position, elementwise abs-or-rel, and
   `calc_diff <= 5e-6` checks before and after timing.
2. Every label achieves >=70% HBM and <=77.29 us under CUPTI cold-L2 timing.
3. Confirm TARGET MET with three full authoritative gate runs; use the
   per-label median across those runs.
4. Harness exit 0 is necessary but insufficient: one win with fallback/neutral
   labels is only PARTIAL WIN.
5. Evidence-backed no-go is an acceptable terminal state only after reasoned
   attempts, NCU evidence, a named bound, and preservation of the best correct
   candidate.

## Hard Rules

- Do not edit Harness workload/task/problem files, runner, oracle, timing,
  thresholds, byte model, peaks, or any pre-existing dirty candidate.
- Candidate must be stateless. No cross-call caching, persistent transformed
  operands, input mutation, aliasing, lazy outputs, or timer manipulation.
- Per-call lossless repacking of the small float32 scale sidebands may be
  considered if the plan records it explicitly; re-quantization is forbidden.
- Since all labels are the same GEMM, optimization must improve the real
  S=65536,N=128,K=6144 kernel, not dispatch on the nominal M label.
- Begin with DeepGEMM shape specialization/knobs and prior production-path
  evidence; use NCU before escalating to a custom Triton/CUDA/CuTe-DSL kernel.
- Treat this as memory-bound first: optimize global traffic, scale handling,
  TMA/load efficiency, CTA tile geometry, occupancy, and epilogue stores.
- Use KernelWiki and ncu-report-skill. Do not fabricate evidence.

## Required Artifacts

- `candidate/candidate.py` — byte-identical seed, then best executable candidate
- `docs/run_log.md` — environment, pinned GPU, dirty-tree baseline, commands
- `docs/results.md` — latency, HBM%, correctness, attempts, final verdict
- candidate DAG/attempt ledger and NCU reports for major directions

## Humanize Commands

```text
/humanize:gen-plan --input .humanize/kernel-agent/draft.md \
  --output .humanize/kernel-agent/refined-plan.md --direct

/humanize:start-rlcr-loop .humanize/kernel-agent/refined-plan.md \
  --skip-quiz --claude-answer-codex --max 12 \
  --codex-model gpt-5.5:xhigh --codex-timeout 5400
```

Use the exact `--base-branch` printed by the launcher.
