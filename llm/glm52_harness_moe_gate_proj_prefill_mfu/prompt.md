# KDA-Pilot-Exp Prompt: GLM-5.2 moe_gate_proj_prefill — MFU Targets

Target GPU: **NVIDIA B200**. Use KDA-Pilot launchers, Humanize planning, and the
RLCR implementation/review loop through API billing. The correctness and timing
contract is the current Kernel-Harness `glm52/moe_gate_proj_prefill` task.

## Optimization Target

- Operator: GLM-5.2 MoE Gate Projection, prefill
- Math: masked FP8 grouped GEMM over E=8 experts, K=6144, N=2048, top_k=8
- Workload: M in {1024, 2048, 4096}
- Baseline: `deep_gemm.fp8_m_grouped_gemm_nt_masked`
- Hard targets:
  - every shape: **>=60% MFU**
  - M=2048 and M=4096: **>=67% MFU**

With the frozen 4.50 PFLOP/s B200 FP8 peak and Harness FLOP counts, the exact
latency ceilings are:

| M | required MFU | max latency |
|---:|---:|---:|
| 1024 | 60% | 76.355 us |
| 2048 | 67% | 136.755 us |
| 4096 | 67% | 273.510 us |

## Preserve Current Harness State

The shared Kernel-Harness checkout is dirty before this campaign:

- `testbench/tasks/glm52/index_k_proj_decode/candidate.py` — pre-existing
- `testbench/tasks/glm52/o_proj_decode/candidate.py` — pre-existing
- `testbench/tasks/glm52/o_proj_prefill/candidate.py` — pre-existing
- `testbench/tasks/glm52/moe_gate_proj_prefill/candidate.py` — clean default
  reference candidate at campaign start

Do not modify the shared Harness tree. Copy the clean task candidate
byte-for-byte into this campaign worktree as `candidate/candidate.py`, record
both hashes, then optimize only the task-local copy. Evaluate with:

```bash
cd "$KDA_HARNESS_ROOT/testbench/tasks/glm52/moe_gate_proj_prefill"
./run.sh --candidate "$CLAUDE_PROJECT_DIR/candidate/candidate.py"
```

## Live Baseline (2026-07-18)

Idle B200 GPU 3:

| M | candidate us | reference us | MFU | target | required speedup |
|---:|---:|---:|---:|---:|---:|
| 1024 | 98.52 | 98.45 | 46.50% | 60% | ~1.29x |
| 2048 | 159.64 | 159.66 | 57.39% | 67% | ~1.17x |
| 4096 | 295.58 | 295.50 | 62.00% | 67% | ~1.08x |

All shapes are compute-bound under the frozen roofline. Correctness passed with
`calc_diff=0`.

## Acceptance Criteria

1. Every shape passes masked-output anomaly-position, elementwise abs-or-rel,
   and `calc_diff <= 5e-6` checks before and after timing.
2. Every shape reaches >=60% MFU.
3. M=2048 and M=4096 each reach >=67% MFU.
4. Confirm TARGET MET using three full authoritative gate runs and the
   per-shape median across those runs.
5. Harness exit 0 is necessary but insufficient: fallback/neutral shapes that
   miss the MFU thresholds yield only PARTIAL WIN.
6. Evidence-backed no-go is acceptable only after reasoned attempts, NCU
   evidence, a named bound, and preservation of the best correct candidate.

## Hard Rules

- Do not edit Harness task/workload/problem files, runner, oracle, timing,
  correctness thresholds, FLOP model, peaks, or pre-existing dirty candidates.
- Candidate must be stateless. No cross-call caching, persistent repacked
  operands, input mutation, aliasing, lazy outputs, or timer manipulation.
- Per-call lossless scale/layout conversion may be explored only if its complete
  device cost is included in timing. Re-quantization is forbidden.
- Preserve `masked_m` semantics and do not compute/return invalid expert rows as
  a correctness or timing shortcut.
- Start with DeepGEMM grouped-GEMM specialization, compile dimensions, tile and
  cluster choices. Use NCU before escalating to custom CUDA/CuTe-DSL.
- Investigate expert-tail imbalance, masked tile waste, dynamic/CLC tile
  scheduling, persistent scheduling, TMA efficiency, tcgen05/TMEM utilization,
  pipeline stages, and epilogue stores.
- Shape-specific dispatch is allowed only when based on real tensor shape or
  `expected_m`, with a correct executable path for every workload.
- Use KernelWiki `kernel-grouped-gemm` and ncu-report-skill. Treat unsupported
  performance claims as hypotheses, not evidence.

## Required Artifacts

- `candidate/candidate.py` — byte-identical seed, then best executable candidate
- `docs/run_log.md` — environment, pinned GPU, dirty-tree baseline, commands
- `docs/results.md` — per-shape latency/MFU/correctness and final verdict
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
