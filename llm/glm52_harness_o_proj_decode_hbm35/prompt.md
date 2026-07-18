# KDA-Pilot-Exp Prompt: GLM-5.2 o_proj_decode — 35% HBM

Target GPU: **NVIDIA B200** (one idle GPU, pinned independently from concurrent
campaigns). Use the KDA-Pilot launcher + Humanize/RLCR workflow and the current
Kernel-Harness task contract.

## Optimization Target

- Model: `zai-org/GLM-5.2-FP8`
- Op: Attention O Projection, decode
- Math: `out[M,6144] = x_fp8[M,16384] @ w_fp8[6144,16384].T`
- Frozen shapes: M in {16, 32}
- Oracle: `glm52_ops.reference('o_proj','decode',inputs)`,
  DeepGEMM `fp8_gemm_nt` with float32 block scales
- Hard target: **>=35% of B200 HBM peak on both shapes**
- B200 HBM denominator: 8.0 TB/s, as frozen by Kernel-Harness

With the frozen byte model this corresponds approximately to:

| M | bytes_hbm | maximum latency for 35% HBM |
|---:|---:|---:|
| 16 | 101,154,816 | 36.13 us |
| 32 | 101,621,760 | 36.29 us |

## Preserve Current Harness Modifications

The shared Kernel-Harness checkout is deliberately dirty. At campaign start:

- `testbench/tasks/glm52/o_proj_decode/candidate.py` is an existing uncommitted
  Triton split-K candidate and must be treated as the starting seed.
- `testbench/tasks/glm52/index_k_proj_decode/candidate.py` is an unrelated
  uncommitted modification and must never be touched.

Do **not** edit either shared Harness file. First copy the current
`o_proj_decode/candidate.py` byte-for-byte into this campaign worktree at
`candidate/candidate.py`, record both SHA-256 values, and optimize only that
task-local copy. Evaluate it with:

```bash
cd "$KDA_HARNESS_ROOT/testbench/tasks/glm52/o_proj_decode"
./run.sh --candidate \
  "$CLAUDE_PROJECT_DIR/candidate/candidate.py"
```

This makes the campaign reproducible without overwriting the user's current
Harness work.

## Live Starting Point (2026-07-18)

On idle B200 GPU 1, current modified Harness candidate:

| M | candidate us | reference us | HBM utilization | verdict |
|---:|---:|---:|---:|---|
| 16 | 45.47 | 51.80 | 27.81% | WIN |
| 32 | 52.82 | 53.00 | 24.05% | neutral/reference fallback |

Both shapes passed correctness. Harness exit was 0, but the 35% HBM campaign
target is not met.

## Acceptance

1. All frozen shapes pass anomaly-position, elementwise abs-or-rel, and
   `calc_diff <= 5e-6` checks before and after timing.
2. Both M=16 and M=32 achieve >=35% HBM (equivalently the latency ceilings
   above) under the authoritative default protocol: warmup=3, repeat=10,
   iterations=30, CUPTI cold-L2 device time.
3. Confirm TARGET MET with three full `run.sh --candidate ...` invocations; use
   the per-shape median across those three authoritative runs.
4. A Harness exit 0 with only one shape improved remains **PARTIAL WIN**.
5. If the target cannot be reached, terminate with an evidence-backed no-go:
   best correct candidate, NCU bottleneck, rejected-attempt ledger, and named
   bandwidth/occupancy/latency floor.

## Hard Rules

- Do not modify the Harness task, workload, runner, cost model, peaks, oracle,
  timing protocol, or any pre-existing dirty file.
- Do not re-quantize, cache transformed operands, mutate inputs, alias output,
  or exploit host/wrapper timing.
- The candidate must be stateless and compute from the supplied frozen inputs.
- Per-shape dispatch is allowed, but reference fallback cannot satisfy 35% HBM.
- Start from the existing Triton seed, prior `compiled_dims` result, and
  DeepGEMM knobs; use NCU to decide whether custom CUDA/CuTe-DSL, split-K,
  persistent scheduling, wider tiles, or launch/occupancy changes are justified.
- Read KernelWiki and `ncu-report-skill`; do not fabricate evidence.

## Required Artifacts

- `candidate/candidate.py` — initial seed, then best executable candidate
- `docs/run_log.md` — environment, GPU id, dirty-tree baseline, commands
- `docs/results.md` — all attempts, correctness, latency, HBM%, verdict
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
