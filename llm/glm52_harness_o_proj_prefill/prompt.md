# KDA-Pilot-Exp Prompt: GLM-5.2 o_proj_prefill (Kernel-Harness)

Target GPU: **NVIDIA B200** (one idle GPU). Campaign style: KDA-Pilot launcher +
Humanize/RLCR. Code and authoritative correctness/timing protocol:
**Kernel-Harness**.

## Optimization Target

- Model: `zai-org/GLM-5.2-FP8` (harness slug `glm52`)
- Op: Attention O Projection, **prefill**
- Math: `out[M,6144] = x_fp8[M,16384] @ w_fp8[6144,16384].T`
- Backend / oracle: DeepGEMM `fp8_gemm_nt` with float32 block scales
- Candidate file to edit:
  `Kernel-Harness/testbench/tasks/glm52/o_proj_prefill/candidate.py`
- Frozen shapes: M in {1024, 2048, 4096}
- Deployment metadata: B200 DP1/TP1/EP32

Resolve the harness root as `$KDA_HARNESS_ROOT` (default
`/home/qinhaiyan/Kernel-Harness`).

## User Target

The hard campaign targets are the latency and FP8 roofline-utilization columns.
The speedup column is the intended approximate gain against the nominated
baseline; always report the speedup against the live same-run reference too.

| M | target FP8 utilization | target latency | approximate target speedup |
|---:|---:|---:|---:|
| 1024 | >=70% | <=65.4 us | ~1.38x |
| 2048 | >=75% | <=122.2 us | ~1.17x |
| 4096 | >=80% | <=229.1 us | ~1.20x |

The 2026-07-18 live starting baseline on idle B200 GPU 0 was 90.54 / 141.94 /
271.35 us, so the same-run speedups implied by the hard latency targets are
approximately 1.38x / 1.16x / 1.18x. Do not hide this denominator difference.

## Success / Failure Criteria

1. Correctness must pass on all three frozen shapes using the task's full
   anomaly-position, elementwise abs-or-rel, and `calc_diff <= 5e-6` checks,
   including the post-timing recheck.
2. The authoritative harness command is:
   ```bash
   cd "$KDA_HARNESS_ROOT/testbench/tasks/glm52/o_proj_prefill"
   CUDA_VISIBLE_DEVICES="$REMOTE_GPU_ID" ./run.sh
   ```
3. Harness exit 0 is necessary but not sufficient for this campaign: final
   promotion requires all three per-shape latency and utilization targets above.
4. Measure with the frozen CUPTI cold-L2 protocol (`warmup=3`, `repeat=10`,
   `iterations=30`). `--repeat 1` is only a probe.
5. End in one of:
   - **TARGET MET**: all three hard targets, all correctness checks, no regression.
   - **PARTIAL WIN**: harness exit 0 but one or more hard targets missed.
   - **EVIDENCE-BACKED NO-GO**: target missed after reasoned attempts, with NCU
     evidence and a named compute/pipeline bound.

## Hard Rules

1. Do not edit `workload.jsonl`, `task.json`, `problem.json`,
   `testbench/harness/glm52_ops.py`, the runner, timing code, peaks, or thresholds.
2. Do not re-quantize, rebuild, alias, or mutate frozen inputs. The same input
   dictionary must feed candidate and reference.
3. Do not claim a wrapper or host-dispatch win: the metric is CUPTI device time.
4. The current workload is **compute-bound**, unlike the prior small-M decode
   campaign. Start from FP8 tensor-core utilization, instruction issue,
   pipeline stalls, tile shape, waves/tail, TMA/TMEM, register pressure, and
   epilogue cost.
5. First test low-risk DeepGEMM specialization/knobs (`compiled_dims`, shape-wise
   dispatch, `num_sms`, PDL/tc-util where supported). The requested targets are
   aggressive, so a custom CUDA/CuTe-DSL kernel is allowed if evidence shows
   existing knobs cannot close the gap.
6. A candidate may fall back to the reference on an unprofitable shape, but that
   only earns a Harness partial win; it cannot satisfy the all-shape user target.
7. Use KernelWiki and `ncu-report-skill`; record every rejected direction and do
   not fabricate benchmark or profiler evidence.
8. Do not start SGLang serving or multi-GPU e2e during this standalone campaign.

## Required Workflow

1. Verify and pin one idle B200 GPU.
2. Re-run the full baseline and record live p10/median/p90 and roofline metrics.
3. Generate the Humanize plan, then start one RLCR loop.
4. For each candidate: fast one-shape probe -> all-shape correctness -> full
   authoritative gate when promising.
5. Use NCU after the first low-risk sweep or whenever the measured bottleneck
   changes; make subsequent edits evidence-driven.
6. Write `docs/run_log.md`, `docs/results.md`, candidate DAG/attempt ledger, and
   vendor the exact final executable candidate into this task repository.

## Humanize Command Order

```text
/humanize:gen-plan --input .humanize/kernel-agent/draft.md \
  --output .humanize/kernel-agent/refined-plan.md --direct

/humanize:start-rlcr-loop .humanize/kernel-agent/refined-plan.md \
  --skip-quiz --claude-answer-codex --max 12 \
  --codex-model gpt-5.5:xhigh --codex-timeout 5400
```

Use the exact `--base-branch` printed by the launcher.

## Quick Commands

```bash
cd "$KDA_HARNESS_ROOT/testbench/tasks/glm52/o_proj_prefill"
./run.sh --describe
./run.sh --M 1024
./run.sh
./run.sh --candidate /path/to/candidate.py
```

