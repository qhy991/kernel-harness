# KDA-Pilot-Exp Prompt: GLM-5.2 moe_down_proj_prefill — 65% MFU

Target GPU: **NVIDIA B200**. Use KDA-Pilot, Humanize planning, and RLCR through
API billing. The frozen contract is Kernel-Harness
`glm52/moe_down_proj_prefill`.

## Target

- Masked FP8 grouped GEMM: E=8, K=2048, N=6144, top_k=8
- Workload M in {1024, 2048, 4096}
- Hard target: **every shape >=65% MFU**
- Baseline: `deep_gemm.fp8_m_grouped_gemm_nt_masked`

Using the frozen 4.50 PFLOP/s B200 FP8 peak:

| M | FLOPs | 65% MFU latency ceiling |
|---:|---:|---:|
| 1024 | 206,158,430,208 | 70.481 us |
| 2048 | 412,316,860,416 | 140.963 us |
| 4096 | 824,633,720,832 | 281.926 us |

## Shared GPU

GPU 1 is shared with the older `o_proj_decode_hbm35` campaign under the user's
previously selected sharing policy. Check GPU activity before measurements and
discard any interference-contaminated result. Final TARGET MET requires three
full runs while GPU 1 has no concurrent process.

## Preserve Harness

The Harness checkout was already dirty in:

- `index_k_proj_decode/candidate.py`
- `o_proj_decode/candidate.py`
- `o_proj_prefill/candidate.py`

`moe_down_proj_prefill/candidate.py` was clean. Do not edit Harness. Copy that
seed byte-for-byte to `candidate/candidate.py`, record hashes, and optimize only
the campaign copy:

```bash
cd "$KDA_HARNESS_ROOT/testbench/tasks/glm52/moe_down_proj_prefill"
./run.sh --candidate "$CLAUDE_PROJECT_DIR/candidate/candidate.py"
```

## Live Baseline (2026-07-18)

| M | candidate us | reference us | MFU | target us | speedup needed |
|---:|---:|---:|---:|---:|---:|
| 1024 | 95.85 | 95.84 | 47.80% | 70.481 | ~1.36x |
| 2048 | 163.83 | 164.03 | 55.93% | 140.963 | ~1.16x |
| 4096 | 320.06 | 319.74 | 57.26% | 281.926 | ~1.14x |

All shapes passed with `calc_diff=0` and are compute-bound.

## Acceptance

1. Every shape passes masked-output anomaly, abs-or-rel, and
   `calc_diff <=5e-6` checks before and after timing.
2. Every shape reaches >=65% MFU and its latency ceiling.
3. Confirm with per-shape medians from three uncontended authoritative runs.
4. Harness exit 0 while any shape misses 65% is only PARTIAL WIN.
5. No-go requires NCU evidence, reasoned attempts, and the best correct
   candidate preserved.

## Rules

- Do not edit Harness contract, workload, oracle, runner, timing, thresholds,
  cost model, peaks, or dirty candidates.
- Stateless only: no cross-call caches, persistent repacking, input mutation,
  output tricks, or timing manipulation.
- Per-call lossless layout/scale conversion is allowed only with its full cost
  timed. Re-quantization is forbidden.
- Preserve `masked_m` semantics and valid-row output.
- Start with DeepGEMM compiled dimensions, recipes, tiles/clusters, SMS/TC
  utilization and PDL. Use NCU before custom CUDA/CuTe-DSL escalation.
- Investigate expert-tail imbalance, padded tile waste, CLC/persistent
  scheduling, TMA, tcgen05/TMEM occupancy, pipeline stages, and epilogue.
- Use KernelWiki `kernel-grouped-gemm` and ncu-report-skill.

## Artifacts

- `candidate/candidate.py`
- `docs/run_log.md`, `docs/results.md`
- attempt DAG/ledger, NCU reports, shared-GPU idle checks

## Humanize

```text
/humanize:gen-plan --input .humanize/kernel-agent/draft.md \
  --output .humanize/kernel-agent/refined-plan.md --direct
/humanize:start-rlcr-loop .humanize/kernel-agent/refined-plan.md \
  --skip-quiz --claude-answer-codex --max 12 \
  --codex-model gpt-5.5:xhigh --codex-timeout 5400
```
