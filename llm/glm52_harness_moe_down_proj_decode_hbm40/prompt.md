# KDA-Pilot-Exp Prompt: GLM-5.2 moe_down_proj_decode — 40% HBM

Target GPU: **NVIDIA B200**. Use KDA-Pilot launchers, Humanize planning, and the
RLCR loop through API billing. The frozen contract is Kernel-Harness task
`glm52/moe_down_proj_decode`.

## Optimization Target

- Operator: GLM-5.2 MoE Down Projection, decode
- Math: masked FP8 grouped GEMM, E=8, K=2048, N=6144, top_k=8
- Workload: M in {16, 32}
- Baseline: `deep_gemm.fp8_m_grouped_gemm_nt_masked`
- Hard target: **>=40% HBM bandwidth utilization on every shape**

Using the frozen 8.0 TB/s peak and byte model:

| M | HBM bytes | 40% HBM latency ceiling |
|---:|---:|---:|
| 16 | 102,531,072 | 32.041 us |
| 32 | 104,374,272 | 32.617 us |

## Shared-GPU Scheduling

GPU 0 is shared with the older `o_proj_prefill` campaign at the user's explicit
request. It was idle immediately before the live baseline. Exploration runs may
use GPU 0 only after checking that no other GPU process is active. Any run with
concurrent activity is invalid evidence and must be discarded. Final TARGET MET
confirmation requires three full runs while GPU 0 is exclusively idle.

## Preserve Current Harness State

The shared Kernel-Harness checkout is dirty before this campaign:

- `index_k_proj_decode/candidate.py` — pre-existing
- `o_proj_decode/candidate.py` — pre-existing
- `o_proj_prefill/candidate.py` — pre-existing
- `moe_down_proj_decode/candidate.py` — clean default candidate

Do not modify Harness. Copy the clean task candidate byte-for-byte to
`candidate/candidate.py`, record both hashes, and optimize only that copy:

```bash
cd "$KDA_HARNESS_ROOT/testbench/tasks/glm52/moe_down_proj_decode"
./run.sh --candidate "$CLAUDE_PROJECT_DIR/candidate/candidate.py"
```

## Live Baseline (2026-07-18)

| M | candidate us | reference us | HBM | target us | required speedup |
|---:|---:|---:|---:|---:|---:|
| 16 | 46.98 | 46.94 | 27.28% | 32.041 | ~1.47x |
| 32 | 47.11 | 47.10 | 27.69% | 32.617 | ~1.44x |

Both shapes passed correctness with `calc_diff=0` and are memory-bound.

## Acceptance Criteria

1. Both shapes pass masked-output anomaly, abs-or-rel, and
   `calc_diff <= 5e-6` checks before and after timing.
2. Both shapes achieve >=40% HBM and their corresponding latency ceilings.
3. Confirm TARGET MET with three full, interference-free authoritative gates,
   taking the per-shape median across runs.
4. Harness exit 0 without both 40% thresholds is only PARTIAL WIN.
5. Evidence-backed no-go is acceptable only after NCU-grounded attempts and
   preservation of the best correct candidate.

## Hard Rules

- Do not edit Harness contracts, workload, oracle, runner, timing, thresholds,
  byte model, peaks, or any dirty candidate.
- Candidate must be stateless. No cross-call caching, persistent repacked
  weights/scales, input mutation, aliasing, lazy output, or timer manipulation.
- Per-call lossless scale/layout repacking may be tested only with all device
  work included in timing. Re-quantization is forbidden.
- Preserve `masked_m`; do not exploit invalid/padded output rows.
- Start with DeepGEMM specialization and stateless production-path evidence.
  Use NCU before custom Triton/CUDA/CuTe-DSL escalation.
- Investigate launch/scale-transform overhead, masked tile waste, expert tails,
  small-M occupancy, tile/cluster geometry, TMA traffic, and epilogue stores.
- Use KernelWiki `kernel-grouped-gemm` and ncu-report-skill.

## Required Artifacts

- executable `candidate/candidate.py`
- `docs/run_log.md`, `docs/results.md`
- attempt DAG/ledger and NCU evidence
- explicit shared-GPU interference checks

## Humanize Commands

```text
/humanize:gen-plan --input .humanize/kernel-agent/draft.md \
  --output .humanize/kernel-agent/refined-plan.md --direct

/humanize:start-rlcr-loop .humanize/kernel-agent/refined-plan.md \
  --skip-quiz --claude-answer-codex --max 12 \
  --codex-model gpt-5.5:xhigh --codex-timeout 5400
```
