# KDA-Pilot-Exp: GLM-5.2 **Prefill** `moe_up_proj_prefill` — pack+PDL dual-protocol

**Phase: PREFILL** (not decode). Layer share ~8%. Decode pack already ~1.5×.

## Target

- Math: masked grouped GEMM E=8, K=6144, N=2048, top_k=8
- Baseline/oracle: `deep_gemm.fp8_m_grouped_gemm_nt_masked` (f32 scales)
- Frozen shapes: **M ∈ {1024, 2048, 4096}**
- Hard target (dual protocol):
  - CUPTI: **≥1.10×** all shapes (stretch 1.25×)
  - CUDA Graph drop-in: **M=4096 ≥1.00×** (no regress; moe_gate pack failed this)
- **Do NOT** chase 65% MFU or decode 40% HBM

## Required strategy

BitLessons: UE8M0 prepack, fused-repack single-launch, masked N-row expansion,
PDL pack-GEMM overlap, span floor, dont-handroll FP8 GEMM, CUPTI-not-events.

1. Port `best/moe_up_proj_decode_hbm40` fused CUDA pack + PDL to prefill.
2. Validate CUPTI gate AND llm_flops Graph drop-in at M4096.
3. If Graph regresses: fix pack/PDL composition or DeepGEMM fork; do not default-swap.
4. Forbidden: hand-roll grouped FP8 GEMM; knob-only; overwrite stock DeepGEMM.

## Gate

```bash
CUDA_VISIBLE_DEVICES=$REMOTE_GPU_ID \
  "$KDA_HARNESS_ROOT"/testbench/tasks/glm52/moe_up_proj_prefill/run.sh \
  --candidate "$CLAUDE_PROJECT_DIR/candidate"
```

Also smoke Graph:
```bash
# after candidate exists under archive or worktree, wire temporarily into PREFILL_SWAPS
cd "$KDA_HARNESS_ROOT/archive/0720-Best-GLM-52/llm_flops_style"
CUDA_VISIBLE_DEVICES=$REMOTE_GPU_ID ../../../.venv/bin/python bench_prefill.py
```

## Humanize

```text
/humanize:start-rlcr-loop .humanize/kernel-agent/refined-plan.md \
  --skip-quiz --claude-answer-codex --max 10 \
  --codex-model gpt-5.5:xhigh --codex-timeout 5400
```
