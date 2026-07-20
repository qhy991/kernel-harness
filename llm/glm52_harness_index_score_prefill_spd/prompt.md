# KDA-Pilot-Exp: GLM-5.2 **Prefill** `index_score_prefill` — drop-in ≥1.10×

**Phase: PREFILL** (not decode). Layer share ~20–28%.

## Target

- Math: indexer logits `[M,65536] = Σ_h weights[M,h] * (q[M,h,128] · k[65536,128])`, h=32
- Baseline/oracle: **`deep_gemm.fp8_mqa_logits`** (dense; **NOT** `fp8_paged_mqa_logits`)
- Frozen shapes: **M ∈ {1024, 2048, 4096}**
- Hard target: **min speedup ≥1.10×** all shapes (CUPTI); stretch ≥1.25×; Graph drop-in no regress
- **Do NOT** reuse decode **≥82% HBM** (paged path physical NO-GO)

## Required strategy

BitLessons: `BL-20260719-single-kernel-span-floor`, `BL-20260718-latency-util-equivalence`.

1. Reproduce baseline; measure span floor.
2. NCU dense `fp8_mqa_logits` (TMA/pipeline/split-K/scheduling).
3. Source path: isolated **DeepGEMM-GLM52** fork edits to dense MQA logits, and/or task-local CUDA/CuTe same ABI.
4. Forbidden: UE8M0 prepack/fused-repack (wrong path); hand-roll FP8 GEMM; treating this as paged MQA; overwrite stock DeepGEMM in Harness `.venv`.
5. Three idle-GPU gates or reviewed no-go.

## Gate

```bash
CUDA_VISIBLE_DEVICES=$REMOTE_GPU_ID \
  "$KDA_HARNESS_ROOT"/testbench/tasks/glm52/index_score_prefill/run.sh \
  --candidate "$CLAUDE_PROJECT_DIR/candidate"
```

## Humanize

```text
/humanize:start-rlcr-loop .humanize/kernel-agent/refined-plan.md \
  --skip-quiz --claude-answer-codex --max 12 \
  --codex-model gpt-5.5:xhigh --codex-timeout 5400
```
