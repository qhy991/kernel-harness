# KDA-Pilot-Exp: GLM-5.2 **Prefill** `dsa_prefill_attn` — drop-in ≥1.15×

**Phase: PREFILL** (not decode). Layer share ~27–47% — largest Prefill lever.

## Target

- Math: BF16 sparse MLA `q[M,64,576]` attends top-2048 of `kv[65536,1,576]` → `out[M,64,512]`
- Baseline/oracle: `sgl_kernel.flash_mla.flash_mla_sparse_fwd`
- Frozen shapes: **M ∈ {1024, 2048, 4096}**, S=65536
- Hard target: **min speedup ≥1.15×** on every shape (CUPTI cold-L2); stretch ≥1.30×
- Also: llm_flops CUDA Graph drop-in must not regress vs stock
- **Do NOT** reuse decode **>40% HBM** (already NO-GO for gather floor)

## Required strategy

BitLessons: `BL-20260719-bf16-partial-split-fails-elementwise`,
`BL-20260716-mla-occupancy-wall`, `BL-20260719-single-kernel-span-floor`,
`BL-20260716-retarget-overwrites-solution`.

1. Copy/hash seed; reproduce idle-GPU baseline.
2. Measure single-kernel span floor; NCU stock FlashMLA (indexed gather, occupancy, tcgen05/TMEM, softmax, epilogue).
3. Source path (preferred when floor leaves headroom):
   - Isolated **FlashMLA / sgl-kernel** fork loaded only by candidate; or
   - Task-local **CUDA C++ / CuTe-DSL** sparse MLA (single launch, FP32 reduce in-kernel)
4. Forbidden: Python multi-stream BF16 partial+LSE merge; pure Triton sparse MLA; DeepGEMM/FlashInfer as primary path; overwrite Harness `.venv`.
5. One mechanism per attempt; three idle-GPU gates for TARGET MET; else reviewed no-go.

## Gate

```bash
cd "$KDA_HARNESS_ROOT"
CUDA_VISIBLE_DEVICES=$REMOTE_GPU_ID \
  testbench/tasks/glm52/dsa_prefill_attn/run.sh --candidate "$CLAUDE_PROJECT_DIR/candidate"
```

## Humanize

```text
/humanize:start-rlcr-loop .humanize/kernel-agent/refined-plan.md \
  --skip-quiz --claude-answer-codex --max 12 \
  --codex-model gpt-5.5:xhigh --codex-timeout 5400
```
