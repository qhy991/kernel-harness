# GLM-5.2 index_k_proj_decode — Phase 2 Prompt

Target: **NVIDIA B200**, DP1/TP1/EP32, task `glm52/index_k_proj_decode`.

Phase 1 is **complete with WIN**: independent Triton FP8 block-scaled GEMM,
split-K16 fp16 fused reduction, ~**1.13–1.20×** on M∈{16,32}.

## Phase 2 objective

**Raise conservative WIN margin** on both decode shapes (target ≥1.25× min across
shapes) while keeping correctness and independence. Explore headroom toward 1.3×+.

## Starting point

- Solution: `testbench/tasks/glm52/index_k_proj_decode/solution.py`
- Phase-1 plan: `kda/docs/plan.md`
- Evidence: `kda/benchmark.csv`, `kda/candidates.jsonl`

## Ranked directions (≤5 iterations each)

1. **Split-K / reduction tuning**: split_k, fp16 vs fp32 accum, fused epilogue variants.
2. **Tile autotune**: BLOCK_M/N, `num_warps`, `num_stages` under cold-L2 gate.
3. **Scale-load efficiency**: UE8M0 decode path, vectorized scale broadcast.
4. **CuTe/CUTLASS tcgen05** (stretch) if Triton plateaus on tiny M.
5. **NCU-guided roofline**: confirm compute vs memory bound at M=16/32.

## Workflow

- KernelWiki + ncu-report-skill per direction.
- Record in `kda/benchmark.csv` and `kda/candidates.jsonl`.
- `CUDA_VISIBLE_DEVICES=3`.

## Validation

```bash
cd "$(git rev-parse --show-toplevel)"
PY=.venv/bin/python
$PY testbench/bin/evaluate.py testbench/tasks/glm52/index_k_proj_decode --repeat 5
```

## Deliverables

1. `kda/docs/draft-phase2.md`
2. `/humanize:gen-plan --input kda/docs/draft-phase2.md --output kda/docs/plan-phase2.md --direct`
3. `/humanize:start-rlcr-loop kda/docs/plan-phase2.md --track-plan-file --yolo`
