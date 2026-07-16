# GLM-5.2 moe_gate_proj_prefill — Phase 2 Prompt

Target: **NVIDIA B200**, DP1/TP1/EP32, task `glm52/moe_gate_proj_prefill`.

Phase 1 is **complete with WIN**: in-kernel UE8M0 decode, single launch, geomean
~**1.62×**, min-conservative ~**1.24×** at M=4096. Independent Triton C1; no
DeepGEMM body in `run()`.

## Phase 2 objective

**Increase WIN margin on every shape**, especially M=4096. Correctness and
independence (AC-2) must hold. Target geomean ≥1.8× and M=4096 ≥1.4× if feasible.

## Starting point

- Solution: `testbench/tasks/glm52/moe_gate_proj_prefill/solution.py`
- Phase-1 plan: `kda/docs/plan.md`
- Evidence: `kda/benchmark.csv`, `kda/candidates.jsonl`, `kda/profile/`

## Known bottleneck (from Phase-1 NCU)

- Register-bound (~244 regs/thread), occupancy ~10.56% on fused kernel.
- M=4096 still the weakest shape (1.24×).

## Ranked directions (≤5 iterations each)

1. **Occupancy / register relief**: smaller tiles, split accumulators, tune
   `num_warps`/`num_stages` without losing fused decode.
2. **Persistent / grouped scheduling** for M=4096 (multi-M-block, reduce launch overhead).
3. **TMA / warp-specialized decode+GEMM** if Triton plateaus.
4. **CUTLASS 4.5 / CuTe grouped FP8** (stretch, Phase-1 plan C3).
5. **Autotune sweep** bounded on BLOCK_M/BLOCK_N/split factors with NCU gate.

## Workflow

- KernelWiki + ncu-report-skill on each direction.
- `benchmark.csv` + `candidates.jsonl` + `profile/*.ncu-rep`.
- `CUDA_VISIBLE_DEVICES=3`.

## Validation

```bash
cd "$(git rev-parse --show-toplevel)"
PY=.venv/bin/python
$PY testbench/bin/evaluate.py testbench/tasks/glm52/moe_gate_proj_prefill --repeat 3
$PY testbench/bin/integrate.py testbench/tasks/glm52/moe_gate_proj_prefill
```

## Deliverables

1. `kda/docs/draft-phase2.md`
2. `/humanize:gen-plan --input kda/docs/draft-phase2.md --output kda/docs/plan-phase2.md --direct`
3. `/humanize:start-rlcr-loop kda/docs/plan-phase2.md --track-plan-file --yolo`
