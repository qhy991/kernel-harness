# GLM-5.2 index_score_decode — HBM >=82%

## Goal Description

Optimize frozen Kernel-Harness `glm52/index_score_decode` through KDA-Pilot +
Humanize RLCR. Both M=16 and M=32 must reach at least 82% B200 HBM.

| M | bytes_hbm | inclusive 82% limit |
|---:|---:|---:|
| 16 | 142,673,920 | `<=21.749073171 us` |
| 32 | 285,347,840 | `<=43.498146341 us` |

Backend is stock `deep_gemm.fp8_paged_mqa_logits(clean_logits=False)`.
Source-level task-local CUDA/CuTe and isolated DeepGEMM paged-MQA fork are
first-class optimization options.

## Acceptance Criteria

- AC-1: Hash seed and reproduce stable idle baselines; reconcile local
  54/61% with user prior 73%.
- AC-2: Preserve frozen paged ABI, weights/scales, `clean_logits=False`,
  three-layer correctness and `calc_diff <=5e-6`; stateless execution.
- AC-3: NCU floor/roofline evidence: actual/requested DRAM, 132B row loads,
  TMA/L2, page/address overhead, split/chunk scheduler, waves and epilogue.
- AC-4: Execute one-mechanism source attempts in task-local CUDA/CuTe or
  isolated DeepGEMM-GLM52 fork; per-commit overlay/cache, smoke, rollback.
- AC-5: Three-gate medians meet inclusive limits above (HBM >=82% both).
- AC-6: Otherwise reviewed no-go with fastest correct candidate/fork, floors,
  NCU and attempt DAG.

## Path Boundaries

### Upper Bound

An isolated SM100 paged-MQA source variant optimizing 132B row coalescing,
page arithmetic, TMA pipeline, split-KV/chunks, persistent waves and epilogue,
reaching >=82% on both shapes.

### Lower Bound

Stable baseline + NCU-guided honest outcome: >=82% or complete no-go dossier.

### Allowed Choices

- Task-local CUDA/CuTe and isolated DeepGEMM fork.
- No shared Harness edits, stock overwrite, cached KV/logits, input mutation,
  `clean_logits=True`, scale reapplication, timer tricks or target fallback.
- Avoid extra kernels/host gaps on an already single-kernel memory path.

## Feasibility Hints and Suggestions

1. Three idle baseline runs and direct latency-util conversion.
2. NCU stock paged MQA.
3. Try one source mechanism: row/TMA coalescing, page arithmetic,
   split/chunk scheduler, persistent SM count, or epilogue.
4. Build isolated overlay; dual stock/fork correctness; gate and ledger.
5. Iterate then three-gate or no-go.

## Task Breakdown

| Task ID | Description | Target AC | Tag | Depends On |
|---|---|---|---|---|
| task1 | Seed/hash and three idle baseline runs. | AC-1 | coding | - |
| task2 | NCU/roofline/floor profile stock paged MQA. | AC-3 | coding | task1 |
| task3 | Analyze 73-vs-local gap and select source mechanism. | AC-1, AC-3 | analyze | task2 |
| task4 | Implement task-local or isolated fork source attempt. | AC-2, AC-4 | coding | task3 |
| task5 | Rebuild overlay, correctness, timing, rollback/ledger. | AC-2, AC-4 | coding | task4 |
| task6 | Iterate one source mechanism at a time. | AC-4, AC-5 | coding | task5 |
| task7 | Select final variant and run three gates. | AC-5 | coding | task6 |
| task8 | Finalize artifacts or reviewed no-go. | AC-6 | coding | task7 |

## Claude-Codex Deliberation

### Agreements

- HBM/latency equivalence is exact; equality at 82% passes.
- Close-to-roofline optimization requires source-level memory/scheduler work.
- Stock reference isolation and single-kernel span are mandatory.

### Convergence Status

- Final Status: `converged`

## Pending User Decisions

- DEC-1: Inclusive >=82% target and source-edit option.
  - Decision Status: CONFIRMED

## Implementation Notes

- Do not put workflow markers into source comments.
- Record fork commit, overlay hash and rollback command per attempt.
