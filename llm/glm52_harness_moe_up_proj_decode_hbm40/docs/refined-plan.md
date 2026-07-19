# GLM-5.2 moe_up_proj_decode — HBM >=40%

## Goal Description

Optimize the frozen independent up-projection masked grouped FP8 GEMM. Both
M=16 and M=32 must reach HBM >=40%:

| M | bytes_hbm | inclusive limit |
|---:|---:|---:|
| 16 | 102,023,168 | `<=31.882240 us` |
| 32 | 103,358,464 | `<=32.299520 us` |

Production w13 fusion is useful context but cannot change this task contract.

## Acceptance Criteria

- AC-1: Seed/hash and three stable idle baseline runs.
- AC-2: Frozen masked correctness, poisoned output and calc_diff <=5e-6.
- AC-3: Exact fused per-call UE8M0 pack with N-row expansion and
  `disable_ue8m0_cast=True`.
- AC-4: Pack/GEMM/e2e floors and NCU traffic/scheduler evidence.
- AC-5: NCU-gated task-local or isolated DeepGEMM source attempts.
- AC-6: Three-gate medians meet both inclusive limits.
- AC-7: Otherwise reviewed no-go and fastest correct candidate.

## Path Boundaries

Use task-local Triton/CUDA/CuTe pack or isolated DeepGEMM-GLM52 fork. Do not
edit Harness, fuse the task into w13, cache transforms, mutate inputs, hand-roll
the main GEMM without evidence, manipulate timing or use fallback as proof.

## Task Breakdown

| Task ID | Description | Target AC | Tag | Depends On |
|---|---|---|---|---|
| task1 | Hash and three idle baselines. | AC-1 | coding | - |
| task2 | Port fused exact UE8M0 pack from moe_down/gate. | AC-2, AC-3 | coding | task1 |
| task3 | Validate packed layout and correctness. | AC-2 | coding | task2 |
| task4 | Measure floors and NCU. | AC-4 | coding | task3 |
| task5 | Tune one pack/source mechanism per attempt. | AC-5 | coding | task4 |
| task6 | If justified, optimize isolated grouped DeepGEMM. | AC-5 | coding | task5 |
| task7 | Run three authoritative gates. | AC-6 | coding | task6 |
| task8 | Finalize target evidence or no-go. | AC-7 | coding | task7 |

## Claude-Codex Deliberation

Final Status: `converged`

## Pending User Decisions

- Inclusive >=40%, independent up contract and source edits: CONFIRMED.
