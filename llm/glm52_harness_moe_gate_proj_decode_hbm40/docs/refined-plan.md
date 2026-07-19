# GLM-5.2 moe_gate_proj_decode — HBM >=40%

## Goal Description

Optimize frozen masked grouped FP8 GEMM so both M=16 and M=32 reach HBM
>=40% on B200 (equality passes).

| M | bytes_hbm | inclusive limit |
|---:|---:|---:|
| 16 | 102,023,168 | `<=31.882240 us` |
| 32 | 103,358,464 | `<=32.299520 us` |

## Acceptance Criteria

- AC-1: Seed hash and three stable idle baselines; discard unstable samples.
- AC-2: Exact frozen masked semantics and `calc_diff <=5e-6`, stateless.
- AC-3: Port same-family exact fused UE8M0 pack, including N-row expansion,
  then `disable_ue8m0_cast=True`; all work inside timed span.
- AC-4: Measure pack/GEMM/e2e floors and NCU traffic, waves and scheduler.
- AC-5: NCU-gated task-local or isolated DeepGEMM source attempts have
  provenance and rollback.
- AC-6: Three-gate per-shape medians satisfy inclusive limits.
- AC-7: Otherwise reviewed no-go with fastest correct candidate and attempt DAG.

## Path Boundaries

Upper bound: fused single-launch exact pack plus stock or source-optimized
DeepGEMM grouped masked GEMM clears both limits.

Lower bound: stable baseline, migrated known winner, profile-backed source
attempts, then target or rigorous no-go.

Allowed: task-local Triton/CUDA/CuTe pack and isolated DeepGEMM-GLM52 fork.
Forbidden: shared Harness edits, cross-call cache, input mutation, naive
handwritten main FP8 GEMM, timer exploit, or target fallback.

## Task Breakdown

| Task ID | Description | Target AC | Tag | Depends On |
|---|---|---|---|---|
| task1 | Hash seed and run three idle baselines. | AC-1 | coding | - |
| task2 | Recover and port moe_down fused UE8M0 pack. | AC-2, AC-3 | coding | task1 |
| task3 | Validate packed layout and frozen correctness. | AC-2, AC-3 | coding | task2 |
| task4 | Measure pack/GEMM/e2e floor and NCU. | AC-4 | coding | task3 |
| task5 | Fuse/tune pack one mechanism at a time. | AC-3, AC-5 | coding | task4 |
| task6 | If justified, edit isolated DeepGEMM grouped source. | AC-5 | coding | task5 |
| task7 | Select best and run three authoritative gates. | AC-6 | coding | task6 |
| task8 | Finalize result or reviewed no-go. | AC-7 | coding | task7 |

## Claude-Codex Deliberation

Final Status: `converged`

## Pending User Decisions

- Inclusive >=40% and source-edit option: CONFIRMED.
