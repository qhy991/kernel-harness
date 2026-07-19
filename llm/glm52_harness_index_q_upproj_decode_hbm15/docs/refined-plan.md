# GLM-5.2 index_q_upproj_decode — Strictly >15% HBM

## Goal Description

Optimize frozen Kernel-Harness `glm52/index_q_upproj_decode` via KDA-Pilot +
Humanize RLCR. Both M=16/32 must strictly exceed 15% B200 HBM.

| M | bytes_hbm | AI | strict ceiling |
|---:|---:|---:|---:|
| 16 | 8,555,520 | 31.38 | `<7.129600000 us` |
| 32 | 8,720,384 | 61.57 | `<7.266986667 us` |

Primary lead: reproduce user's validated ~2.5x fused split-K Triton kernel for
this launch-bound skinny-M GEMM. Source-level task-local CUDA/Triton/CuTe and
isolated DeepGEMM fork are explicitly allowed.

## Acceptance Criteria

- AC-1: Hash seed and reproduce stable idle baseline; reject unstable runs.
- AC-2: Stateless frozen-input correctness, poisoned output written,
  FlashMLA three-layer checks and `calc_diff <=5e-6`.
- AC-3: Reproduce fused split-K Triton with single launch/reduction, FP32
  partials and reused semaphore; no per-call memset/zeros launch.
- AC-4: Measure exact fused UE8M0 pack, packed DeepGEMM GEMM-only floor and
  legal e2e; account for CUPTI device span.
- AC-5: NCU-gated source attempts may use task-local CUDA/CuTe/tcgen05 or
  isolated DeepGEMM-GLM52 overlay. Stock reference remains untouched.
- AC-6: Three-gate medians strictly `<7.129600000 us` and `<7.266986667 us`.
- AC-7: Otherwise reviewed no-go with floors, NCU, attempt DAG and fastest
  correct candidate.

## Path Boundaries

### Upper Bound

Fused split-K or SM100 source implementation that clears >15% on both shapes,
optionally combined with exact packed scales or a commit-partitioned isolated
DeepGEMM fork, confirmed by three gates.

### Lower Bound

Reproduce the 2.5x split-K lead and either clear >15%, or rigorously show the
remaining ~7.1 us budget cannot be met.

### Allowed Choices

- Task-local Triton/CUDA/CuTe source; isolated DeepGEMM-GLM52 fork.
- No shared Harness edits, stock package overwrite, operand cache, input
  mutation, timer exploit or fallback target proof.
- Avoid naive CUDA-core GEMM; custom split-K is justified by same-op evidence.

## Feasibility Hints and Suggestions

1. Stable baseline + span floor.
2. Port/recover known same-op split-K; fused reduction + reused semaphore.
3. Sweep split count, N tile, warps/stages under correctness.
4. Compare packed DeepGEMM floor/e2e.
5. NCU then source/fork edit one mechanism at a time.
6. Three gates or no-go.

## Task Breakdown

| Task ID | Description | Target AC | Tag | Depends On |
|---|---|---|---|---|
| task1 | Pin idle GPU; seed/hash; stable baseline. | AC-1 | coding | - |
| task2 | Locate/reproduce same-op ~2.5x fused split-K. | AC-2, AC-3 | coding | task1 |
| task3 | Analyze split-K correctness/perf and next tile/split. | AC-3 | analyze | task2 |
| task4 | Tune fused split-K; preserve single launch and semaphore reuse. | AC-3 | coding | task3 |
| task5 | Measure packed DeepGEMM pack/GEMM/e2e floors. | AC-4 | coding | task1 |
| task6 | NCU and choose task-local source or isolated fork attempt. | AC-5 | analyze | task4, task5 |
| task7 | Implement one source mechanism; rebuild/gate/ledger. | AC-5 | coding | task6 |
| task8 | Select final candidate and run three gates. | AC-6 | coding | task7 |
| task9 | Finalize artifacts or reviewed no-go. | AC-7 | coding | task8 |

## Claude-Codex Deliberation

### Agreements

- Fused split-K is primary because user has same-op ~2.5x evidence.
- Multi-launch reduction/memset must be fused out.
- Packed DeepGEMM and isolated fork remain valid comparative/source paths.
- Stable baseline is mandatory after the observed timing spread.

### Convergence Status

- Final Status: `converged`

## Pending User Decisions

- DEC-1: Hard target >15%, source optimization enabled.
  - Decision Status: CONFIRMED

## Implementation Notes

- Do not put `AC-`/workflow markers in source comments.
- Record exact split-K source provenance when recovered.
