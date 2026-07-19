# GLM-5.2 absorbed_W_UV_decode — Strictly >86% B200 HBM (with source-edit path)

## Goal Description

Run a KDA-Pilot + Humanize RLCR campaign on one idle NVIDIA B200 that optimizes the frozen Kernel-Harness task `glm52/absorbed_W_UV_decode` so measured CUPTI cold-L2 latency corresponds to **strictly greater than 86% of B200 HBM peak (8.0 TB/s) on both shapes**.

Operator: batched FP8 BMM `out[64,M,256] = A_fp8[64,M,512] @ B_fp8[64,512,256]` with per-tensor float32 scales. Baseline/oracle: `sgl_kernel.bmm_fp8` (FlashInfer/cuBLASLt via `sglang/sgl-kernel/csrc/gemm/bmm_fp8.cu`). Shapes: `M in {16, 32}`.

| M | bytes_hbm | start (measured) | 86% ceiling | 90% stretch |
|---:|---:|---:|---:|---:|
| 16 | 9,437,184 | 5.408 µs / 21.81% | `<1.371683721 µs` | `<1.310720000 µs` |
| 32 | 10,485,760 | 5.728 µs / 22.88% | `<1.524093023 µs` | `<1.456355556 µs` |

Equality with 86% is a miss. A Harness WIN alone is insufficient. Ceilings are below the ~2 µs single-kernel CUPTI cold-L2 floor seen in prior B200 campaigns, so an evidence-backed physical no-go is an acceptable first-class outcome after measuring this task's floor.

**Source-level optimization is allowed and preferred when the floor leaves headroom.** Wrapper-only or launch-knob-only work may diagnose, but is not the exclusive strategy.

## Acceptance Criteria

- AC-1: Seed provenance and baseline.
  - Task-local seed copied/hashed (`d4fccc4ae38c1a942c8fbd1fb0c291b88e5ce2b2387879c433f0ebbcb1619a6c`); idle-GPU baseline reproduces ~5.408/5.728 µs and ~21.81%/22.88% HBM.
  - Positive: matching SHA and baseline medians within noise.
  - Negative: busy-GPU baseline; editing shared Harness.

- AC-2: Legal correctness / isolation.
  - Stateless per-call compute from frozen FP8 inputs + both scales; FlashMLA three-layer check + `calc_diff <= 5e-6`; no input mutation/caching/timer exploits; stock reference path unchanged.
  - Positive: pre/post-timing PASS on both shapes.
  - Negative: cached outputs; unwritten output; mutated inputs.

- AC-3: Single-kernel span floor vs 86% ceilings.
  - Measure empty/trivial kernel and shortest legal single-kernel span under the same CUPTI cold-L2 protocol; compare to both ceilings before broad search (`BL-20260719-single-kernel-span-floor`).
  - Positive: floor numbers recorded with before/after idle checks.
  - Negative: `--repeat 1` as gate; skip floor and claim feasibility.

- AC-4: Source-edit path enabled.
  - When floor < ceilings with legal headroom, the campaign must explore at least one of:
    1. Task-local SM100 BMM source under `candidate/` (CUDA C++ / CuTe-DSL / CUTLASS / FlashInfer templates): swap-AB for M<=64, persistent 64-head scheduling, shape-specialized tiles, epilogue/TMA changes.
    2. Isolated fork of `sglang/sgl-kernel` and/or FlashInfer `bmm_fp8` backend, loaded only by the candidate; **never overwrite** Kernel-Harness `.venv` stock `sgl_kernel`.
  - Each source attempt: one mechanism, rebuild/reload, correctness gate, timing, attempt-ledger entry, rollback commit.
  - Positive: attempt DAG contains at least one source-level attempt (or a documented floor-blocked skip of source work).
  - Negative: declaring “no source path” while floor leaves headroom; silently replacing stock packages.

- AC-5: Hard target — strictly >86% HBM on both shapes.
  - Three-gate per-shape median `<1.371683721 µs` (M16) and `<1.524093023 µs` (M32).
  - Stretch (optional): >=90% HBM.
  - Positive: both shapes pass three-gate medians + correctness.
  - Negative: single-gate promotion; only one shape; equality with 86%.

- AC-6: No-go is first-class.
  - If floor exceeds either ceiling, or exhausted source attempts cannot clear 86%, preserve best correct candidate and produce floor decomposition, NCU, attempt DAG, independently reviewed no-go.
  - Positive: complete dossier; runnable best candidate retained.
  - Negative: no-go without measured floors/NCU.

- AC-7: Artifacts.
  - `candidate/`, `docs/run_log.md`, `docs/results.md`, `docs/attempt_dag.md`, three-gate logs, NCU/nsys for major directions, layer-swap acceptance when applicable. Cite `BL-20260719-single-kernel-span-floor`.

## Path Boundaries

### Upper Bound
Full source-optimized SM100 FP8 BMM (task-local and/or isolated backend fork) that clears >86% (stretch 90%) on both shapes under three authoritative idle gates, with stock reference isolation intact.

### Lower Bound
Honest outcome after floor measurement: either three-gate >86% win, or evidence-backed physical no-go with preserved best correct candidate. Source-edit must be considered whenever the floor leaves legal headroom.

### Allowed Choices
- Can use: task-local CUDA/CuTe/CUTLASS/FlashInfer BMM source; isolated `sgl-kernel`/FlashInfer fork loaded by candidate; NCU/nsys; KernelWiki PR hints (vLLM 27284/19566, SGLang 3056, FlashInfer 1397); per-shape dispatch with reference fallback for non-target shapes (not as target proof).
- Cannot use: edit shared Kernel-Harness tree or overwrite `.venv` stock; mutate/cache frozen inputs; timer/host exploits; change byte model/peaks/oracle/tolerances; treat wrapper-only as the only allowed path when floor permits source work.

## Feasibility Hints and Suggestions

### Conceptual Approach
1. Pin one idle B200; reproduce baseline; hash seed.
2. Measure single-kernel floor; if floor > ceiling → no-go dossier (still optional NCU for confirmation).
3. If headroom exists: NCU `bmm_fp8` backend; pick one source mechanism (swap-AB / persistent / tile / epilogue / backend fork).
4. Implement in `candidate/` or isolated fork; rebuild; correctness + timing; ledger.
5. Iterate; three-gate confirm or no-go.

### Relevant References
- Harness: `testbench/tasks/glm52/absorbed_W_UV_decode/`
- Baseline impl: `/home/qinhaiyan/sglang/sgl-kernel/csrc/gemm/bmm_fp8.cu` → FlashInfer `bmm_fp8.cuh` / cuBLASLt
- Sibling campaign lessons: `glm52_harness_absorbed_W_UK_decode_hbm72`
- DeepGEMM-style isolation pattern (for optional backend fork): `llm/scripts/deepgemm_glm52/`

## Dependencies and Sequence

1. Baseline + floor (blocks source investment if physical miss).
2. NCU diagnosis of `bmm_fp8`.
3. Source-edit iterations (task-local and/or isolated fork).
4. Three-gate confirmation or no-go + artifacts.

## Task Breakdown

| Task ID | Description | Target AC | Tag | Depends On |
|---------|-------------|-----------|-----|------------|
| task1 | Pin idle GPU; copy/hash seed; reproduce baseline. | AC-1 | coding | - |
| task2 | Measure single-kernel / trivial span floors vs 86% ceilings. | AC-3 | coding | task1 |
| task3 | Analyze floor; decide go-source / no-go. | AC-3, AC-6 | analyze | task2 |
| task4 | NCU/nsys profile stock `bmm_fp8` backend. | AC-4 | coding | task3 |
| task5 | First source-level attempt (task-local SM100 BMM or isolated fork). | AC-4, AC-2 | coding | task4 |
| task6 | Correctness + authoritative timing for attempt; ledger. | AC-2, AC-4 | coding | task5 |
| task7 | Iterate further one-mechanism source edits while headroom remains. | AC-4, AC-5 | coding | task6 |
| task8 | Judge reachability of >86%; continue or no-go. | AC-5, AC-6 | analyze | task7 |
| task9 | Three idle-GPU gates for final candidate. | AC-5 | coding | task8 |
| task10 | Finalize artifacts / no-go dossier / layer-swap. | AC-6, AC-7 | coding | task9 |

## Claude-Codex Deliberation

### Agreements
- Floor-first; 86% ceilings may be physically unreachable.
- Source-edit (task-local and/or isolated backend fork) is in-scope when floor allows.
- Stock Harness packages remain frozen for reference.
- No-go is success if evidenced.

### Convergence Status
- Final Status: `converged`

## Pending User Decisions

- DEC-1: Hard target >86% HBM; source-edit path allowed.
  - Decision Status: CONFIRMED

## Implementation Notes

- Do not put plan markers (`AC-`, `Milestone`) into candidate/source comments.
- Prefer domain names: BMM tile, swap-AB, persistent scheduler, isolated fork.
