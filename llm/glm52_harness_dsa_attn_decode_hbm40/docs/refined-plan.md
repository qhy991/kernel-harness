# GLM-5.2 dsa_attn_decode — Strictly >40% B200 HBM with Source Optimization

## Goal Description

Optimize frozen Kernel-Harness `glm52/dsa_attn_decode` through KDA-Pilot +
Humanize RLCR so both M=16 and M=32 exceed 40% B200 HBM utilization.
Baseline is stock BF16 `sgl_kernel.flash_mla.flash_mla_sparse_fwd`.

| M | bytes_hbm | baseline | strict 40% ceiling |
|---:|---:|---:|---:|
| 16 | 40,108,032 | 45.488 us / 11.02% | `<12.533760 us` |
| 32 | 80,216,064 | 46.952 us / 21.36% | `<25.067520 us` |

Source optimization is a first-class option: task-local CUDA/CuTe/FlashMLA
source or an isolated FlashMLA/sgl-kernel fork may be used. Stock Harness
packages and the frozen reference must remain unchanged.

## Acceptance Criteria

- AC-1: Reproduce seed SHA
  `9960b32616270535c916a2e110f5f57c0ee1dd05f0f5aa4e4be986be031533c4`
  and baseline under idle-GPU authoritative settings.
- AC-2: Preserve frozen q/kv/indices contract, BF16 output, three-layer
  correctness and `calc_diff <= 5e-6`; stateless and no input mutation/cache.
- AC-3: Measure single/main-kernel floors and NCU profile indexed KV gather,
  occupancy, waves, tcgen05/TMEM, softmax pipeline and epilogue.
- AC-4: When headroom exists, execute at least one source-level attempt:
  task-local CUDA/CuTe single-gather sparse MLA or isolated FlashMLA/sgl-kernel
  fork. One mechanism per attempt; rebuild, provenance, rollback, correctness
  and timing required.
- AC-5: Final three-gate medians strictly `<12.533760 us` and
  `<25.067520 us`; equality misses. Stretch >=45%.
- AC-6: If unreachable, preserve best correct candidate and deliver
  independently reviewed no-go with floors, NCU and attempt DAG.
- AC-7: Produce candidate, run log, results, attempt DAG, raw profiler,
  source patches/commits and layer-swap acceptance when applicable.

## Path Boundaries

### Upper Bound

A source-optimized B200 sparse MLA using tcgen05/TMEM, indexed gather, online
softmax, warp specialization/persistent scheduling and tuned pipeline/epilogue,
implemented task-locally or in an isolated backend fork, with three-gate >40%.

### Lower Bound

Measured floor + NCU-driven honest outcome: either >40% on both or a complete
no-go dossier retaining the fastest correct implementation.

### Allowed Choices

- Can use task-local CUDA C++/CuTe-DSL/FlashMLA source and isolated backend fork.
- Cannot overwrite stock `.venv`, edit shared Harness, cache gathered KV,
  mutate inputs, manipulate timers, or use fallback as target proof.
- Do not repeat pure Triton occupancy-wall or duplicate-gather multi-kernel
  designs absent new evidence.

## Feasibility Hints and Suggestions

1. Reproduce baseline and measure main-kernel floors.
2. NCU stock FlashMLA and identify M16 under-occupancy / M32 bandwidth gap.
3. Choose one source mechanism: indexed gather coalescing, persistent heads,
   tcgen05/TMEM, warp specialization, tile/pipeline/epilogue.
4. Build task-local source or isolated fork; ensure retarget does not overwrite
   solution; correctness + benchmark + ledger.
5. Iterate up to RLCR max, then three-gate or no-go.

## Task Breakdown

| Task ID | Description | Target AC | Tag | Depends On |
|---|---|---|---|---|
| task1 | Pin idle GPU; copy/hash seed; reproduce baseline. | AC-1 | coding | - |
| task2 | Measure span/main-kernel floors and NCU stock FlashMLA. | AC-3 | coding | task1 |
| task3 | Analyze floor/NCU and select first source mechanism. | AC-3, AC-4 | analyze | task2 |
| task4 | Implement task-local source or isolated backend fork attempt. | AC-2, AC-4 | coding | task3 |
| task5 | Build/provenance/rollback protection; correctness + timing. | AC-2, AC-4 | coding | task4 |
| task6 | Iterate one source mechanism at a time. | AC-4, AC-5 | coding | task5 |
| task7 | Judge reachability and select final candidate. | AC-5, AC-6 | analyze | task6 |
| task8 | Run three idle-GPU gates. | AC-5 | coding | task7 |
| task9 | Finalize artifacts or independently reviewed no-go. | AC-6, AC-7 | coding | task8 |

## Claude-Codex Deliberation

### Agreements

- M16 needs ~3.6x and M32 ~1.9x; wrapper-only is unlikely to suffice.
- Source-level CUDA/CuTe/FlashMLA or isolated backend fork is explicitly in scope.
- Stock reference isolation is mandatory.
- Floor/NCU evidence decides investment; no-go is acceptable if rigorous.

### Convergence Status

- Final Status: `converged`

## Pending User Decisions

- DEC-1: Hard target >40% and source-edit option enabled.
  - Decision Status: CONFIRMED

## Implementation Notes

- Do not put workflow markers such as `AC-` in implementation comments.
- Keep build/retarget separate from independent solution source.
