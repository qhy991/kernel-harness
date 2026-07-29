# Task 25 audit and provenance

## Pinned revisions

| Repository | Exact base | Source commit used by official results |
| --- | --- | --- |
| Kernel-Harness | `d432ea821494b591d6f5bbbf2adb4301c4ce6579` | `f48bba19ac5017ac82c51d7c9d22bf9ab4acca81` |
| SGLang | `1c671bf3a30360100e7947c87e0c873a387ad0be` | `03b41db52f955d9816a62f393233936449e42553` |

Both official source worktrees were clean. Every official result records
`candidate.git.dirty = false`, Kernel-Harness dirty false, and SGLang dirty
false. Evidence files were copied only after performance collection, so they
do not contaminate source provenance.

The generated stock JIT DSO and Task-25 CUDA DSO are retained with the
generated-code package. Their exact SHA-256 values, plus all Triton
TTIR/TTGIR/LLIR/PTX/cubin/SASS resources, are in
`profile/task25-swiglu-triton-row2048-m16-fallback-decision/generated/`.

## Environment

The wrapper-mediated environment check passed on:

- NVIDIA B200, SM100
- CUDA toolkit 13.2
- CUDA runtime 13.0
- PyTorch 2.11.0+cu130
- Triton 3.6.0
- TVM-FFI 0.1.11
- Nsight Compute 2026.1.1

The final recorded disk check reported 46 GiB free, above the 8 GiB stop
threshold. Every CUDA command used
`/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh` and the Task-25 cache
root `/home/qinhaiyan/glm52-v2-goal-runs/cache/25-moe_swiglu_quant_decode`.

The host has four B200 GPUs and no GLM-5.2 checkpoint, so TP8/DP8/EP8
checkpoint acceptance was unavailable. That omission does not make this an
external candidate because the local region gate already failed.

## Result audit

- official result files: 34
- independent timing series: 102
- correctness: 34/34 pass
- embedded self-audits: 34/34 valid
- standalone audit reports: 34/34 valid
- clean source provenance: 34/34
- candidate containing-region gates: 0/10

`summarize_results.py` recomputes every estimator from raw samples and writes
`performance_summary.json` and `performance_series.csv`. It does not trust a
displayed legacy paired median.

Graph evidence records independent captures, node identities, launch grids,
no forbidden adapters, changed inputs/counts, poison restoration, fresh
outputs, and exact replay. Eager region profiler evidence contains unchanged
W13, one activation kernel, and unchanged W2; buffer-poison fills are
identified as harness preparation rather than candidate work.

## Structural validation

The targeted checks pass:

- `python3 testbench/bin/selftest.py`: 24 tasks, 0 problems
- serving-native inventory: 52 workloads
- serving-native adversarial audit tests: 33 passed
- Task-25 validators and Python compilation: pass
- generated-code/resource hashes: pass
- knowledge lint/index/distill checks: pass after the append-only entry

The repository-wide `verify_harness.py` did not finish cleanly because this
worktree already contains 48 generated task README/problem projections that
differ by a no-CUDA description omission, plus absent historical
`runs/index.jsonl` pointers. Task 25 did not modify those forbidden generated
files or historical pointers. Targeted selftests and all Task-25 audits pass;
the pre-existing repository-wide drift is disclosed rather than “fixed” by
changing out-of-scope generated artifacts.

## Side channels and rollback

Both configured winner side-channel paths were absent. No winner marker was
written. Rollback/default state is:

```bash
export SGLANG_GLM52_OPT=0
unset SGLANG_GLM52_OPT_PROFILE
unset SGLANG_GLM52_OPT_OPS
unset SGLANG_GLM52_SWIGLU_QUANT_VARIANT
```

The candidate source remains available for research, but no production
configuration selects it by default.
