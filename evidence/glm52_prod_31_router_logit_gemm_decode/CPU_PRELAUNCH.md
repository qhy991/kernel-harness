# Task 31 CPU/source pre-launch record

## Frozen scope

- Kernel-Harness base: `c1c48c3d1e826c243727ed45d52ef8dbfeb3f701`
- SGLang base: `0a723222cf653758dcf5ad677453b226f1981444`
- buckets: local M16 and M32 independently
- ABI: BF16 `[M,6144]` times stored BF16 `[256,6144]`, FP32 `[M,256]`
- denominator: `SGLANG_OPT_BF16_FP32_GEMM_ALGO=cublas`, frozen before import
- boundaries: one-GEMM leaf and GEMM-to-stock-sigmoid/noaux-TopK region
- modes: eager and independently captured CUDA Graph
- promotion gate: pooled, order-balanced, AB-median, and BA-median are all
  finite and at least 1.03 in every series

## Source hypothesis

The current CuTe-DSL TGV body already uses one-SM `tcgen05`, TMEM FP32
accumulation, TMA loads, and an epilogue parameterized by C dtype. Task 31
therefore reuses that kernel body but supplies a dedicated exact-shape FP32-C
compile path. The first portfolio is bounded to:

| tactic | CTA tile | AB stages |
|---|---:|---:|
| A | 64x8x128 | 8 |
| B | 64x16x128 | 8 |
| C | 64x32x128 | 6 |
| D | 128x8x128 | 6 |

All four tactics set one CTA group, a 1x1 cluster, no two-CTA mode, and no PDL.
The compile cache key binds build identity, SM, A/B/C dtype, exact shapes and
strides, tactic, and layout.

## CPU gates completed

- campaign Python environment imports `cutlass` and `cuda.bindings.driver`
- Torch `2.11.0+cu130`, Triton `3.6.0`, cuda-python `13.3.1`
- Kernel-Harness Task 31 plus graph-v2 tests: 46 passed
- serving-native structural self-test: 44 fixed workloads
- changed Kernel-Harness files pass Ruff lint and `git diff --check`
- new SGLang kernel/dispatch/test files pass Ruff lint, Python compilation,
  and `git diff --check`
- adversarial timing fixture proves a failing BA stratum cannot be hidden by
  pooled, order-balanced, AB, or diagnostic paired aggregates
- the mandatory A-D tactic is frozen at candidate import, persisted in the
  result, and the candidate hashes all four SGLang implementation sources
- explicit candidate import failure propagates without a stock call
- unsupported M selects stock before candidate import
- leaf eager audit rejects an extra helper/copy kernel

`testbench/bin/verify_harness.py` completed successfully. Its informational
pointer audit noted the expected fresh-worktree condition
`runs/index.jsonl is missing`; it audited zero result artifacts.

## Deliberately not performed

This pre-launch phase ran no CUDA operation, build, JIT, nvcc, nvidia-smi,
profiler, or GPU scheduler wrapper. Consequently it is not correctness,
code-generation, timing, or production evidence.

## Required next gates

1. Under the one-shot scheduler, compile each exact M/tactic pair and reject
   any FP32 epilogue/layout failure without timing stock as candidate.
2. Run the registered deterministic/random/zero/ramp/alternating/small-large/
   tie correctness probes, retain max absolute/relative/ULP error, and inspect
   generated PTX/SASS for one-CTA tcgen05/TMEM/TMA plus FP32 stores.
3. Correctness-filter tactics, then run M16/M32 leaf and region eager/graph
   lanes with three independent alternating series and raw node/event audits.
4. Keep each losing bucket on cublas. Only locally passing buckets may proceed
   to TP4 diagnostics and the external checkpoint-backed TP8/DP8/EP8 gate.
