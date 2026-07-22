# DSA prefill attempt ledger

Date: 2026-07-22

All GPU measurements below used only logical GPU 0 with
`CUDA_VISIBLE_DEVICES=3`. The serving reference was pinned to
`SGLANG_GLM52_OPT=0`. The authoritative paired measurements explicitly set
`SGLANG_ROOT=/home/qinhaiyan/glm52-goal-runs/03-dsa_prefill_attention/sglang`.

## Noise floor / stock-vs-stock control

Three isolated, interleaved reference-vs-reference runs, 20 pairs each, provide
the local control:

| Run | Reference p50 (ms) | Second stock p50 (ms) | Paired p50 speedup |
|---|---:|---:|---:|
| [`isolated_baseline_01.json`](isolated_baseline_01.json) | 0.864816 | 0.865456 | 0.999278x |
| [`isolated_baseline_02.json`](isolated_baseline_02.json) | 0.873376 | 0.885360 | 0.994380x |
| [`isolated_baseline_03.json`](isolated_baseline_03.json) | 0.861136 | 0.861184 | 0.999963x |

Across all 60 paired ratios, pooled p50 is 0.999388x, p10 is 0.982199x,
and p90 is 1.007681x. The common-rules 3% promotion threshold remains the gate;
none of the small movements below clears it.

The earlier `baseline_01.json` through `baseline_03.json` controls used a
same-SHA but non-isolated default checkout path. They are retained for
provenance but are not the authoritative control above.

## Attempt 0 — reject the frozen FlashMLA task as the target

- **Hypothesis:** the historical `dsa_prefill_attn` task might be usable as a
  development target.
- **Evidence:** its oracle is BF16 flat-KV
  `sgl_kernel.flash_mla.flash_mla_sparse_fwd`, while current SM100 FP8 source
  resolution reaches FlashInfer's TRT-LLM generated paged-KV callable.
- **Decision:** rejected before optimization. It is mathematically related but
  operationally mismatched, so no result from it was used.
- **Rollback point:** no frozen task file was changed.

## Attempt 1 — exact rank-local production-call workload

- **Purpose:** construct a benchmarkable production-call leaf because no named
  serving workload existed.
- **Delta:** Kernel-Harness commit
  `8610fadfffc79a5a291ea6555bf45fb5263d3103` added
  `dsa_trtllm_prefill_m4096_ctx32768`, its input builder, structural tests, and
  documentation. Follow-on commit
  `6ebe696c95da1193a936adb82a3d3b8ee29c074d` named two diagnostic
  distributions rather than silently changing the base workload and preserved
  the external PDL-off candidate as negative evidence.
- **ABI:** local M4096, one final 4096-token chunk at context 32768, 64 heads,
  dimensions 192+64+512, FP8 query/KV, page 64, top-k 2048, 384 MiB workspace,
  eager execution.
- **Correctness:** the workload's stock smoke run completed; see
  [`workload_smoke.json`](workload_smoke.json).
- **Risk:** the sparse indices are deterministic fabricated distributions, not a
  live indexer trace. The workload is therefore an exact callable/shape ABI
  microbenchmark, not a complete DSA-region benchmark.
- **Decision:** retained as an explicitly named leaf workload.

## Attempt 2 — disable programmatic dependent launch at the leaf

- **Hypothesis:** the PDL launch mode could contribute orchestration/polling
  overhead to a leaf whose profile contains synchronization/polling SASS and is
  otherwise dominated by one persistent kernel. Passing `enable_pdl=False`
  should change launch/dependency behavior while preserving the numerical
  algorithm and device instruction body.
- **Baseline evidence:** the stock Nsight Systems trace attributes 96.0% of GPU
  kernel time to one 0.832 ms sparse-FMHA symbol. The stock source profile has
  60.639% of PC samples in `long_scoreboard`; hot PCs include branch and
  `NANOSLEEP.SYNCS` instructions. This is evidence for testing the launch policy,
  not proof that those waits are caused by PDL.
- **Delta:**
  [`serving_native/candidates/dsa_prefill_pdl_off.py`](../../serving_native/candidates/dsa_prefill_pdl_off.py)
  calls the exact FlashInfer symbol with `enable_pdl=False` for the exact tested
  ABI.
- **Expected low-level effect:** device SASS should remain unchanged while the
  launch's PDL scheduling semantics change.
- **Correctness:** persisted result JSON is written only after the runner's
  mandatory pre-timing `torch.allclose(rtol=2e-2, atol=2e-2)` comparison. It
  completed for the three diagnostic distributions:

  | Distribution | Artifact | Paired p50 | 3% gate |
  |---|---|---:|---|
  | one 32K sequence, scattered top-k | [`correctness_scattered_32k.json`](correctness_scattered_32k.json) | 0.997006x | fail |
  | one 32K sequence, trailing top-k | [`correctness_trailing_32k.json`](correctness_trailing_32k.json) | 0.985575x | fail |
  | eight 4K sequences, scattered top-k | [`correctness_scattered_8seq.json`](correctness_scattered_8seq.json) | 0.998866x | fail |

  The latter two are diagnostic distributions, not claims about live traffic.
- **Exploratory paired result:** three 30-pair runs
  ([`pdl_off_01.json`](pdl_off_01.json),
  [`pdl_off_02.json`](pdl_off_02.json),
  [`pdl_off_03.json`](pdl_off_03.json)) pooled to p50 1.001885x, p10
  0.988568x, p90 1.018638x. The apparent +0.188% is noise under the 3% gate.
  These probes resolved a separate default checkout at the same SGLang commit,
  so they are preserved but excluded from the authoritative isolated-worktree
  pooled summary.
- **Profiler delta:** Nsight Systems measured 832326.5 ns stock versus
  832171.7 ns PDL-off mean kernel duration (-0.019%). NCU measured 838.752 us
  stock versus 841.216 us PDL-off (+0.294%). Both use the same exact kernel
  symbol, 128 registers/thread, 220672 bytes shared memory/block, and identical
  launch geometry. After removing relocated addresses and sampling columns,
  both source reports contain the same ordered 4888 SASS instructions. The
  changed option therefore produced no material kernel-body or latency change.
- **Risk:** even a neutral isolated leaf result cannot establish that disabling
  PDL preserves predecessor overlap in the containing DSA region.
- **Decision:** reject. It is below the promotion threshold and lacks a region
  benefit.
- **Rollback point:** use the stock FlashInfer call without an explicit
  `enable_pdl` argument.

Raw profiles:

- stock: [`full-stock-m4096.ncu-rep`](../../profile/dsa-prefill-trtllm-m4096-stock-20260722/reports/full-stock-m4096.ncu-rep),
  [`source-stock-m4096.ncu-rep`](../../profile/dsa-prefill-trtllm-m4096-stock-20260722/reports/source-stock-m4096.ncu-rep),
  [`nsys-stock-m4096-fullapp.nsys-rep`](../../profile/dsa-prefill-trtllm-m4096-stock-20260722/reports/nsys-stock-m4096-fullapp.nsys-rep)
- PDL-off: [`full-pdl-off-m4096.ncu-rep`](../../profile/dsa-prefill-trtllm-m4096-pdl-off-20260722/reports/full-pdl-off-m4096.ncu-rep),
  [`source-pdl-off-m4096.ncu-rep`](../../profile/dsa-prefill-trtllm-m4096-pdl-off-20260722/reports/source-pdl-off-m4096.ncu-rep),
  [`nsys-pdl-off-m4096-fullapp.nsys-rep`](../../profile/dsa-prefill-trtllm-m4096-pdl-off-20260722/reports/nsys-pdl-off-m4096-fullapp.nsys-rep)

## Attempt 3 — fail-closed SGLang integration of PDL-off

- **Hypothesis:** integrate the only measured call option behind exact static
  and dynamic ABI guards to measure its true Python dispatch cost and preserve
  stock behavior for every unsupported bucket.
- **Source delta:** SGLang commit
  `b03db3f648f9db5b9264638716d20adacc510d6e` added a pure exact-shape
  predicate and guarded the call on model architecture, TRT-LLM prefill,
  SM100, FP8 cache/store, page/head dimensions, top-k, TP1/CP1/DP8, eager
  prefill, explicit operator allowlist, and M4096. Any mismatch returned
  `None`, preserving FlashInfer's stock behavior.
- **Build/import:** this was a Python-only SGLang call-site change; no installed
  package was overwritten and no CUDA binary was rebuilt. Runs resolved SGLang
  from the isolated worktree and FlashInfer 0.6.12 from the repository venv.
- **Tests:** `git diff --check` and `py_compile` passed. The environment lacked
  `pytest`; all 11 functions in
  `test/registered/kernels/test_glm52_opt_registry.py` were invoked directly and
  passed, including fail-closed environment and shape-mismatch matrices.
- **Correctness:** the same mandatory runner comparison passed before each
  persisted paired result.
- **Paired result:** three authoritative 30-pair isolated-worktree runs:

  | Run | Reference p50 (ms) | Candidate p50 (ms) | Paired p50 speedup |
  |---|---:|---:|---:|
  | [`source_trial_pdl_off_01.json`](source_trial_pdl_off_01.json) | 0.861072 | 0.864432 | 0.997334x |
  | [`source_trial_pdl_off_02.json`](source_trial_pdl_off_02.json) | 0.863184 | 0.865664 | 0.997245x |
  | [`source_trial_pdl_off_03.json`](source_trial_pdl_off_03.json) | 0.870720 | 0.872016 | 0.995047x |

  Across all 90 pairs, pooled p50 is 0.996817x, p10 is 0.987667x, and p90 is
  1.004250x: a 0.318% pooled regression, not a win.
- **Risk:** the added host-side predicate is on the timed eager path, and PDL-off
  remains unvalidated for full-region overlap.
- **Decision:** reject and remove the policy from the final tree.
- **Rollback:** SGLang commit
  `5a444f66cf5764d2d76003a3a4c4631af152a253` reverts the entire trial commit.

## Measurement-harness correction

An initial candidate probe returned a `TaskResult` instance from a different
module identity, which the runner wrapped as a nested output and rejected. No
valid latency artifact was produced. The candidate was corrected to return the
output tensor directly before any cited measurement. This was a harness adapter
bug, not a kernel result.

## Final enable/fallback policy

No DSA prefill optimization bucket is enabled. The final SGLang tree is the
explicit rollback commit above, the serving reference remains
`SGLANG_GLM52_OPT=0`, and the stock FlashInfer/TRT-LLM generated call remains
active for every shape, ABI, topology, and graph mode. The PDL-off candidate and
source commit are retained only as reproducible negative evidence.
