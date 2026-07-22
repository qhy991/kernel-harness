# Optimization attempt ledger

## A0 — historical synthetic candidates (rejected as deployment evidence)

- Hypothesis: PDL/compiled-dimension changes or fewer SMs improve the frozen E=8
  masked W2 prefill task.
- Evidence reviewed: archived prose and later remeasurements only; original raw
  result/profiler files are absent.
- Outcome: later E=8 results were approximately neutral; CUDA-graph and reduced-SM
  variants regressed. The task uses f32 scales and masked E=8 geometry.
- Decision: do not reuse its candidate or performance claim for normal EP8
  contiguous W2. It remains diagnostic history only.

## A1 — DeepGEMM PSUM grouped layout (primary)

- Hypothesis: normal DeepEP's 128-row alignment creates expert gaps; passing the
  already-computed final `expert_start_loc` values as DeepGEMM PSUM endpoints can
  reduce variable-M tail/epilogue work and replace per-row group lookups with
  one endpoint per expert.
- Baseline evidence: current `ep_scatter` initializes aligned starts, atomically
  advances once per routed row, then discards the final endpoints. `ep_gather`
  consumes only routed output rows. The provisional EP8 replay has 32982 actual
  versus 35200 aligned rows on its worst rank (the ratio is descriptive fixture
  geometry, not a measured speedup).
- Delta: call stock installed
  `m_grouped_fp8_gemm_nt_contiguous` through the same SGLang wrapper/execution
  hook as the reference, with `use_psum_layout=True`, packed scales,
  `compiled_dims=nk`, no zero-padding output, and expected M heuristic 1024.
  No timed allocation, pack, copy, host read, or synchronization is introduced.
- Expected device effect: use per-group endpoint scheduling and predicate the
  final expert tile/output rather than treating every aligned row as valid. A
  direct read of DeepGEMM's SM100 scheduler shows that PSUM fixes `BLOCK_M` to
  the same 128-row alignment used by DeepEP. Therefore `ceil(raw_m / 128)` is
  exactly `aligned_m / 128` for every expert in this fixture: the probe cannot
  remove a whole M tile, and any gain must come from tail validity/epilogue or
  layout traffic while keeping the same valid-row tensor-core result. This
  bounds the expected headroom before profiling.
- Correctness contract: compare only the per-expert valid slices consumed by
  `ep_gather`; aligned output gaps are intentionally unobservable.
- Risk: endpoints must come from the same scatter invocation; dynamic routing,
  empty experts, output-gap semantics, stream ordering, and graph/TBO behavior
  require containing-region validation.
- Eligibility: the benchmark fails closed unless the full W2 shape/dtype ABI,
  packed int32 scales, CUDA-contiguous 32-entry endpoints, no FP4 recipes, API
  support, and resolved DeepGEMM MK alignment 128 all match.
- Rollback: stock row-wise `m_indices` call remains the reference and fallback.
- Measurement status: pending locked GPU availability.

## Planned bounded controls

1. Three identity-candidate paired baselines to establish noise.
2. PSUM with expected M 1024, zero-padding off (primary).
3. PSUM with no expected-M hint.
4. PSUM with expected M 1024, zero-padding on.
5. Diagnostic-only PSUM `compiled_dims=mnk`; dynamic total M prevents promotion
   without exact shape gating/precompilation.
6. Only if PSUM fails, PDL-off and physical-SM-minus-{2,4} global controls. These
   cannot be promoted as per-call mutations because concurrent streams share them.

Every measured row will be appended with exact raw-result paths, correctness,
paired p50/distribution, profiler delta, risk, and decision.
