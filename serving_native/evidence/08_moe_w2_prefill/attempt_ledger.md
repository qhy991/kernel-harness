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
  hook as the reference, with fixture-constructed cumulative endpoints matching
  the normal `ep_scatter` contract, `use_psum_layout=True`, packed scales,
  `compiled_dims=nk`, no zero-padding output, and expected M heuristic 1024.
  No timed allocation, pack, copy, host read, or synchronization is introduced.
  Retaining and forwarding the real scatter tensor remains an unvalidated
  production integration requirement.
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
- Measurement: all four variants passed valid-row correctness and the strict
  ABI/hash/statistics preflight. Locked 10-repeat results were:

  | Variant | Raw result | reference/candidate p50 | paired p50 (p10–p90) |
  |---|---|---:|---:|
  | primary: expected M 1024, `nk`, no gap zeroing | [JSON](experiments/moe_w2_contig_psum_probe.json) | 0.336816/0.316400 ms | 1.064482x (1.059181–1.065541x) |
  | expected M unset | [JSON](experiments/moe_w2_contig_psum_expected_none_probe.json) | 0.336960/0.316624 ms | 1.064358x (1.058173–1.071949x) |
  | `compiled_dims=mnk` | [JSON](experiments/moe_w2_contig_psum_mnk_probe.json) | 0.336816/0.316448 ms | 1.064222x (1.059469–1.064967x) |
  | zero output gaps | [JSON](experiments/moe_w2_contig_psum_zero_padding_probe.json) | 0.336880/0.319440 ms | 1.054704x (1.050629–1.060917x) |

- Noise floor: the three identity paired medians were 0.999100x, 0.999715x,
  and 1.000713x. Their robust p10/p90 union was 0.995168–1.003704x. Every
  PSUM p10 is above 1.0506x, so the PSUM effect is outside the measured identity
  noise. Full extrema are not used because first-pair outliers are present.
- Profiler delta: Nsight Compute measures the selected kernel at
  331.296 -> 313.312 us (1.057400x). Input TMA bytes and M-tile count are
  unchanged; scalar/global loads fall 264000 -> 31006, UTCQMMA/TMEM/output-TMA
  work falls 5.545%, DRAM reads fall 23.641%, and long-scoreboard-per-issue
  falls 6.312 -> 4.070. Registers rise 38 -> 50 without a residency loss or
  spill. The complete six-dimension analysis is
  `profile/moe-w2-prefill-psum-vs-stock-20260722b/REPORT.md`.
- Interpretation: the top three PSUM distributions overlap and their median
  separation is smaller than the identity-median span. Neither expected M nor
  `compiled_dims=mnk` explains the gain. Zero-gap writes add about 3.04 us to
  the displayed candidate median and are directionally slower, but its
  distribution still overlaps primary. Correctness does not establish general
  output-gap semantics.
- Decision: keep the simplest `nk`, expected-M-1024, no-gap-zeroing variant as
  the primary development candidate, but do not integrate or enable it. The
  production caller would still need to retain scatter endpoints without an
  adapter and pass live EP8 region, graph/overlap, full-output, and end-to-end
  gates. Stock row-wise contiguous W2 remains active.

## Bounded controls executed

1. Three identity-candidate paired baselines established the local noise floor.
2. The primary PSUM variant passed the 3% component gate.
3. Removing the expected-M hint was effectively neutral.
4. Enabling output-gap zeroing was directionally slower.
5. `compiled_dims=mnk` was effectively neutral and retains dynamic-M
   precompilation risk, so it is not selected.
6. PDL-off and physical-SM-minus-{2,4} controls were not run. They were
   conditional on PSUM failing, and these process-global settings are not a
   safely deployable per-call policy on concurrent production streams.

## Preserved validation failures

- Immutable campaign `20260722a` has component/profile/selftest/verifier status
  0 and EP4 status 1. Its first synchronous DeepEP reference call returned an
  `EventOverlap` wrapper with no inner event; the diagnostic runner incorrectly
  called `current_stream_wait()` despite `async_finish=False`, raising before
  candidate correctness or timing. The log and manifest are retained at
  [ep4_campaign.log](ep4_campaign.log) and
  [locked_campaign_manifest.txt](locked_campaign_manifest.txt).
- Commit `6180228` waits only for asynchronous completion and fails closed when
  an asynchronous call lacks a real event. The clean retry under
  [ep4_retry_20260722b](ep4_retry_20260722b/) passed six EP4 identity results,
  selftest, and the configured verifier. This validates the diagnostic harness,
  not the PSUM candidate or the full MoE region.
- Profile analysis `moe-w2-prefill-psum-vs-stock-20260722a` failed its strict
  assertion because optional base-utilization PM instance series were absent.
  It is preserved. Validated analysis `...20260722b` records the unavailable
  series explicitly while retaining real WarpStates PM series; no base-PM
  timeline claim is made.
