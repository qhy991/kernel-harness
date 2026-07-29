# A1 DeepGEMM mechanism card: exact-divisor M256 tile

## Scope and source basis

- Promotional bucket only: rank-local attention `o_proj` prefill
  `M=4096, N=6144, K=16384`.
- Source basis: the byte-reproduced current production DeepGEMM source at
  upstream commit `731e7c7a97d269e4b9f482ea18d0e709a948f293`.
- One mechanism only: change the cooperative swap-AB M tile from 240 to 256
  for the exact target descriptor.
- Preserve `swap_ab=true`, `block_n=128`, `block_k=128`,
  `cluster_m=1`, `cluster_n=2`, six pipeline stages, 148 SMs, PDL, the
  quantizer, packed UE8M0 scale ABI, output allocation/storage, stream, and
  every non-target dispatch.

## Evidence and hypothesis

The current heuristic selects `240x128x128`, cluster `1x2`, with 864 CTA
tiles: `ceil(4096/240) * ceil(6144/128) = 18 * 48`. At 148 SMs this is six
waves with 124 tiles in the final wave.

The adjacent legal six-stage tile `256x128x128` exactly divides M and reduces
the launch to 768 tiles: `16 * 48`. It remains six waves, but only 28 tiles
occupy the final wave. The hypothesis is that eliminating partial M tiles and
11.1% of tile-level scheduler/epilogue work can offset that shorter last wave.
The explicit counter-hypothesis is that the 28-tile tail dominates and causes
a measurable regression; this is why the route is a bounded experiment rather
than a presumed promotion.

No direct/swap change, cluster change, stage change, SM-count change, PDL
change, compiled-dimension change, scale transform, helper launch, adapter,
allocation, or wrapper optimization is part of this experiment.

## Predicted binary and resource evidence

- The final kernel must still contain `tcgen05.mma.cta_group::2` in source/PTX
  and `UTCQMMA.2CTA` in SASS.
- Launch metadata must still prove a real two-CTA `1x2` cluster and two-SM
  TMEM; there must be no helper launch.
- TMA load/store instruction classes should remain present. Static counts may
  change because the template tile changes.
- Six stages and dynamic shared-memory feasibility must remain explicit.
  Registers, spills, stack, local memory, static shared memory, and dynamic
  shared memory will be compared against current stock after final linking;
  any spill or unexpected helper kernel is a rejection.

## Measurement and stopping rule

1. Build the source-isolated candidate through the scheduler wrapper with
   task-local caches.
2. Prove exact descriptor selection, launch geometry, source/PTX/SASS,
   `UTCQMMA.2CTA`, TMEM, TMA, resources, and absence of a helper launch.
3. Run a short leaf probe only after correctness and binary checks.
4. If the candidate is outside the plan's eligibility envelope or regresses
   materially, stop this mechanism. A refinement is allowed only if a concrete
   profiler question justifies it; none is assumed in advance.
5. Any promotion still requires the full same-process 3x10, AB/BA,
   order-balanced and pooled estimators at leaf, `Fp8LinearMethod.apply`, and
   containing eager `o_proj`/row-parallel boundaries, each at least 1.03, plus
   required graph liveness/performance gates.

## Observed disposition

`M256` is compile-ineligible and was never timed. The exact configuration
reached the intended `256x128x128`, `1x2`, six-stage recipe with 214,828 bytes
of dynamic shared memory, but NVCC rejected the instantiated kernel:

```text
static assertion failed with "Too many tensor memory columns"
kNumCols=524
```

The stock legality bound is `2 * umma_n + tmem_sf_cols <= 512`. For this
swap-AB tile, `2 * 256 + (256 / 32 + 128 / 32) = 524`. The descriptor-local
early return had intentionally isolated the experiment but bypassed the
enumerator's legality filter, exposing why `M256` is absent from the stock
candidate set. This route stops at compile feasibility, with no profiler or
refinement.

The first standalone probe also stopped before CUDA import because its module
path bootstrap was incomplete. A second probe was interrupted when the stock
SGLang precompile policy attempted its full M sweep; no candidate kernel or
timing was reached. The corrected third probe explicitly disabled only that
out-of-band precompile session and produced the compile-feasibility result
above.
