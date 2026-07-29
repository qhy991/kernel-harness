# A1 DeepGEMM mechanism card: exact-call 146-CTA useful-cluster ownership

## Scope and source basis

- Promotional bucket only: rank-local attention `o_proj` prefill
  `M=4096, N=6144, K=16384`.
- Source basis: current production DeepGEMM commit
  `731e7c7a97d269e4b9f482ea18d0e709a948f293`.
- One mechanism only: launch 146 persistent CTAs (73 two-CTA clusters) for
  this exact descriptor while the process-global device policy remains
  PDL=true and 148 SMs.
- Preserve the stock `swap_ab=true`, `240x128x128` tile, `1x2` cluster,
  K128 packed-scale semantics, six stages, quantizer, output, and every
  non-target configuration.

This is not the historical 148-to-144 experiment. It does not call
`set_num_sms`, mutate shared runtime state, select 144 SMs, or affect another
descriptor. It is the exact-call useful-cluster mechanism explicitly allowed
by the Task-05 plan.

## Evidence and hypothesis

The stock logical grid contains 864 tiles. With 148 persistent CTAs, its six
waves leave 124 useful CTA assignments in the last wave. The only even
non-144 count below 148 that preserves six waves is 146; it leaves 134 useful
assignments in the last wave while reserving one physical two-SM cluster.

The hypothesis is that reducing the persistent ownership set from 74 to 73
clusters improves the CLC/tail assignment balance enough to offset the idle
cluster. The counter-hypothesis is strong: both policies still have a
six-tile critical path, so the change may be neutral or slightly slower.
That makes this a bounded mechanism test, not a presumed win.

## Predicted binary and resource evidence

- Kernel identity changes only in the exact-call `kNumSMs` template value,
  148 to 146, and corresponding scheduler immediates.
- Launch geometry must be 146 CTAs arranged as 73 actual two-CTA `1x2`
  clusters on a physical 148-SM GPU.
- Source/PTX must retain `tcgen05.mma.cta_group::2`; final SASS must retain
  `UTCQMMA.2CTA`.
- The six-stage 208,684-byte dynamic shared-memory recipe, TMEM footprint,
  TMA instruction classes, registers, spills, stack, local memory, and
  occupancy are expected to match stock except for scheduler-immediate
  effects. Any helper launch or external work is a rejection.
- `deep_gemm.get_num_sms()` must report 148 before and after candidate use,
  and the stock module in the same process must remain at 148.

## Measurement and stopping rule

Compile and prove correctness/binary/topology before a short leaf probe.
If correct and within 3% of stock, the route is eligible for full eager
boundaries or for at most two refinements justified by a concrete profiler
question. A material regression stops it. Promotion still requires every
per-series pooled, order-balanced, AB, and BA estimator at leaf, apply, and
containing eager boundaries to be at least 1.03, plus graph liveness and all
remaining gates.

## Observed disposition

The exact descriptor compiled and ran correctly. The candidate launch is 146
CTAs in 73 physical two-CTA clusters while both the stock and candidate
process-global DeepGEMM policies remain PDL=true and 148 SMs. The captured
candidate graph contains exactly one kernel node with grid `[146,1,1]`, block
`[256,1,1]`, cluster `[2,1,1]`, and 208,684 bytes of dynamic shared memory; it
passes mutation, poison, stable-pointer, non-default-stream, and exact-replay
liveness checks with zero fallback or reference delegation.

Final-binary evidence is also conclusive:

- PTX contains 90 `tcgen05.mma.cta_group::2` instructions and
  `tcgen05.alloc.cta_group::2`.
- Final SASS contains 90 `UTCQMMA.2CTA`, 22 `UTMALDG`, and 4 `UTMASTG`
  instructions.
- The ELF records `AT_ENTRY_FRAGMENT_TMEM_CTA2_V2` and
  `EIATTR_TCGEN05_2CTA_USED`.
- Resource usage remains 42 registers, zero stack, zero local memory, 1,024
  bytes static shared memory, and 208,684 bytes dynamic shared memory. The
  stock/candidate SASS difference is confined to the 148-to-146 scheduler
  immediates and symbol name.

The authoritative eager leaf measurement is `VALID_NON_WIN`. Across three
order-balanced 10-pair series, the minimum of the required pooled,
order-balanced, AB, and BA estimators is respectively:

- series 1: 0.980459
- series 2: 0.993494
- series 3: 0.986920

No series reaches the required 1.03 floor. A diagnostic captured-graph run is
also a non-win. Because the mechanism changes no datapath instruction,
resource count, tile, stage, TMA policy, or epilogue—and the only final-binary
change is the scheduler-count immediate—there is no concrete profiler
question that could justify an A2 refinement. The route therefore stops here
without invoking NCU and without spending either optional refinement.
