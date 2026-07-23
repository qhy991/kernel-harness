# W13 source-optimization attempt ledger

Only `fp8_clean_overlay_*` files may support the final packed-FP8 source
attribution. Earlier positive measurements are retained below because deleting a
failed or confounded experiment would erase useful evidence.

## 1. Retired separate gate projection

- Hypothesis: reuse the frozen `glm52/moe_gate_proj_decode` task as the
  production target.
- Baseline evidence: its generated problem is E8, N2048, float32 block scales,
  and `expected_m=128`; the current serving path is fused E32 W13, N4096, with
  packed `int32` UE8M0 scales and expected-M 4/5 or 8/9.
- Delta: none.
- Outcome: abandoned before measurement.
- Why: it omits half of W13 and does not exercise the production ABI, so even a
  large score cannot satisfy this goal.
- Rollback: none required.

## 2. Unkeyed NVFP4 block-M policy sweep

- Hypothesis: smaller masked-grouped block-M values reduce padded tiny-row work.
- Baseline evidence: stock reports block-M 128 while the masks sum to 128/256
  assignments across 32 experts.
- Delta: swept block-M 32/64/96/128 at 148 SMs using an early policy candidate.
- Expected effect: reduce output stores and tensor instructions as block-M
  falls.
- Measured result: persisted files `raw/nvfp4_policy_bm*.json` span mixed
  per-config speedups; three of four configurations crossed 3% for each M
  bucket, but the compiled kernel key did not encode the policy.
- Correctness: the individual harness runs passed.
- Outcome: abandoned.
- Why: process-local JIT cache aliasing caused later configurations to reuse the
  first compiled specialization, so the sweep did not identify which policy was
  measured.
- Risk: promoting it would turn cache order into production behavior.
- Rollback: the candidate was never integrated.

## 3. Keyed NVFP4 policy sweep

- Hypothesis: add the missing cache key and repeat the block-M sweep.
- Delta: keyed block-M 32/64/96/128 specializations.
- Measured result: persisted `raw/nvfp4_policy_keyed_*.json` separated the
  specializations, but the source tree also carried compiled-dimension and
  scale-pack experiments relative to installed DeepGEMM 0.1.4.
- Correctness: the individual harness runs passed.
- Outcome: abandoned.
- Why: it removed cache aliasing but still could not attribute the result to one
  device-code change against the stock package.
- Risk: NVFP4 is also auxiliary to the plan's packed-FP8 contract.
- Rollback: the candidate was never integrated.

## 4. Vendored-fork block-M 32 overlay

- Hypothesis: select block-M 32 for masked grouped decode while keeping stock at
  block-M 128.
- Delta: initial overlay from the existing vendored DeepGEMM tree.
- Expected PTX/SASS effect: fewer masked tile iterations, tensor instructions,
  and output stores without additional registers or spills.
- Correctness: exact valid-row equality, padded/masked cases, graph replay,
  SGLang dispatch, return values, and fallback checks passed in
  `raw/fp8_overlay_semantics.json`.
- Paired result: median-of-three speedups were 1.051576 (plan M16), 1.056588
  (plan M32), 1.056491 (current-source M16/expected-M5), and 1.053625
  (current-source M32/expected-M9); all 12 individual trials crossed 3%.
- Profiler result: the auxiliary NVFP4 NCU pair reduced the captured kernel
  from block-M 128 to 32 and showed the expected reduction in tensor/store work.
- Outcome: superseded; excluded from final attribution.
- Why: a file-by-file audit found additional disabled experimental code in the
  vendored base, so this was not a one-delta comparison with installed
  DeepGEMM 0.1.4.
- Risk: a positive result could have depended on unreviewed source drift.
- Rollback: overlay ID
  `a674bcf69df64d26d0144098a66920360d2f66f3` is not accepted by the final
  loader.

## 5. Clean v0.1.4 masked-alignment variant

- Hypothesis: for `MGroupedMasked` only, derive contiguous-layout alignment from
  `expected_m`; leave contiguous and partial-sum layouts on the stock global
  alignment.
- Baseline evidence: installed `sgl-deep-gemm==0.1.4` matches upstream
  `731e7c7a97d269e4b9f482ea18d0e709a948f293`; stock selects block-M 128.
- Exact delta: one device hunk in
  `csrc/jit_kernels/heuristics/sm100.hpp`, commit
  `a674bcf69df64d26d0144098a66920360d2f66f3`.
- Expected PTX/SASS effect: block-M 32 for expected-M 4/5/8/9, reduced
  expert-tail tensor/store work, unchanged register/spill class.
- Correctness, paired result, profiler delta, and decision: pending the
  serialized `fp8_clean_overlay_*` campaign.
- Risk: smaller block-M changes pipeline stages and scheduling; containing
  region and exact graph replay must agree with the isolated GEMM result.
- Rollback: stock is the default and the pinned loader rejects every other
  artifact ID.

## Promotion boundary

Even if attempt 5 wins the isolated W13 and local compute region, this
four-GPU/no-checkpoint host cannot run the required EP8 complete server path.
EP4 results are diagnostic only. The final disposition therefore remains
no-replacement unless the full eight-rank MoE region and server acceptance are
later executed unchanged on suitable infrastructure.
