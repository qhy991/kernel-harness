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
- Correctness: all fixed, zero/ramp, and block-boundary masks match stock
  exactly for valid rows; anomaly count and calc-diff are zero. Direct eager,
  direct graph, SGLang eager/graph dispatch, return-value preservation, and
  unsupported-M fallback pass for all four plan/current-source buckets.
- Paired W13 result: median-of-three speedups are 1.082041 (plan M16),
  1.076218 (plan M32), 1.083370 (current-source M16/expected-M5), and
  1.082451 (current-source M32/expected-M9). All 12 individual trials cross
  the 3% median gate.
- Containing local compute region: CUDA-graph median-of-three speedups are
  1.043216, 1.040348, 1.036834, and 1.036621 in the same bucket order, with
  all graph trials correct and above 3%. Eager medians are 1.035622,
  1.035979, 1.027140, and 1.037285; the current-source M16 bucket and one plan
  M16 trial do not consistently clear 3%, so they are not described as stable
  eager wins.
- PTXAS/SASS result: stock and overlay both use 36 registers and 9 barriers.
  Static SASS falls from 1,416 to 1,152 instructions; `UTMASTG.2D` falls
  16→4, `LDTM.16` 32→8, and `STSM.16.MT88.4` 16→4. NCU dynamic counters are
  consistent with a smaller output/data footprint rather than fewer tensor
  instructions. For M16/M32, NCU kernel duration changes
  136.096→126.976 us (1.071825x) and 136.608→129.696 us (1.053294x).
  TMA-store instructions and bytes fall 16,384→4,096 and
  33.554432→8.388608 MB in both buckets; global TMA-load volume falls
  1,220.542→913.833984 MB. Dynamic UTCMMA and TMA-load instruction counts
  remain unchanged. Registers remain 36/thread, spills remain zero, and
  dynamic shared memory rises 213.804→223.020 KB/block.
- Nsys result: each named `glm52_w13_profile` range projects to exactly one
  W13 kernel. The single-trace projected GPU time changes
  133.983→126.303 us (1.060806x) for M16 and 133.983→126.655 us
  (1.057858x) for M32. These traces corroborate attribution; the alternating
  median-of-three tables above remain the performance gate.
- Decision: retain as an opt-in diagnostic implementation only. The clean
  kernel and graph-region results justify external EP8 acceptance, but cannot
  replace that gate.
- Risk: smaller block-M changes pipeline stages and scheduling; containing
  region and exact graph replay must agree with the isolated GEMM result.
- Rollback: stock is the default and the pinned loader rejects every other
  artifact ID.

## 6. CLC/persistent scheduler rewrite

- Hypothesis: dynamic CLC work distribution might reduce grouped-GEMM tail
  underfill.
- Baseline evidence: DeepGEMM already launches 148 persistent CTAs. Both
  block-M choices produce 1,024 expert/N tiles, seven waves, and 136 active
  CTAs in the last wave according to the printed clean heuristic record.
- Delta: none.
- Outcome: abandoned before implementation.
- Why: changing block-M attacks fourfold padded work inside each expert tile,
  while CLC would not change this geometry's tile count and has little last-wave
  slack to recover.
- Risk: a new scheduler would expand the correctness and graph surface without
  evidence that scheduling is the binding loss.

## 7. Nsys NVTX capture-range mode

- Hypothesis: restrict Nsys collection to the single named W13 NVTX range.
- Delta: `--capture-range=nvtx` with `--nvtx-capture=glm52_w13_profile`.
- Outcome: error; preserved as `raw/failed_nsys_capture_range_stock_m16_*`.
- Why: this installed Nsys build completed the target call but emitted “No
  reports were generated,” so the stats input did not exist.
- Decision: rerun whole-process tracing (two calls: one warmup plus one target)
  and distinguish stock/overlay by their block-M-specialized kernel names.

## 8. First EP4 full-region attempt

- Hypothesis: run the lower-level EP4 dispatch → W13 → SwiGLU/quant → W2 →
  combine diagnostic before requesting external EP8 acceptance.
- Baseline evidence: the first EP4 dispatch and combine component baselines
  completed and were persisted under `raw/ep4`.
- Outcome: error during the first full-region reference call.
- Why: DeepEP returned an `EventOverlap` wrapper whose inner event was `None`
  for the synchronous `async_finish=False` combine. The diagnostic runner
  tested only the wrapper and called `current_stream_wait()`, which asserted.
- Delta for retry: wait only when the wrapper contains an actual event; keep
  the original partial directory and write the retry to a separately named
  directory.
- Retry result: all three persisted reference/candidate comparisons pass
  correctness. EP4 full-region trial speedups are
  1.036075/1.042383/1.030504 for M16 (median 1.036075) and
  1.052279/1.046819/1.046616 for M32 (median 1.046819); every trial crosses
  the 3% median gate.
- Decision: successful diagnostic only. The workload is eager/no-overlap,
  E64/slab512, and expected-M 3/5 on EP4; it cannot validate graph replay with
  active overlap or substitute for E32/slab1024 EP8 acceptance.
- Risk: component dispatch/combine baselines are visibly noisy, and the
  diagnostic-harness synchronization fix is not a kernel optimization.

## Promotion boundary

Even if attempt 5 wins the isolated W13 and local compute region, this
four-GPU/no-checkpoint host cannot run the required EP8 complete server path.
EP4 results are diagnostic only. The final disposition therefore remains
no-replacement unless the full eight-rank MoE region and server acceptance are
later executed unchanged on suitable infrastructure.
