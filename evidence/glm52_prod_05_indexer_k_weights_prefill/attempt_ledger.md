# Attempt ledger

All speedups are the runner-recorded median of interleaved per-pair
`reference_ms / candidate_ms` ratios. Marginal latency medians are descriptive
and are never divided to manufacture a speedup.

The original root-level fused-region campaign used a non-production FP8
`wq_b` and generic RoPE. It is preserved and scoped in
`SUPERSEDED_CAMPAIGN.md`; none of its region, K-before-Q, or post-revert numbers
drive the final decision. Its isolated M4096/N160/K6144 BF16 projection rows
remain valid because that workload never constructs `wq_b` or RoPE.

The authoritative corrected backend campaign ran entirely on physical GPU 1
(`GPU-5b9be10b-5bfc-b658-9b31-f7ae8516dc54`). The preliminary single-stream
campaign ran entirely on physical GPU 2
(`GPU-df8b1d78-b06c-39a2-54f0-66b9fabf3a99`). Every A/B comparison is internal
to one campaign; numbers from those GPUs are not compared to each other.

## Noise control and stock baselines

- Corrected stock-vs-stock identity: isolated 0.982726x (p10 0.900110x,
  p90 1.031888x); fused prepare/store subregion 0.999768x (p10 0.933667x,
  p90 1.067213x),
  60 pairs each.
- Three corrected reference-only subregion medians: 0.135856, 0.140880,
  and 0.137120 ms. These are baseline stability context, not candidate ratios.
- Policy: require at least 1.03x in every repeated paired run. One favorable
  sample or run inside the identity spread is noise.

The corrected Nsys process reports an in-capture CUDA-event latency of
0.885728 ms, 6.29x-6.52x the unprofiled stock medians. Its operation identity,
order, grids, and stream mapping are retained, but its absolute gaps and idle
fraction are not used as an unprofiled bottleneck diagnosis.

## Attempt 1: direct SGLang CuTe-DSL TGV BF16 GEMM

- Hypothesis: the SM100 TGV kernel may improve the low-N
  M4096/N160/K6144 `wk_weights_proj` despite SGLang's normal N>=1024 guard.
- Delta: external `indexer_wk_cutedsl_tgv.py` replaces only the BF16
  projection backend; the corrected BF16 `wq_b`, RoPE, Q/K kernels, cache, and
  stream schedule stay stock.
- Expected effect: reduce the instrumented 17 us narrow projection without
  adapter kernels.
- Correctness: one pre-timing comparison on fixed deterministic inputs passes
  for every run; FP8 Q and FP32 gates use the runner's rtol/atol 2e-2 check,
  while the complete poisoned uint8 cache is byte-exact.
- Corrected paired region results: 0.568669x, 0.567336x, and 0.517108x.
- Risk: overriding the production guard would create a severe regression.
- Decision/rollback: reject; external candidate only, stock dispatch untouched.

## Attempt 2: FlashInfer BF16 library sweep

- Hypothesis: FlashInfer tactic selection may expose a better narrow-N SM100
  kernel before any custom device code is written.
- Delta: external `indexer_wk_flashinfer.py` selects auto, cuBLASLt, cuDNN,
  CUTLASS, or TGV; no packing or caller ABI changes.
- Valid isolated paired results: auto 0.217030x, cuBLASLt 0.109375x, cuDNN
  0.300118x, CUTLASS 0.315262x, and TGV 0.194219x.
- Why no corrected region rerun: every backend is already a decisive isolated
  regression; the direct SGLang TGV path above is the stronger TGV
  implementation and also loses in the corrected region.
- Decision/rollback: reject all variants; no production source changed.

## Attempt 3: direct ATen `torch.mm`

- Hypothesis: direct MM may remove functional-linear spelling overhead while
  reaching the same optimized cuBLAS tactic.
- Delta: external `indexer_wk_torch_mm.py` calls
  `torch.mm(x, weight.t())` through the same `ReplicatedLinear.forward` host
  wrapper as the reference.
- Correctness: all six corrected candidate runs pass Q/gate/full-cache compare.
- Corrected isolated paired results: 0.991200x, 0.981217x, and 0.997276x.
- Corrected fused prepare/store paired results: 1.009863x, 0.980541x, and 0.997941x.
- Profiler: stock and candidate both launch the same four operation classes,
  have zero cross-stream kernel overlap, and differ negligibly in projected
  span (437.056 vs 438.560 us in the matched capture).
- Decision/rollback: reject as neutral-to-slower; external candidate only.

## Attempt 4: preliminary single-stream schedule control

- Hypothesis: because the instrumented Nsight Systems capture observes no
  kernel-on-kernel overlap, the
  stock method's existing `enable_dual_stream=False` path may avoid more stream
  coordination than the nominal overlap saves.
- Delta as measured: external `indexer_single_stream.py` selected
  `enable_dual_stream=False`, but also routed the narrow BF16 projection through
  `_BackendLinearMethod -> torch.nn.functional.linear` instead of the stock
  `UnquantizedLinearMethod`. Device math stayed equivalent; host dispatch was
  not a schedule-only delta.
- Correctness: all three runs pass the fixed-input Q/gate/full-cache check.
- Paired fused prepare/store results: 0.974558x, 1.201739x, and 0.971418x. The lone
  favorable run has p10 0.899827x/p90 1.733630x and is contradicted by two
  regressions.
- Matched profiler delta: projected span grows 402.942 -> 757.310 us (1.879x)
  and host range grows 1072.645 -> 1581.976 us (1.475x). All four kernels
  serialize on the current stream with larger gaps.
- Decision/rollback: exploratory rejection only. Production retains dual stream,
  and the candidate has been corrected to use the exact stock
  `ReplicatedLinear -> UnquantizedLinearMethod` sentinel for the immutable
  schedule-only rerun.

## Archived source trial

SGLang commit `a75a772a2` tried a K-before-Q schedule and commit `2fbd443a1`
reverted it. That experiment ran only with the superseded FP8-wq
reconstruction, so its performance is not fixed-model evidence. It remains in
history as a negative exploratory attempt but is neither cited as a final
benchmark nor left enabled. The final `dsa_indexer.py` is byte-identical to
stock.

## Final decision

No corrected attempt produces a stable >=1.03x paired improvement in the fused
prepare/store subregion. No registry entry, environment switch, shape guard, or
SGLang source change enables a candidate. Because every candidate fails this
necessary inner gate, none proceeds to score/top-k, selected DSA-attention, or
end-to-end acceptance. Stock dual-stream SGLang remains the only production
path and fallback for every bucket.
