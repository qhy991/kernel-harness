# Task 09 final report

## Outcome

`no-replacement`; production remains stock and default off. No Task 09 source
was added to SGLang.

The exact bucket was the standalone sparse-layer shared-expert down projection:

```text
M=4096, N=6144, K=2048
FP8 E4M3 activation and weight
packed int32 UE8M0 K128 scales
caller-owned BF16 output
production PDL=true
prefill eager
```

This is not routed/grouped MoE W2 and no grouped result was relabeled.

## Deciding evidence

- Four stock-vs-stock boundaries—leaf, BF16 apply, complete shared MLP, and
  local merge—were neutral in every estimator of all three 50-pair series.
- DeepGEMM `compiled_dims="nk"` reached only
  `0.993870–1.005944x` pooled; `compiled_dims="mnk"` reached
  `0.998811–1.008336x` pooled. Neither had a series where all four estimators
  reached 1.03.
- The two genuine CUTLASS 4.2.1 two-SM variants reached only
  `0.335042–0.344414x` and `0.588894–0.607983x` pooled, respectively.
- The exact measured module passed the full correctness, fault, immutability,
  nondefault-stream, independent graph, downstream-merge, PTX/SASS, resource,
  and cluster checks.
- The authoritative CUTLASS paired series and the Nsys capture ran in one
  scheduler-wrapper invocation on physical UUID
  `GPU-30b619de-87f2-1862-0d07-a595da8fe417`. Nsys is qualitative only; its
  projected medians also show the B1 leaf and containing local region slower.

The leaf veto makes candidate apply, complete-region, and production-overlap
performance ineligible. Graph timing is nonpromotional because the frozen MLA
prefill route is eager. No NCU refinement was run: the best B1 result was far
outside the plan's within-3% refinement window and Nsys did not create a
promotion question.

## Local closure and external limit

All locally applicable correctness, graph-liveness, binary, raw-pair audit,
and profiler-evidence gates passed. The host has four B200s and no
`zai-org/GLM-5.2-FP8` checkpoint, so checkpoint-backed TP8/DP8/EP8 DeepEP
overlap was not run. That absence is not the terminal blocker: local mandatory
performance already failed, so the result is `no-replacement`, not
`external-acceptance-candidate`.

`SOURCE_PROVENANCE.json` binds clean measurement commits and candidate hashes.
`FINAL_MANIFEST.json` and `SHA256SUMS` close the evidence bundle.
