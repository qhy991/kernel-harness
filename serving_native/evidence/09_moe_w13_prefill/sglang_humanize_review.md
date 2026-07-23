# Maintainer-style review of the SGLang W13 probe

## Comprehension

- The change touches the generic contiguous DeepGEMM wrapper and one
  goal-specific CPU test.
- Existing callers retain the same positional API and forward no new keyword
  arguments.
- An explicit caller may select DeepGEMM's upstream PSUM layout, output-gap
  policy, expected-M heuristic, or compile dimensions.
- There is no environment flag, registry entry, or production dispatch change;
  stock behavior remains active.

```mermaid
flowchart TD
    A["DeepGemmMoeRunner._run_contiguous_gemm"] --> B["grouped_gemm_nt_f8f8bf16_contig"]
    X["Explicit serving-native experiment"] --> B
    B --> C["_sanity_check_input"]
    C --> D{"Non-default compile dimensions?"}
    D -->|"yes"| E["Forward compiled_dims"]:::changed
    D -->|"no"| F["Keep upstream default"]
    E --> G{"PSUM explicitly requested?"}
    F --> G
    G -->|"yes"| H["Forward PSUM, gap, expected-M controls"]:::changed
    G -->|"no"| I["Forward no new layout kwargs"]:::changed
    H --> J["deep_gemm.m_grouped_fp8_gemm_nt_contiguous"]
    I --> J
    L["Legend: dashed border = modified by this change"]:::changed
    classDef changed stroke-dasharray:5 5,stroke-width:2px;
```

The production MoE runner enters the unchanged wrapper with its row-wise
`m_indices`, so both new branches take their default arms and DeepGEMM receives
the same empty keyword dictionary as before. Only the explicit benchmark
candidate passes the 32-element endpoint layout and selects the changed PSUM
arm. DeepGEMM remains the owner of device dispatch and layout validation.

## Historical review synthesis

The mandatory path-specific sweep scanned 32,639 human review episodes and
matched two threads across two PRs. The closest substantive precedent is PR
#9660: reviewers asked that overlap/event policy remain above the generic GEMM
wrapper rather than making the wrapper own MoE-specific runtime behavior.

Because the path-specific set had no non-inline discussion, two additional
exhaustive sweeps covered conversation and review-submission evidence:

- 575 conversation episodes across 575 PRs for DeepGEMM/grouped-GEMM/FP8/CUDA
  graph terms;
- 252 review-submission episodes across 252 PRs for the same risk surface.

Recurring maintainer expectations were:

1. preserve the exact quantization and grouped layout instead of comparing a
   mathematically similar kernel;
2. provide accuracy plus hardware/shape-specific benchmark commands and
   results;
3. test CUDA graph and distributed topology explicitly;
4. keep fallback behavior and scope model/backend enablement narrowly;
5. avoid hiding communication, overlap, or event ownership inside a general
   kernel wrapper.

This review also used the GLM5/5.1 PR-history query and the B200 grouped-GEMM
KernelWiki evidence already recorded in
`serving_native/history/model-pr-history-09-moe-w13-prefill.md`.

## Findings

No merge-blocking source defect was found in the opt-in wrapper change.

- API compatibility: the new arguments are keyword-only, and a test asserts
  that a stock call forwards `{}`. Existing callers at both W13 and W2 sites
  need no change.
- Ownership: the wrapper only forwards generic DeepGEMM controls. It does not
  record events, allocate layouts, read routing state, or decide production
  enablement, consistent with the PR #9660 precedent.
- Version safety: stock calls do not require a newer DeepGEMM signature. The
  external experiment introspects support and fails closed before timing.
- Layout safety: the experiment verifies tensor shapes, strides, dtypes,
  devices, alignment, recipes, PDL, and endpoint length; DeepGEMM performs its
  own host assertions as a second boundary.
- Fallback: no SGLang caller requests PSUM, so the exact production path
  remains stock until a later, separately reviewed integration change.

## Residual risks and missing evidence

The code is intentionally not production-ready. The main residual risk is not
the wrapper API; it is whether retaining `expert_start_loc` and selecting PSUM
inside the real normal-DeepEP path preserves CUDA graph, stream, overlap,
output-gap, and following-stage semantics. The B200 packed-ABI component gate,
paired Nsys, and source-mapped NCU evidence have since passed and are preserved
by this goal. Still required before promotion:

- checkpoint-derived TP8/DP8/EP8 routing capture;
- full dispatch/W13/SwiGLU/W2/combine graph and overlap validation;
- end-to-end SGLang accuracy and performance.

The CPU forwarding test is proportionate for this opt-in plumbing, but it is
not evidence for any of those runtime requirements. Until they pass, the
review recommendation is to retain the wrapper controls only as experimental
plumbing and leave production dispatch unchanged.

## Corpus queries

```text
paths:
  python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py
  test/registered/kernels/test_glm52_opt_registry.py
queries:
  grouped gemm, deepgemm, fp8, moe, cuda graph, fallback, benchmark
follow-up kinds:
  pr_conversation
  review_submission
```
