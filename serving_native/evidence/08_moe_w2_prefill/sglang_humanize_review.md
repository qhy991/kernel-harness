# SGLang maintainer-style review: opt-in contiguous-grouped PSUM controls

## Change comprehension

- `grouped_gemm_nt_f8f8bf16_contig` in
  `python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py` remains the normal
  DeepEP contiguous grouped-GEMM entrypoint used by both W13 and W2.
- The wrapper adds keyword-only DeepGEMM controls for compiled dimensions and
  the library-native PSUM layout. The controls are inert unless a caller opts in.
- The production/default call still constructs no new keyword arguments and
  reaches `deep_gemm.m_grouped_fp8_gemm_nt_contiguous` with the same row layout
  and `{}` kwargs as before.
- `test/registered/kernels/test_glm52_opt_registry.py` stubs the DeepGEMM call
  and execution hook, then proves both the unchanged default boundary and the
  exact opt-in keyword mapping without requiring a GPU.

```mermaid
flowchart TD
    A["DeepGemmMoeRunner._run_contiguous_gemm"] --> B["grouped_gemm_nt_f8f8bf16_contig"]:::changed
    B --> C["Existing input sanity checks and deep_gemm_execution_hook"]
    C --> D{"use_psum_layout"}:::changed
    D -->|"false: stock production call"| E["Pass m_indices and existing recipe kwargs only"]
    D -->|"true: explicit experiment"| F["Pass PSUM endpoints, zero-padding policy, expected M, and optional compiled_dims"]:::changed
    E --> G["deep_gemm.m_grouped_fp8_gemm_nt_contiguous"]
    F --> G
    G --> H["Caller-owned BF16 output"]

    L["Legend: dashed border = added or modified by this change"]:::changed
    classDef changed stroke-dasharray:5 5,stroke-width:2px;
```

The unchanged runner calls the wrapper with `m_indices`; because
`use_psum_layout` defaults to false and `compiled_dims` defaults to `nk`, no new
DeepGEMM kwargs are materialized. An isolated candidate can instead pass the
32-element expert-endpoint tensor already produced by normal `ep_scatter` and
explicitly enable PSUM. Both paths retain the existing compilation/execution
hook and the same DeepGEMM symbol; this patch does not add routing, fallback, or
deployment policy to the generic wrapper.

## Historical review synthesis

The mandatory exact-path sweep scanned all **32,639** corpus threads and matched
**2 threads across 2 PRs**. The only same-file substantive opinion was on PR
#9660: reviewers asked that a generic GEMM wrapper not own higher-level
"down GEMM" overlap/event policy. The other exact-path comment was an API-import
cleanup acknowledgment. A follow-up exhaustive topic sweep scanned the same
32,639 threads and matched **2,140 threads across 1,348 PRs**, including 988 PR
conversations and 109 review submissions. The relevant recurring positions were:

- preserve generic wrapper/API behavior and keep caller-specific policy above it;
- for FP8/grouped-GEMM hot paths, provide exact hardware, shape, precision,
  correctness, and before/after evidence rather than an unscoped speed claim;
- validate JIT/precompile compatibility as well as the live call, since the
  same contiguous entrypoint has historically failed during warmup on new
  Blackwell variants;
- compare against the actual DeepGEMM production baseline and retain a safe
  fallback until distributed accuracy and end-to-end evidence exist.

The direct PSUM drill-down found PR #23756, where the same contiguous entrypoint
and `expected_m_for_psum_layout` appeared in a B300 precompile failure report.
That makes import/JIT provenance and a real launch mandatory evidence here; a
mock-only test cannot close the performance or runtime-compatibility question.

## Findings and resolutions

No remaining CPU-review blocker was found.

- Resolved before measurement: the four new controls are keyword-only, so a
  positional call cannot silently reinterpret an argument as layout policy.
- Resolved before measurement: the GPU-free test asserts that the stock call
  forwards exactly `{}`, while an opt-in call forwards the exact
  `compiled_dims`, PSUM, zero-padding, and expected-M values.
- The patch deliberately does not wire PSUM into `DeepGemmMoeRunner`; stock
  fallback therefore remains active regardless of experimental results.

## Open questions and required evidence

- Does the pinned DeepGEMM build expose all three PSUM parameters at runtime,
  and does its JIT compile the selected B200 variant successfully?
- Is PSUM correct for the captured normal-DeepEP W2 expert histogram when only
  the real rows consumed by `ep_gather` are compared?
- Does it improve paired CUDA-event latency without regressing any repeated
  sample, and what do Nsight Systems/Compute attribute the change to?
- The available host can provide a single-GPU production-ABI component result
  and at most an EP4 diagnostic. EP8 server correctness and end-to-end
  acceptance remain external requirements and cannot be relabeled.

CPU evidence at review time: all 10 functions in
`test_glm52_opt_registry.py` passed through the repository venv; both changed
files passed `py_compile` and `git diff --check`. GPU evidence is intentionally
pending the all-GPU lock.

## Corpus and cross-skill inputs

Exact sweep queries: both touched paths plus `deep_gemm`, `grouped gemm`, `fp8`,
`cuda graph`, `benchmark`, `fallback`, `pytest`, `api compatibility`,
`backward compatibility`, and `production`. Topic sweep queries: `deep_gemm`,
`grouped gemm`, `psum`, `contiguous grouped`, `expected_m`, and `benchmark`.
Follow-up lookups used `use_psum_layout`, `expected_m_for_psum_layout`, and
`ensure_zero_padding`.

Cross-skill evidence came from the GLM-5 model PR history and KernelWiki's
DeepGEMM grouped-GEMM/PSUM material. Those sources directed the experiment to
the normal contiguous W2 path, the existing 128-row alignment contract, and a
library-native PSUM probe rather than a new kernel or a masked-decode path.
