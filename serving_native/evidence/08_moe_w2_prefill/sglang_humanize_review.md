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

## Measurement closure and remaining external questions

Local runtime/API/JIT questions are closed:

- The pinned DeepGEMM build exposes the PSUM arguments and successfully JITs
  both B200 E1 and E5 specializations through the unchanged SGLang execution
  hook. Fresh lineinfo cache, symbol, and cubin-resource provenance are
  preserved.
- Valid rows consumed by `ep_gather` pass correctness for every measured PSUM
  variant. The primary locked result is 0.336816 -> 0.316400 ms with a
  1.064482x paired median and 1.059181–1.065541x p10–p90. All identity controls
  remain near 1.0x.
- Nsys kernel medians are 332.159 -> 311.967 us. NCU measures
  331.296 -> 313.312 us and attributes the shift to fewer row-layout/global
  loads, less tail/output work, and less long-scoreboard waiting, not an
  occupancy increase. The profiled runner's 1.257x event ratio is explicitly
  rejected as queue-state contamination.
- A pinned stock overlay passed synchronous eager normal dispatch/combine
  identity checks on EP4. This validates only the diagnostic API lane.

Production questions remain external: retain scatter endpoints without an
adapter, validate all output-gap semantics, precompile live dynamic shapes,
preserve graph/stream/signal/overlap behavior, and pass the checkpoint-derived
EP8 full region plus SGLang end-to-end gate. The wrapper therefore remains an
inert opt-in boundary and no production caller is changed.

CPU evidence: all 10 functions in `test_glm52_opt_registry.py` passed through
the repository venv; changed files passed `py_compile` and `git diff --check`.
Locked GPU evidence includes strict component validation, Nsys/NCU reports,
the corrected EP4 retry, the 40-workload selftest, and the configured harness
verifier. None substitutes for the unavailable eight-rank acceptance lane.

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
