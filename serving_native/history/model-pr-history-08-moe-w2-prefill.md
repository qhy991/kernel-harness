# Model and kernel history note: MoE W2 prefill

Queried on 2026-07-22 before implementation:

- `model-pr-optimization-history/sglang/glm5-glm51/README.en.md`
- KernelWiki `kernel-grouped-gemm`
- KernelWiki `pattern-tail-effect`
- KernelWiki DeepGEMM PR #304 and SGLang PR #8955 pages

Decisions:

- The GLM-5/5.1 history is dominated by model support, cookbook, graph, and
  deployment changes. PRs #28437/#28448/#28460 establish that launch recipes
  and rank count are part of validation, but they do not provide a reusable
  normal-DeepEP W2 kernel patch. An isolated kernel result therefore cannot be
  promoted without the eight-rank region and server gates.
- PR #23708 is an Ascend/NPU DeepEP documentation change and is not kernel
  evidence for B200. It was excluded from the implementation choice.
- KernelWiki's grouped-GEMM and tail-effect material makes variable expert M,
  aligned gaps, CLC/persistent scheduling, and tail waves the primary prefill
  hypotheses. This led to testing DeepGEMM's existing PSUM layout before a new
  CUDA/CuTe kernel.
- DeepGEMM PR #304 targets a mega-MoE FP8-by-FP4 path. GLM-5.2 W2 here is
  FP8-by-FP8 with packed int32 UE8M0 scales, so that implementation is prior
  art only and is not copied into the production ABI.
- SGLang PR #8955 is masked/decode-oriented grouped-GEMM evidence. Current
  normal prefill source reachability is contiguous grouped GEMM, so masked
  scheduling changes are not applied to this task.

No history item supersedes the current source trace at SGLang
`f93f8867b4bc124c9809c9110ec7361ed11b6b4a`.
