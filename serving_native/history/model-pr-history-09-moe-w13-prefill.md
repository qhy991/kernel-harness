# PR-history decisions for GLM-5.2 W13 prefill

Queried on 2026-07-23:

- `sglang/glm5-glm51/README.en.md`
- KernelWiki `kernel-grouped-gemm`, `kernel-fused-moe`, and
  `kernel-deepgemm`
- KernelWiki PR pages `pr-flashinfer-1086`, `pr-sglang-9199`, and
  `pr-sglang-11432`

Decisions influenced by prior work:

- GLM-5 support PR #18521 inherits the DeepSeek MoE implementation, so the
  reachable source path is `deepseek_v2.py` plus the shared DeepEP and
  DeepGEMM runner rather than a GLM-specific gate or up linear.
- GLM-5 fused-shared-expert fix PR #18804 reinforces that expert fusion and
  routing semantics are model contracts; this campaign keeps W13 fused and
  does not substitute two N2048 projections.
- GLM-5 CI PR #22285 and the prefill graph PR #27053 identify eight-rank and
  graph-aware validation lanes. Four-rank results remain diagnostics and do
  not satisfy TP8/DP8/EP8 acceptance.
- KernelWiki's grouped-GEMM synthesis identifies expert imbalance, row-layout
  traffic, and tail scheduling as the first hypotheses. FlashInfer PR #1086
  additionally motivates checking host/launch preparation and PDL before a
  device-code rewrite.
- Current source overrides the plan's stale masked-prefill statement:
  `DeepEPMode.AUTO` normal prefill reaches `ep_scatter` and
  `grouped_gemm_nt_f8f8bf16_contig`; masked grouped GEMM remains the
  standard/low-latency path. Runtime evidence is still required before any
  production promotion.
