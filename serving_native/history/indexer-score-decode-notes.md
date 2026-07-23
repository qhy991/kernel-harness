# PR-history decisions for GLM-5.2 indexer score decode

Queried on 2026-07-23:

- `sglang/glm5-glm51/README.en.md`
- `sglang/deepseek-v32/README.en.md`
- `vllm/deepseek-v32/README.en.md`
- KernelWiki SGLang PR dossiers 12816 and 22232

Decisions influenced by prior work:

- SGLang PR #12816 limits the short-sequence logits skip to
  `extend_without_speculative`; normal decode still reaches paged score/top-k.
- SGLang PR #22232 and the model history emphasize removing indexer copies and
  intermediate kernels. The benchmark therefore covers the score-to-top-k
  handoff and reports the materialized FP32 logits, rather than measuring only
  a dense dot-product decomposition.
- SGLang PR #22850 fused indexer projection and K-cache store. The score-only
  workload begins at the resulting production FP8-Q/fused-FP8-K/FP32-gate ABI;
  complete-indexer validation must retain that fused preparation path.
- The DeepSeek-v3.2 histories identify paged FP8 MQA logits and fused top-k/page
  transformation as the serving path. The workload uses page size 64,
  `clean_logits=False`, precomputed DeepGEMM scheduler metadata, and the compact
  page-64 top-k-v2 transform.
- The vLLM sparse-indexer history likewise requires DeepGEMM's
  `fp8_paged_mqa_logits` for the CUDA sparse path, reinforcing that a dense or
  nonpaged development kernel is not production evidence.
