# Indexer score prefill prior-art notes

This note records the PR-history warm start used for the GLM-5.2
`indexer_score_prefill` production investigation. It is a source-routing aid,
not benchmark evidence.

## SGLang history that constrains this experiment

| PR | Relevant invariant |
|---|---|
| [sglang#11815](https://github.com/sgl-project/sglang/pull/11815) | The fused ragged top-k transform was introduced to remove separate transform work; do not benchmark an unfused substitute as production-equivalent. |
| [sglang#12816](https://github.com/sgl-project/sglang/pull/12816) | Logits may be skipped only for extend-without-speculative short-context execution. Graph paths cannot inherit that CPU-side branch accidentally. |
| [sglang#13646](https://github.com/sgl-project/sglang/pull/13646) | Pure TP and partial-DP attention changed indexer metadata/topology assumptions; local query count must be frozen from the actual DP lane. |
| [sglang#14325](https://github.com/sgl-project/sglang/pull/14325) | PAGED top-k needs chunk-local request metadata during chunked execution. A chunking change must preserve `ks`, expanded lengths, and token-to-batch mapping. |
| [sglang#22232](https://github.com/sgl-project/sglang/pull/22232) | Avoid restoring projection/copy kernels that the fused indexer has already eliminated. |
| [sglang#22850](https://github.com/sgl-project/sglang/pull/22850) | K preparation/cache store and weights projection are fused in the modern indexer path. The containing-region benchmark must use `wk_weights_proj`, not separate legacy projections. |
| [sglang#25299](https://github.com/sgl-project/sglang/pull/25299) | The MQA-logits free-memory query is cached because querying CUDA memory on every invocation synchronizes the host. Dispatch must not introduce a new per-call memory query. |
| [sglang#27053](https://github.com/sgl-project/sglang/pull/27053) | GLM-5 prefill under PCG/BCG runs the dynamic indexer as an eager split op. An eager score-region harness is the correct inner execution contract, while full graph integration remains a separate validation gate. |

## Cross-framework corroboration

| PR | Relevant lesson |
|---|---|
| [vllm#25999](https://github.com/vllm-project/vllm/pull/25999) | Dense prefill logits need explicit memory-safe chunking. |
| [vllm#26763](https://github.com/vllm-project/vllm/pull/26763) | Top-k values that are not consumed should not become an extra handoff or copy. |
| [vllm#27532](https://github.com/vllm-project/vllm/pull/27532) | Sparse prefill attention selection is coupled to the FP8-cache backend; do not substitute a decode paged kernel. |
| [vllm#36178](https://github.com/vllm-project/vllm/pull/36178) | Logits memory budgeting is a serving safety contract, not merely a tuning knob. |

## Consequence for this goal

The first experiment changes only how a fixed, already-required number of
memory-safe logits chunks divides local `M=4096`. It never increases the
largest chunk, never changes `clean_logits=False`, and leaves the fused PAGED
top-k invocation and its per-token request metadata intact. Unchunked and
short-context branches fall back to stock.
