# Correctness and execution matrix

Every persisted candidate result below passed the serving-native runner's
mandatory pre-timing tensor comparison (`torch.allclose`, `rtol=2e-2`,
`atol=2e-2`, finite values required). A failed comparison aborts before JSON is
written. All runs used physical GPU 3 only, exposed as logical GPU 0.

| Named distribution | M / request packing | Max context | Candidate policy | Mode | Correctness | Artifact |
|---|---|---:|---|---|---|---|
| single-sequence scattered top-k | 4096 / 1 × 4096 | 32768 | `enable_pdl=False` | eager, stream 0 | pass | [`correctness_scattered_32k.json`](correctness_scattered_32k.json) |
| single-sequence trailing top-k | 4096 / 1 × 4096 | 32768 | `enable_pdl=False` | eager, stream 0 | pass | [`correctness_trailing_32k.json`](correctness_trailing_32k.json) |
| eight-sequence scattered top-k | 4096 / 8 × 512 | 4096 each | fail closed to stock (`None`) | eager, stream 0 | pass | [`correctness_scattered_8seq.json`](correctness_scattered_8seq.json) |
| exact-shape replay after SGLang rollback | 4096 / 1 × 4096 | 32768 | self-contained PDL-off candidate | eager, stream 0 | pass | [`final_replay_exact_stock_head.json`](final_replay_exact_stock_head.json) |
| mismatch replay after SGLang rollback | 4096 / 8 × 512 | 4096 each | stock fallback | eager, stream 0 | pass | [`final_replay_fallback_stock_head.json`](final_replay_fallback_stock_head.json) |

The actual rank-local runtime trace records
`is_current_stream_capturing=false`; current production-source resolution makes
this prefill path eager. No graph-replay result is relabeled as required here.
The live request distribution, complete DSA region, and eight-rank graph/overlap
gates remain blocked and unpassed as recorded in
[`external_validation_blocker.md`](external_validation_blocker.md).

The scattered and trailing top-k tables are deterministic diagnostic inputs.
They validate the exact callable and output semantics, but are not a trace of
the live GLM-5.2 indexer distribution.
