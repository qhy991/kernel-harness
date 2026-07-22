# Shape and ABI capture status

## Source-proven production contract

For GLM-5.2 FP8, EP8, normal DeepEP prefill at local M4096:

- 256 total routed experts, top-k 8, 32 local experts;
- DeepEP `expert_alignment=128`;
- W2 lhs: flat `[all_tokens, 2048]` FP8 E4M3;
- lhs scale: packed `int32` UE8M0, TMA/column-major layout;
- W2 rhs: `[32, 6144, 2048]` FP8 E4M3;
- rhs scale: packed `int32` UE8M0;
- grouped layout: one `int32 m_indices` value per aligned row;
- output: flat `[all_tokens, 6144]` BF16;
- FP8 recipes: `recipe_a=None`, `recipe_b=None`;
- valid rows are the sum of raw receive counts; the flat allocation is the sum
  of each expert count rounded to `expert_alignment=128`;
- masked M and expected M: not applicable to this normal contiguous path.

SGLang enables DeepGEMM PDL by default at model-runner initialization. With
TBO disabled, the library's device SM count and 100% tensor-core-util defaults
apply; the serving-native runner records the resolved runtime values.

## Checked-in replay, not live evidence

`serving_native/fixtures/moe_w2_grouped_prefill_m4096_ep8_contract.json`
contains a deterministic eight-rank router-contract replay for 32768 global
tokens. It records both raw and 128-aligned expert counts. Rank 5 has the
largest aligned slab in that replay: 32982 routed rows and 35200 aligned rows.
The single-GPU component workload uses that rank to exercise the production ABI.

This fixture is explicitly marked
`provisional_ep8_router_contract_replay_not_live`. The random router logits are
not checkpoint-derived, so the counts must not be presented as an actual GLM-5.2
EP8 routing distribution. It exists to unblock ABI-correct component work while
the eight-rank live capture is unavailable.

## Component-observed runtime ABI

The locked single-B200 replay recorded these concrete values:

- activation `[35200, 2048]`, FP8 E4M3, stride `(2048, 1)`;
- activation scale `[35200, 4]`, `int32`, stride `(1, 35200)`;
- weight `[32, 6144, 2048]`, FP8 E4M3, stride
  `(12582912, 2048, 1)`;
- weight scale `[32, 6144, 4]`, `int32`, stride
  `(24576, 1, 6144)`;
- row layout `[35200]`, `int32`, and PSUM endpoint layout `[32]`, `int32`;
- output `[35200, 6144]`, BF16, stride `(6144, 1)`;
- 32982 valid rows and 35200 allocated/aligned rows;
- `recipe_a=None`, `recipe_b=None`, PDL=true, 148 SMs,
  tensor-core-util=100, eager current stream 0.

These are single-GPU replay observations, not checkpoint-derived EP8 fields.
Correctness covers the 32982 valid per-expert rows consumed by `ep_gather`;
aligned output gaps are intentionally unobserved.

## Live fields still blocked

- eight arrays of checkpoint-derived `num_recv_tokens_per_expert`;
- exact received tensor shapes, strides, dtypes, and packed-scale shapes;
- production EP8 DeepEP configs and deployment package/build provenance (the
  separate pinned EP4 overlay is recorded in `source_build_record.md`);
- resolved TBO/SBO/shared-expert settings, current streams, and events;
- live EP8 PDL, SM budget, tensor-core-util, and graph/eager resolution;
- W13/SwiGLU handoff and containing dispatch-to-combine timings.

These are production acceptance blockers, not fields that can be inferred from
the four-rank diagnostic lane.
