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
- `all_tokens=sum(num_recv_tokens_per_expert)` after normal DeepEP alignment;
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

## Live fields still blocked

- eight arrays of checkpoint-derived `num_recv_tokens_per_expert`;
- exact received tensor shapes, strides, dtypes, and packed-scale shapes;
- resolved DeepEP configs and package/build provenance;
- resolved TBO/SBO/shared-expert settings, current streams, and events;
- live PDL, SM budget, tensor-core-util, and graph/eager resolution;
- W13/SwiGLU handoff and containing dispatch-to-combine timings.

These are production acceptance blockers, not fields that can be inferred from
the four-rank diagnostic lane.
