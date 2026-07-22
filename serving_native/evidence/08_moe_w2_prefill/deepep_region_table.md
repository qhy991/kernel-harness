# DeepEP and full-MoE-region validation table

These lanes are topology-specific. A four-rank diagnostic is never substituted
for the eight-rank production gate.

| Lane | Required topology | Status | Evidence / blocker | Promotion meaning |
|---|---:|---|---|---|
| normal DeepEP dispatch, prefill M4096 | EP8 | blocked externally | only four physical GPUs; target checkpoint and target DeepEP runtime are absent | required |
| normal DeepEP combine, prefill M4096 | EP8 | blocked externally | same blocker | required |
| dispatch -> W13 -> SwiGLU+quant -> W2 -> combine | EP8 | blocked externally | no eight-rank launch or checkpoint-derived routing state can be produced here | required |
| normal DeepEP dispatch/combine diagnostic | EP4 | pending locked GPU availability | must use the pinned DeepEP overlay and be labeled EP4 | diagnostic only |
| single-GPU W2 component | world 1, replaying one EP8 rank ABI | pending locked GPU availability | exact callable/packed ABI, but router histogram is provisional | necessary, not sufficient |

Until every EP8 required row passes, the full-region gate is **not run / not
passed** and stock W2 remains the only enabled production policy.
