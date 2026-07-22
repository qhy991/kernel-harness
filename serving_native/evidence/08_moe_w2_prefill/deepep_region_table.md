# DeepEP and full-MoE-region validation table

These lanes are topology-specific. A four-rank diagnostic is never substituted
for the eight-rank production gate.

| Lane | Required topology | Status | Evidence / blocker | Promotion meaning |
|---|---:|---|---|---|
| normal DeepEP dispatch, prefill M4096 | EP8 | blocked externally | only four physical GPUs; target checkpoint and production DeepEP launch/configuration are absent | required |
| normal DeepEP combine, prefill M4096 | EP8 | blocked externally | same blocker | required |
| dispatch -> W13 -> SwiGLU+quant -> W2 -> combine | EP8 | blocked externally | no eight-rank launch or checkpoint-derived routing state can be produced here | required |
| normal DeepEP dispatch diagnostic | EP4 | passed identity correctness | three synchronous eager identity pairs under the pinned stock overlay; table below | diagnostic only |
| normal DeepEP combine diagnostic | EP4 | passed identity correctness | three synchronous eager identity pairs using the dispatch-produced handle; table below | diagnostic only |
| single-GPU W2 component | world 1, replaying one EP8 rank ABI | passed valid-row correctness; 1.064482x paired component median | exact callable/packed ABI, but router histogram is provisional and no communication is present | necessary, not sufficient |

Until every EP8 required row passes, the full-region gate is **not run / not
passed** and stock W2 remains the only enabled production policy.

## EP4 diagnostic results

All rows use four physical B200s, `world_size=4`, local tokens 8192,
`eager_cuda_event`, synchronous `async_finish=False`, and the default DeepEP
configuration warning that only 20 SMs are reserved for communication. The
runner reports maximum latency across ranks and the candidate is the identity
reference. Thus the paired ratios characterize diagnostic noise, not an
optimization.

| API | Pair | Correct | reference p50 | identity p50 | paired median | Raw result |
|---|---:|---:|---:|---:|---:|---|
| normal dispatch | 1 | yes | 2.135840 ms | 2.161664 ms | 1.000991x | [JSON](ep4_retry_20260722b/ep4/ep4_deepep_normal_dispatch_prefill_identity_pair_1.json) |
| normal dispatch | 2 | yes | 2.075888 ms | 2.115424 ms | 0.990684x | [JSON](ep4_retry_20260722b/ep4/ep4_deepep_normal_dispatch_prefill_identity_pair_2.json) |
| normal dispatch | 3 | yes | 2.146080 ms | 2.099280 ms | 1.022721x | [JSON](ep4_retry_20260722b/ep4/ep4_deepep_normal_dispatch_prefill_identity_pair_3.json) |
| normal combine | 1 | yes | 1.716864 ms | 1.718928 ms | 0.996689x | [JSON](ep4_retry_20260722b/ep4/ep4_deepep_normal_combine_prefill_identity_pair_1.json) |
| normal combine | 2 | yes | 1.718672 ms | 1.730960 ms | 0.995847x | [JSON](ep4_retry_20260722b/ep4/ep4_deepep_normal_combine_prefill_identity_pair_2.json) |
| normal combine | 3 | yes | 1.750416 ms | 1.754368 ms | 0.999845x | [JSON](ep4_retry_20260722b/ep4/ep4_deepep_normal_combine_prefill_identity_pair_3.json) |

The retry manifest records EP4, serving-native selftest, and configured verifier
status 0. Four GPU identities and the resolved overlay extension hash are
preserved under [ep4_retry_20260722b](ep4_retry_20260722b/). The logs retain
NVSHMEM `IBGDA init failed` warnings; the APIs nevertheless completed and
passed the strict diagnostic validator.

This lane does not execute W13, SwiGLU+quant, W2, the PSUM candidate, overlap,
or the complete dispatch-to-combine region. It cannot satisfy any EP8 or
end-to-end requirement.
