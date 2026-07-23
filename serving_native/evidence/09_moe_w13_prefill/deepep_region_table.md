# DeepEP and containing-region evidence

| Scope | Topology | Reference/candidate | Correctness | Measurement | Acceptance meaning |
|---|---|---|---|---|---|
| normal DeepEP dispatch | EP4 diagnostic | stock / identity | passed, complete observed result | three 10-pair controls below | diagnostic only |
| normal DeepEP combine | EP4 diagnostic | stock / identity | passed, complete observed result | three 10-pair controls below | diagnostic only |
| dispatch -> W13 -> SwiGLU+quant -> W2 -> combine | TP8/DP8/EP8 | stock / PSUM | not runnable on four-GPU host | not measured | required production gate |

## EP4 communication controls

All rows use normal DeepEP, four physical B200s, 8,192 local tokens per rank,
64 local experts per rank, eager CUDA-event timing, and the maximum latency
across ranks. Candidate and reference are the same stock path; these are
baseline/noise controls, not optimization results.

| Scope | Trial | Reference p50 | Identity p50 | Paired speedup | Raw result |
|---|---:|---:|---:|---:|---|
| normal dispatch | 1 | 2.081856 ms | 2.113408 ms | 0.986847x | [JSON](ep4/ep4_deepep_normal_dispatch_prefill_identity_pair_1.json) |
| normal dispatch | 2 | 2.207616 ms | 2.194544 ms | 0.997326x | [JSON](ep4/ep4_deepep_normal_dispatch_prefill_identity_pair_2.json) |
| normal dispatch | 3 | 2.173856 ms | 2.115008 ms | 1.008557x | [JSON](ep4/ep4_deepep_normal_dispatch_prefill_identity_pair_3.json) |
| normal combine | 1 | 1.764880 ms | 1.736016 ms | 1.018670x | [JSON](ep4/ep4_deepep_normal_combine_prefill_identity_pair_1.json) |
| normal combine | 2 | 1.756880 ms | 1.765536 ms | 0.999186x | [JSON](ep4/ep4_deepep_normal_combine_prefill_identity_pair_2.json) |
| normal combine | 3 | 1.722736 ms | 1.720272 ms | 1.006113x | [JSON](ep4/ep4_deepep_normal_combine_prefill_identity_pair_3.json) |

The exact stock SGLang-pinned DeepEP overlay resolved at runtime, and all four
physical GPU UUIDs are preserved. The log also records that no explicit
`DEEPEP_CONFIG` was supplied, so DeepEP used its 20-SM default, and that IBGDA
transport initialization failed on this local lane. Those facts further limit
these rows to diagnostics; they are not production-fabric evidence.

The component workload validates fused-W13 output over every valid row consumed
by SwiGLU, but it does not time or validate SwiGLU+quant, W2, ep_gather, or
DeepEP communication. Separate dispatch/combine timings are likewise not
additive proof of overlap or region latency.

No containing-region speedup is claimed. The TP8 row remains externally
blocked on this host.
