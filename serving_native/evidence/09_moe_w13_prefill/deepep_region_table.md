# DeepEP and containing-region evidence

| Scope | Topology | Reference/candidate | Correctness | Measurement | Acceptance meaning |
|---|---|---|---|---|---|
| normal DeepEP dispatch | EP4 diagnostic | stock / identity | pending locked lane | pending | diagnostic only |
| normal DeepEP combine | EP4 diagnostic | stock / identity | pending locked lane | pending | diagnostic only |
| dispatch -> W13 -> SwiGLU+quant -> W2 -> combine | TP8/DP8/EP8 | stock / PSUM | not runnable on four-GPU host | not measured | required production gate |

The component workload validates fused-W13 output over every valid row consumed
by SwiGLU, but it does not time or validate SwiGLU+quant, W2, ep_gather, or
DeepEP communication. Separate dispatch/combine timings are likewise not
additive proof of overlap or region latency.

No containing-region speedup is claimed. This table will be updated with the
raw EP4 identity rows if the shared four-GPU reservation becomes available;
the TP8 row remains externally blocked on this host.
