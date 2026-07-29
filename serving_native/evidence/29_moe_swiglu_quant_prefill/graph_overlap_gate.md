# Task 29 graph and overlap gate

The frozen normal-DeepEP prefill route is eager. Therefore CUDA-graph
performance is not a production acceptance lane.

The latest goal instruction makes graph semantic liveness and the available
two-batch-overlap lane conditional on earlier gates. The mandatory eager
containing-region result failed first: series 0 was below `1.03x` in pooled,
order-balanced, AB, and BA estimates. Task 29 therefore reached its terminal
`no-replacement` state before either conditional lane became eligible.

| Lane | Status | Reason |
| --- | --- | --- |
| Production graph performance | not applicable | Normal DeepEP prefill disables the relevant graph backend. |
| Synthetic graph semantic liveness | gated-skipped | Earlier mandatory containing-region gate failed. |
| Two-batch overlap | gated-skipped | Earlier mandatory containing-region gate failed. |
| Nsys overlap trace | not invoked | There was no eligible overlap candidate to profile. |

No graph or overlap performance claim is made. No synthetic graph result is
used to rescue the eager failure. The default-off source rejects a startup
whose resolved prefill backend drifts from the frozen eager mode.
