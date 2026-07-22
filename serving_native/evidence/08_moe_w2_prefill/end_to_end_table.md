# End-to-end prefill acceptance table

| Metric | Production topology | Status | Reason | Policy impact |
|---|---:|---|---|---|
| GLM-5.2 prefill correctness | TP8/DP8/EP8 | blocked externally | checkpoint unavailable and host exposes four GPUs | candidate cannot be enabled |
| prefill latency / throughput | TP8/DP8/EP8 | blocked externally | an EP4 or component result cannot establish the production metric | candidate cannot be enabled |
| graph/eager and stream/overlap contract | TP8/DP8/EP8 launch | blocked externally | current source resolves MoE A2A prefill to eager by default, but the exact deployment flags and live trace are unavailable | candidate cannot be enabled |

No end-to-end speedup value is reported because no conforming eight-rank run was
possible. This is an external acceptance blocker, not a zero-latency or neutral
measurement.
