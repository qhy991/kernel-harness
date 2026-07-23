# End-to-end SGLang prefill evidence

| Model / ABI | Topology | Graph and overlap | Stock | Candidate | Decision |
|---|---|---|---:|---:|---|
| GLM-5.2 FP8, packed int32 UE8M0 experts | TP8/DP8/EP8 | production prefill | unavailable | unavailable | external validation required; no promotion |

The host has four GPUs and lacks the target FP8 checkpoint. The available
NVFP4 checkpoint is a different expert-weight and recipe ABI and was not used
as a surrogate.

Therefore there is no end-to-end latency, throughput, or accuracy claim in
this goal. Component or EP4 diagnostic results cannot fill this row.
