# Task 29 attempt ledger

| Attempt | Exact delta / denominator | Correctness | Performance result | Decision |
| --- | --- | --- | --- | --- |
| Preflight and reachability | Required KH/SGLang bases, Task 28 endpoint, normal DeepEP AUTO route, exact stock two-launch semantics, task-local caches | Pass | Not timed | Continue. Eager is authoritative; local host has four B200s and no target checkpoint. |
| Stock identity | Independent stock outputs and allocations in one process | Pass | Three AB/BA series centered near parity; raw samples retained | Fairness control only; never interpreted as a candidate win. |
| Triton `endpoint512_w4` | Required grid `(35200,4)`, `BLOCK_N=512`, four warps, one launch | Exact across 15 fixed/adversarial cases | Every formal estimator in every series below 1.0 | Preserve correct variant; reject for performance. |
| Triton `endpoint1024_w8` | Grid `(35200,2)`, `BLOCK_N=1024`, eight warps | Exact | Every formal estimator in every series below 1.0 | Preserve; reject. |
| Triton `endpoint2048_w8` | Grid `(35200,1)`, `BLOCK_N=2048`, eight warps | Exact | Best Triton variant, but every estimator in every series below 1.0 | Preserve; precise CUDA fallback is allowed. |
| CUDA 128-thread baseline | One row/block, exact FP32/BF16/FP8/UE8M0 semantics, direct packed stores | Exact | Faster than the 256-thread family in NCU diagnostics | Retain for bounded comparison. |
| CUDA 256-thread mapping | Two groups/warp, shared packed scales | Exact | NCU 91.872 us versus 85.792 us for 128 threads | Reject: barrier/shared work and long-scoreboard pressure outweighed occupancy. |
| CUDA coalesced 128 | Contiguous half-row lane mapping, otherwise identical | Exact | L1 sectors nearly halved; NCU duration flat | Select as the best justified exact image; no broader sweep. |
| Selected CUDA leaf | `cuda_s8_v16_b128_cgld` versus the exact two stock launches | Exact; explicit candidate never delegates | All four estimators in all three independent series pass `1.03x` | Advance to mandatory region. |
| Containing region | Stock W13 -> stock/candidate activation -> stock W2; broad DeepGEMM precompile disabled | Bit/byte/word exact through W2 | Series 0: 1.024882 pooled / 1.024672 balanced / 1.022874 AB / 1.026474 BA | Required gate fails; terminal `no-replacement`. |
| Graph semantic liveness | Conditional after earlier gates | Not run | Not run | Gated-skipped after region failure. |
| Two-batch overlap / Nsys | Conditional after earlier gates | Not run | Not run | Gated-skipped after region failure. |
| External TP8/DP8/EP8 | Exact checkpoint lane frozen | Not run | Not run | Four-GPU/no-checkpoint host and local terminal failure; cannot promote. |

All formal performance rows contain three independent series, ten alternating
pairs per series, reversed initial order, and raw ordered samples. The
machine audit recomputes every estimator from those samples.
