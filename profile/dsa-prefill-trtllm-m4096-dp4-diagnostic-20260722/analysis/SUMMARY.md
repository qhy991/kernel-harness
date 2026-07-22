# Four-B200 DSA prefill rank-local diagnostic

This world-size-4 workload replays the corrected 513-page rank-local leaf
independently on all four B200s and reports maximum rank latency. It has no
attention collective and is explicitly not TP8/DP8/EP8 acceptance.

The complete paired series and NSYS collection ran in one
`with_all_gpus_lock.sh` allocation over physical GPUs 0–3.

## Stock controls

| Run | Reference rank-max p50 | Second stock rank-max p50 | Paired speedup p50 |
|---|---:|---:|---:|
| 01 | 0.911072 ms | 0.905200 ms | 1.003564x |
| 02 | 0.940944 ms | 0.943040 ms | 1.004960x |
| 03 | 0.941648 ms | 0.952880 ms | 0.986111x |

Across-run median reference/candidate p50 is 0.940944/0.943040 ms. The median
run speedup is 1.003564x and pooled 60-pair median is 1.003619x. Every run fails
the 1.03 promotion gate, as expected for stock versus stock.

## NSYS diagnostic

The stock-only profile records rank-max CUDA-event median 0.980496 ms over
eight samples (range 0.938976–1.025312 ms). The target Q64
`PersistentKeepsAb` symbol appears 48 times: validation + three warmups + eight
timed launches on each GPU.

| GPU | Inferred timed-launch median | Range |
|---|---:|---:|
| physical 0 | 0.830944 ms | 0.830400–0.831904 ms |
| physical 1 | 0.831426 ms | 0.830913–0.832258 ms |
| physical 2 | 0.833311 ms | 0.832223–0.834400 ms |
| physical 3 | 0.834369 ms | 0.831553–0.835105 ms |

The inferred per-iteration target-kernel rank maximum has median 0.834369 ms
and range 0.832801–0.835105 ms. Launch-to-iteration mapping is inferred from
the exact count/order because the distributed runner does not add per-iteration
NVTX ranges.

The profiled CUDA-event interval includes host launch gaps amplified by NSYS;
do not compare its 0.980496 ms directly with unprofiled controls as a
regression. Large NCCL all-reduce kernels in the full report implement runner
barriers and post-event rank-max reduction and are outside the leaf event
latency. The initial snapshot showed GPU2 at 712 MHz while the other three were
at 1965 MHz, but target durations still clustered tightly. NCCL warned that it
inferred devices from global ranks; the homogeneous four-rank mapping completed.

## Scope

This proves the corrected rank-local ABI runs correctly and stably on all four
host B200s under rank-max timing. It neither weakens nor satisfies the required
eight-rank production gate.
