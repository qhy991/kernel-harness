# GLM-5.2 production Task 34: prefill router sigmoid TopK

## Disposition

`completed-no-replacement-terminal`

Keep the stock SGLang unified Triton router enabled. None of the bounded
multi-row Triton candidates passes the mandatory first eager leaf lane, and
NCU evidence rejects the persistent T4 premise. No candidate is promoted.

## Frozen production contract

The exact local balanced prefill leaf is:

- FP32 logits `[4096,256]`, stride `(256,1)`;
- FP32 correction bias `[256]`, stride `(1,)`;
- sigmoid scoring, ungrouped no-aux routing, TopK 8;
- correction bias affects ranking only;
- exact low-expert-ID ordering on ties;
- newly allocated FP32 normalized weights `[4096,8]`;
- newly allocated int32 ordered IDs `[4096,8]`;
- zero fused shared-expert slots;
- routed scale 2.5 is not applied in TopK.

The containing-region contract uses the unchanged stock cublas
BF16-to-FP32 router GEMM in both arms. The Task 33 graph-only GEMM candidate
is excluded from this denominator.

The runtime predicate probe observed zero FlashInfer hits and exactly one
unified Triton hit. The active stock launch is one `_router_triton_kernel`
node with grid `(4096,1,1)`, block `(32,1,1)`, and 32 dynamic shared-memory
bytes.

## Candidate portfolio and correctness

| Tactic | Configuration | Graph geometry |
|---|---|---|
| T1 | two rows, one warp | grid 2048, block 32, shared 64 B |
| T2 | four rows, one warp | grid 1024, block 32, shared 128 B |
| T3 | four rows, four warps | grid 1024, block 128, shared 1024 B |

All T1--T3 candidates passed the full M4096 correctness filter on random,
zero, ramp, alternating-sign, small, large, exact-tie, near-tie, and
non-finite patterns. Every case has bit-exact FP32 weight payloads and exact
int32 IDs/order versus the pinned production implementation. Every stock and
candidate graph contains exactly one kernel node.

Committed-source correctness artifact:

- path:
  `/home/qinhaiyan/glm52-v2-goal-runs/cache/34-router_sigmoid_topk_prefill/proof-v2/results/correctness.json`
- SHA256:
  `acdfbe32dd1d322f10eb1eff5813f4ec0440e5191796f6a30cb0c1ba4e9824cb`
- Kernel-Harness:
  `f14b54cedbecca057b3b6a761f9c5d0e6dbeaadc`
- SGLang:
  `bcff32eb5d44b550616499dd5080a761a2bf435a`
- repository dirty states: false / false.

## Fair eager leaf performance

Each tactic used three independent same-process series with 50 complete
ordered AB/BA pairs per series. All four estimates were independently
recomputed from raw samples. The promotion threshold is 1.03x for every
estimate in every series.

| Tactic | Pooled | Order-balanced | AB median | BA median | Result |
|---|---:|---:|---:|---:|---|
| T1 | 0.986737x | 0.992918x | 0.973768x | 1.012445x | fail |
| T2 | 0.984981x | 0.989605x | 0.968039x | 1.011650x | fail |
| T3 | 0.998494x | 0.992319x | 0.963760x | 1.021725x | fail |

Raw result artifacts:

- T1:
  `/home/qinhaiyan/glm52-v2-goal-runs/cache/34-router_sigmoid_topk_prefill/t1-v1/results/leaf_eager.json`,
  SHA256
  `975e5b42a2d0f0623ee2936ccd94684abbd2b6d32cfce7e2157e97a7bf994d7c`;
- T2:
  `/home/qinhaiyan/glm52-v2-goal-runs/cache/34-router_sigmoid_topk_prefill/t2-v1/results/leaf_eager.json`,
  SHA256
  `eb79e931db021c9ab305fb794e4df97f39cb88160f2144be3420398083c2e8ec`;
- T3:
  `/home/qinhaiyan/glm52-v2-goal-runs/cache/34-router_sigmoid_topk_prefill/t3-v1/results/leaf_eager.json`,
  SHA256
  `104aa8a85787347377233706bb712cb3052378e7c58b71096cef935ea5a05d78`.

The required stop rule terminates each tactic on this first losing lane.
CUDA-Graph performance, containing-region performance, and topology timing
are therefore intentionally not claimed.

## NCU adjudication and T4 stop

Nsight Compute 2026.1.1 collected full+PM and source reports on B200 for stock
and T3.

| Metric | Stock | T3 |
|---|---:|---:|
| duration | 10.208 us | 12.064 us |
| waves/SM | 1.3838 | 0.8649 |
| registers/thread | 93 | 64 |
| achieved occupancy | 23.33% | 36.63% |
| shared-memory instructions | 16,384 | 479,232 |
| short-scoreboard samples | 28/445 | 188/542 |
| barrier samples | 3/445 | 49/542 |
| DRAM read throughput | 5.40% | 4.57% |

T3 is 18.18% slower under NCU. Its 29.25x increase in shared-memory
instructions changes short-scoreboard sampling from 6.3% to 34.7% and barrier
sampling from 0.7% to 9.0%. The hottest source location is Triton's reduction
implementation at `standard.py:263`, with 101 short-scoreboard samples.

The T3 grid is already below one resource wave. A persistent T4 would reduce
fill further while retaining the measured cross-warp/shared reduction cost.
The task plan required profiler evidence supporting scheduler/tail overhead
before implementing T4; that evidence is contradicted, so T4 is rejected
without speculative timing.

Committed NCU reports and extracted metrics:

- `profile/task34-router-topk-stock-m4096-v1/REPORT.md`;
- `profile/task34-router-topk-t3-m4096-v1/REPORT.md`;
- `profile/task34-router-topk-t3-vs-stock-m4096-v1/REPORT.md`.

The ignored raw `.ncu-rep` files remain in the task worktree with hashes:

- stock full:
  `730d2cb17d12dbf27a2d027080f97a7ba1b976777f5b778f3b8971acb03cb361`;
- stock source:
  `6db1f95241057031eed91aa88052ef9e528e1c2781a36779dc5c3b1590911df8`;
- T3 full:
  `17a7c6bd08aa802b3e936cdcc7410611b6c4a2751ed4b396853145da782d2b23`;
- T3 source:
  `9fef60fadb52c94d3b988fbfd326acc997767616872d52468486687dd32ff678`.

## Production and follow-up

Production remains stock. The Task 34 dispatch is default-off and has no
promotion profile.

A separately named follow-up may explore a native warp-owned selection
network that keeps each row entirely in registers and preserves stock sigmoid,
normalization, tie ordering, and output bits. That mechanism is not a Task 34
result and must restart correctness, eager, graph, region, and topology gates
from stock.
