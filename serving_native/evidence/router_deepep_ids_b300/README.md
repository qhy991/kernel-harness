# Router producer to DeepEP ID ABI

This evidence covers one source-proven producer/communication boundary in the
GLM-5.2 B300 decode graph:

`router_topk -> mask_topk_ids -> int32-to-int64 copy -> DeepEP dispatch`

Both normal and low-latency DeepEP dispatch paths immediately convert `topk_ids`
to `torch.int64`; the installed DeepEP ABI consumes `const long *`. The guarded
candidate therefore makes the router write masked int64 IDs directly. It does not
modify the DeepEP kernels or count their resident wait as a saving.

The formal S=32768 Harness run covers M=1/2/4/8/12/16. All outputs and the
post-timing unseen seed are exact, all six buckets win, geomean speedup is 1.3068x,
and the minimum conservative paired speedup is 1.2706x.

Node-level nsys at M=16 records 18 interleaved replays per arm. The exact boundary
falls from three nodes and 5.152 us p50 to one node and 2.752 us p50. The surviving
router grows, but the net saving remains 2.400 us/layer, or a 180 us/token ceiling
over 75 sparse layers. This established the producer mechanism but not its place on
the distributed critical path.

## Production graph result

The production traces use real weights, eight B300s, P1+c2, the same combined
winners, S=32768, cached=32704, global BS=128, local M=16 and output=48. The
candidate was selected on exactly 8/8 ranks; the stock arm selected it on 0/8.
The stock trace ended with 46 complete replays on rank 0 and 47 on the other
ranks, so all statistics align the common 46-replay prefix and explicitly discard
the seven extra rank-local tails. The candidate has 47 complete replays/rank.

| production graph metric, p50 | stock | fused | candidate change |
|---|---:|---:|---:|
| nodes/replay | 3,041 | 2,891 | exactly -150 |
| router + mask + int64-copy boundary | 6.720 us | 3.776 us | saves 2.944 us/layer |
| last ID producer end -> first dispatch start | 8.384 us | 12.097 us | loses 3.713 us/layer |
| two DeepEP dispatch kernels | 20.640 us | 20.800 us | loses 0.160 us/layer |
| router through both dispatch kernels | 35.713 us | 36.704 us | loses 0.991 us/layer |
| rank-median full graph | 26,312.682 us | 26,203.621 us | saves 109.061 us |

The full-graph p50 is only supporting evidence: candidate p90 was 29,379.701 us
versus stock 26,499.806 us. The causal decomposition is more useful. The 75 mask
and 75 copy nodes really disappear and the producer ABI boundary really wins, but
the gap before DeepEP grows on every rank. The removed compute had occupied slack
while another stream/rank/network dependency became ready; deleting it did not
advance the communication-containing boundary.

## Fixed-KV serving result

The unprofiled gate ran `router_before -> router_ids -> router_after`, with one
independent server and KV build per arm, two excluded decode-shaped warmups and 50
measured requests/arm. All 150 rows have exact cache hit 0.998046875 and the same
ordered prompt-set hash.

| arm | n | mean ITL | median ITL | stdev |
|---|---:|---:|---:|---:|
| router before | 50 | 31.384303 ms | 31.382890 ms | 0.087388 ms |
| fused int64 IDs | 50 | 31.409895 ms | 31.418194 ms | 0.116905 ms |
| router after | 50 | 31.383527 ms | 31.389046 ms | 0.094746 ms |

The baseline-median midpoint is 31.385968 ms. The candidate therefore regresses
by 0.032226 ms/token (-0.1027%); baseline median drift is only +0.006155 ms. The
paired midpoint-minus-candidate median is -0.023984 ms with bootstrap CI95
`[-0.089206, +0.000647]` ms. Candidate-vs-before is strictly negative at CI95
`[-0.092351, -0.003042]` ms, while candidate-vs-after crosses zero. The promotion
decision is **inconclusive/no-win**, not a serving improvement. Keep the fusion
default-off; do not respond by making a megakernel across distributed dispatch.

Files:

- `harness-full-20260802.json`: complete six-bucket Harness gate.
- `microbenchmark-20260802.json`: process-local eager/graph probe; its event timing
  includes scheduling outliers and is supporting evidence only.
- `nsys-graph-comparison-20260802.json`: graph-node result used for the mechanism
  decision.
- `production_nsys_20260802/`: production stock/candidate graph comparisons,
  per-rank distributions, timing decomposition and hashes for the remote raw
  nsys/SQLite artifacts.
- `fixed_kv_aba_20260802/`: all 3x50 raw rows, warmups, protocol contracts,
  selection hits, summaries and deterministic bootstrap decision.

Raw artifacts remain on B300-M2 under:

- `/mnt/b300-shared/home/qinhaiyan/wwxq/bench_results/router_deepep_ids_nsys_micro_20260802ar`
- `/mnt/b300-shared/home/qinhaiyan/wwxq/bench_results/router_deepep_prod_stock_20260802T2043Z`
- `/mnt/b300-shared/home/qinhaiyan/wwxq/bench_results/router_deepep_prod_fused_20260802T2100Z`
- `/mnt/b300-shared/home/qinhaiyan/wwxq/bench_results/router_deepep_aba_fixedkv_n50_s32768_20260802T2131Z`
