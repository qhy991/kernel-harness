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
over 75 sparse layers. This is a device-boundary win only. The candidate stays
default-off until the unchanged eight-rank, 32K-KV, global-BS-128, output-240
serving A/B is available.

Files:

- `harness-full-20260802.json`: complete six-bucket Harness gate.
- `microbenchmark-20260802.json`: process-local eager/graph probe; its event timing
  includes scheduling outliers and is supporting evidence only.
- `nsys-graph-comparison-20260802.json`: graph-node result used for the mechanism
  decision.

Raw nsys artifacts remain on B300-M2 under
`/mnt/b300-shared/home/qinhaiyan/wwxq/bench_results/router_deepep_ids_nsys_micro_20260802ar`.
