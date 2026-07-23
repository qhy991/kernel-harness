# External validation blockers

## Full GLM-5.2 server

The only discovered local model cache is
`models--nvidia--GLM-5.2-NVFP4`. It is 36 KiB and contains only
`config.json` and `generation_config.json`; `weight_files=0`. The exact
inventory is in `../benchmarks/checkpoint_inventory.txt`.

Consequently the complete SGLang attention region, full-layer decode, and
end-to-end latency/throughput gate cannot be run on this host. The
`Fp8LinearMethod.apply` quant-plus-O-projection region and native CUDA Graph
replay are lower-level containing-region evidence only; neither is relabeled as
a complete model result.

## Production rank count

The host exposes four B200s. Production acceptance is fixed at one-node
TP8/DP8/EP8, so the eight-rank gate is unavailable and remains external.

Attention O projection is rank-local under DP attention (`reduce_results=False`)
and has no independent collective to validate. Repeating the same local GEMM in
four processes would not add a production contract beyond the exact single-rank
ABI and would not substitute for the missing TP8 server. No four-rank result is
therefore fabricated or relabeled.

All CUDA commands in this goal used the required flexible single-GPU wrapper.
The separate all-GPU scheduler was not bypassed. The two allocations and UUIDs
are recorded in `wrapper_allocations.txt`.

## Disposition impact

The candidate clears direct packed-ABI and graph-replay gates, but the integrated
eager path regresses and the complete server/topology policy cannot be measured.
No bucket meets all promotion conditions. Stock fallback remains active for
M16, M32, every execution mode, ABI, shape, and topology.

A future promotion must:

1. provide the full GLM-5.2 checkpoint;
2. run alternating stock/candidate complete-server decode on true
   TP8/DP8/EP8;
3. demonstrate that graph coverage dominates without regressing eager,
   capture-miss, or fallback requests; and
4. retain the exact per-M stock fallback for any losing lane.
