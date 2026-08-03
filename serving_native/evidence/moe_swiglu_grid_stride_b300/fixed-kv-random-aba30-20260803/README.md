# Fixed-KV random-ID A/B/A diagnostic (not promotion evidence)

This is the first route-complete `cuda_grid_stride` end-to-end run on B300-M2.
It used TP8/DP8/EP8, S=32768, global BS=128 (local M16), output length 48,
two excluded warmups and thirty distinct measured suffix batches per arm. Every
measured request reported the exact 32704/32768 cache-hit ratio.

The performance-only bracket is strong: baseline medians are 31.440083 and
31.448100 ms ITL, while the candidate median is 28.889583 ms. The midpoint
reduction is 2.554509 ms (8.1240%), and the paired-median bootstrap CI95 is
[2.512696, 2.610304] ms.

This run **failed the output gate and must not be promoted**. The 6,144-token
greedy hashes were all different:

- winners-before: `f90faaded1b9f280df67f5720fb2545377f9a1503ffe06078dce507f47056e6e`
- candidate: `26bd7063dd0ddde303910c0a2fd0ad8c57d79efc45add3390b6708aeaaa7366c`
- winners-after: `3fe88b134f797a340ccecd773e0e6e73c66a36658881f0bd30682c77f12e99e0`

Because the two independently started, unmodified baseline arms also differ,
the hashes do not isolate a candidate correctness fault. This older runner only
retained aggregate hashes, so it cannot localize the drift. The superseding
ShareGPT protocol fixes the service seed and stores every request's output IDs
for pairwise localization. `performance_only_output_gate_failed.json` is kept
strictly as timing/headroom evidence; `OUTPUT_ID_DIFF_bs128.json` records the
`baseline_nondeterministic` classification.
