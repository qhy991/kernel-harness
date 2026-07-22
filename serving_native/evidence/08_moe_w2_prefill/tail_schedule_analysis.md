# Expert-tail and scheduling analysis

This analysis is derived only from the checked-in deterministic router-contract
replay. It is not a checkpoint-derived GLM-5.2 distribution.

For selected replay rank 5, the 32 raw expert counts have minimum 975, maximum
1104, mean 1030.6875, median 1034, and population standard deviation 29.2804.
DeepEP's 128-row alignment produces 13 slabs of 1024 rows and 19 slabs of 1152
rows: 32982 real rows become 35200 allocated rows, with 2218 gap rows (6.3011%
of the aligned slab). Per-expert padding ranges from 1 to 125 rows.

The apparent 6.3% padded-row share is not a 6.3% kernel opportunity. Source
inspection of `deep_gemm/scheduler/gemm.cuh` and the SM100 heuristic shows:

- normal contiguous scheduling launches over the flat aligned M domain and
  reads one `m_indices` group id per M block;
- PSUM scheduling reads one cumulative endpoint per expert and treats each
  expert separately;
- for SM100 M-grouped PSUM, `BLOCK_M` is fixed to DeepGEMM's contiguous-layout
  alignment, currently 128;
- every expert therefore has the same number of M tiles in both forms:
  `ceil(raw_m / 128) == aligned_m / 128`.

PSUM can change tail validity, output-gap zeroing, group-layout traffic, and the
heuristic's expected-M model, but it cannot remove a complete M tile for this
ABI.

## Measured outcome

The primary locked component result is 0.336816 -> 0.316400 ms with a
1.064482x paired median and 1.059181–1.065541x p10–p90. Valid rows consumed by
`ep_gather` passed correctness. The expected-M-none and `compiled_dims=mnk`
controls are indistinguishable from primary; zeroing output gaps is
directionally slower at 0.319440 ms.

Nsight Compute confirms the same 148-block, one-wave grid and unchanged input
TMA traffic. It measures 331.296 -> 313.312 us, global-load instructions
264000 -> 31006, output TMA/TMEM/UTCQMMA work down by a matched 5.545%, DRAM
reads down 23.641%, and long-scoreboard-per-issue 6.312 -> 4.070. Registers
increase 38 -> 50, but shared memory still fixes residency at one CTA/SM and
neither specialization spills.

The evidence therefore supports a cautious explanation: replacing row-wise
group lookup with 32 cumulative endpoints reduces layout-load pressure and
tail-validity/output work inside the same tile count. It does **not** show that
PSUM removes 128-row M tiles or eliminates padded compute, and the two template
specializations change several instruction paths at once. Full details and the
WarpStates-only PM-tail limitation are in
`profile/moe-w2-prefill-psum-vs-stock-20260722b/REPORT.md`.
