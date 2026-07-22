# Provisional expert-tail and scheduling analysis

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
ABI. Nsight comparison must consequently look for epilogue/store and scheduler
changes rather than claim fewer tensor-core tiles. If the component result is
neutral, this equality is the source-level binding explanation to test against
the collected PM-sampling timeline.
