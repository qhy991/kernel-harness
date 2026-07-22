# Compact-pool sparse-MLA tactic experiment

This is the inherited 512-page leaf replay. It is retained as corroborating
evidence; the production decision uses the separately named 513-page raw-pool
workload.

The first scheduler allocation on physical B200 UUID
`GPU-30b619de-87f2-1862-0d07-a595da8fe417` produced the three stock-control
runs, then stopped at candidate import. A second wrapper allocation happened to
select the same GPU, preserved those controls, and collected all Q32/Q16 paired
runs, correctness probes, and profiles. Thus each experimental run is internally
alternating and same-allocation, but the compact stock-control row is not part of
the second allocation. This compact replay is corroborating only; the separately
bundled 513-page raw-pool experiment carries the decision.

## Paired result

Each row is the median of three 30-pair runs.

| Tactic | Candidate p50 (ms) | Paired speedup p50 | Decision |
|---|---:|---:|---|
| stock Q64 Keeps control | 0.873968 | 0.999759x | neutral control |
| Q32 Persistent Swaps | 1.610448 | 0.538534x | reject, 46.15% speed shortfall |
| Q16 Persistent Swaps | 2.933104 | 0.298146x | reject, 70.19% speed shortfall |

Both experimental tactics passed the runner's pre-timing tensor comparison on
the scattered distribution. Q32 and Q16 also passed the separately named
trailing distribution. The eight-request shape correctly failed closed to
stock.

## Nsight Compute

| Metric | Q64 Keeps | Q32 Swaps | Q16 Swaps |
|---|---:|---:|---:|
| Kernel duration (ms) | 0.836384 | 1.587968 | 2.891552 |
| Grid / waves per SM | 4096 / 27.676 | 8192 / 55.351 | 16384 / 110.703 |
| Registers/thread | 128 | 128 | 128 |
| Shared memory/block (bytes) | 220672 | 214096 | 184656 |
| Achieved occupancy | 24.816% | 24.529% | 24.972% |
| SM instructions | 364885074 | 713559665 | 1232378108 |
| Global-load instructions | 57344 | 114688 | 229376 |
| Shared-memory instructions | 4262208 | 13052224 | 21580096 |
| FP8 tensor ops | 1168231104512 | 1168231104512 | 1168231104512 |
| TMEM active | 69.47% | 35.26% | 22.09% |
| DRAM reads (MB) | 203.70 | 203.82 | 205.02 |
| DRAM read peak | 3.175% | 1.673% | 0.924% |
| Shared-store bank conflicts | 135 | 1812697 | 4071592 |
| Spill instructions | 12928 | 105408 | 0 |

The tactics perform the same tensor work and move essentially the same DRAM
bytes. Narrowing Q doubles or quadruples the grid, global loads, shared-memory
work, and synchronization waves without increasing residency: all three remain
one CTA per SM at 25% theoretical occupancy. Q32 also increases spills 8.15x;
both Swaps variants introduce millions of shared-store bank conflicts.

Source-counter sampling attributes 60.53%, 58.60%, and 65.82% of samples to
long scoreboards for Q64/Q32/Q16. The hottest correlated SASS sites are
`SYNCS.PHASECHK...TRYWAIT` loops and `NANOSLEEP.SYNCS`. Packaged cubins provide
SASS correlation but no usable source-line mapping. Active-cycle max/min is
only 1.040x/1.019x/1.010x, so tail imbalance is not the opportunity.

## Nsight Systems

Target-kernel means across 31 launches are 0.831323 ms (Q64), 1.571633 ms
(Q32), and 2.890950 ms (Q16), confirming the paired result.

The CPU NVTX range is popped before event synchronization, so temporal
NVTX-filtered GPU summaries omit asynchronous work. Full target-symbol
summaries and CUDA-event timing are authoritative. NCU `-c 1` captured the
first identical-shape matching launch rather than specifically the later NVTX
iteration. Six unavailable CTC link counters are irrelevant to this
single-GPU experiment.

## Conclusion

The binding limit is the generated kernel's producer/consumer pipeline and
sparse-gather instruction work, not HBM bandwidth, launch count, or a terminal
tail. The source-overlay Q32/Q16 tactic hypothesis is decisively falsified;
stock Q64 `PersistentKeepsAb` remains the fallback.
