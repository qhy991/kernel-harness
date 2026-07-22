# Exact raw-pool sparse-MLA tactic experiment

This is the decision-bearing direct leaf workload observed from the real
backend fixture: 513 FP8 pages comprise SGLang's leading 64-slot dummy page and
512 usable pages, and sparse physical indices are offset by 64.

The complete alternating series and its Nsight Systems/Compute collection ran
in one scheduler allocation on physical B200 UUID
`GPU-5b9be10b-5bfc-b658-9b31-f7ae8516dc54`.

## Paired result

Each row is the median of three 30-pair runs.

| Tactic | Candidate p50 (ms) | Paired speedup p50 | Decision |
|---|---:|---:|---|
| stock Q64 Keeps control | 0.887040 | 1.000624x | neutral control |
| Q32 Persistent Swaps | 1.608112 | 0.541023x | reject, 45.90% speed shortfall |
| Q16 Persistent Swaps | 2.924160 | 0.296514x | reject, 70.35% speed shortfall |

Stock-control run 03 moved both arms to about 0.97 ms, and Q16 run 02 moved
both the reference and candidate upward. These are allocation-local transients,
not gains: all decisions use paired ratios, every experimental run is far below
neutral, and the median of three is robust.

## Nsight Compute

| Metric | Q64 Keeps | Q32 Swaps | Q16 Swaps |
|---|---:|---:|---:|
| Kernel duration (ms) | 0.837344 | 1.584960 | 2.897600 |
| Grid / waves per SM | 4096 / 27.676 | 8192 / 55.351 | 16384 / 110.703 |
| Registers/thread | 128 | 128 | 128 |
| Shared memory/block (bytes) | 220672 | 214096 | 184656 |
| Achieved occupancy | 24.821% | 24.683% | 24.983% |
| SM instructions | 364822748 | 713532076 | 1232297777 |
| Global-load instructions | 57344 | 114688 | 229376 |
| Shared-memory instructions | 4262208 | 13052224 | 21580096 |
| FP8 tensor ops | 1168231104512 | 1168231104512 | 1168231104512 |
| TMEM active | 69.48% | 34.84% | 22.07% |
| DRAM reads (MB) | 203.71 | 203.88 | 203.81 |
| DRAM read peak | 3.17% | 1.68% | 0.92% |
| Long-scoreboard ratio | 5.889 | 5.670 | 6.706 |
| Shared-store bank conflicts | 147 | 1851000 | 4111000 |
| Spill instructions | 12928 | 105408 | 0 |

The same tensor work and roughly 204 MB of DRAM reads are spread over 2x/4x
more CTAs. SM instructions rise 1.956x/3.378x and shared-memory instructions
rise 3.062x/5.063x. All variants remain one CTA per SM, so the extra waves buy
no occupancy. Active-cycle max/min is only 1.046x/1.024x/1.016x, excluding a
tail/load-balance explanation.

## Nsight Systems

CUDA launch-correlation joins for the 25 launches issued inside each CPU NVTX
range give:

| Tactic | Kernel mean (ms) | Median (ms) | CUDA-event mean (ms) |
|---|---:|---:|---:|
| Q64 Keeps | 0.831094 | 0.830912 | 0.838970 |
| Q32 Swaps | 1.570242 | 1.567966 | 1.578365 |
| Q16 Swaps | 2.890240 | 2.890106 | 2.895304 |

The CPU NVTX ranges end before GPU synchronization, so temporal
NVTX-filtered summaries are invalid; CUDA events and runtime/GPU correlation
joins are authoritative. Full NCU captures the first identical-shape matching
launch. The earlier compact-pool source report localizes the same cubins' stalls
to cross-warp `SYNCS`/`NANOSLEEP` sites; applying that localization here is an
inference, not a second raw-pool source-counter capture.

## Conclusion

The exact physical pool independently reproduces the compact replay's result.
Q32 and Q16 do not reduce tensor work or memory traffic; they multiply waves,
shared-memory work, and synchronization. Stock Q64 `PersistentKeepsAb` is the
only acceptable selector policy for this bucket.
