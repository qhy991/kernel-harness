# Task 28 PSUM versus XOR NCU report

## Question and answer

This profile answers one bounded question: did the conflict-avoiding XOR
permutation in the packed-scale UTCCP transpose reduce shared-memory conflicts
without introducing a larger code-generation cost?

No. XOR reduced total shared-bank conflicts by 2.12% and shared-store conflicts
by 4.83%, but it quadrupled executed shared-store instructions, introduced
844,800 local loads plus 211,200 local stores, increased long-scoreboard and
barrier pressure, reduced tensor-pipe activity, and increased NCU replay
duration from 496.608 us to 500.128 us. The independent unprofiled alternating
gate also measured XOR slower, so the source attempt is rejected.

## Profiling setup

- GPU: NVIDIA B200, CC 10.0, 148 SMs.
- Nsight Compute: 2026.1.1.
- Workload: exact Task 28 W13 PSUM leaf, E32, 32,982 valid rows, 35,200
  aligned rows, K6144, N4096, expected-M1024, packed-int32 activation scales.
- DeepGEMM: pinned post1 commit
  `edcf77b276965de8f03cdc47c23f01b08bf7c7ab`.
- Both arms: `compiled_dims="nk"`, `use_psum_layout=True`,
  `ensure_zero_padding=False`, PDL on, 148 SMs, 100% TC utilization target.
- PSUM DSO:
  `1c2d8c8ea1f6833e3625d831ae396c2fee8d398e9441f929f6b1113ddd6dee97`.
- XOR DSO:
  `5133081624331a7236c91d20ed1063442bd9f816474ebee002ac245b10090eb7`.

Each arm used a standalone Python harness with one warm launch followed by the
one launch selected by `--launch-skip 1 --launch-count 1`. Full plus PM
sampling and source-counter reports were collected through
`with_flexible_gpu.sh` with Task-28-local caches. The reports were parsed with
the NCU Python API helpers, not transcribed from the terminal.

The compressed raw reports are in the sibling
`task28-w13-psum-{stock,xor}-source-20260729/reports/` directories. This
directory contains the machine-readable
[`comparison.json`](analysis/comparison.json), all selected/all-metric
exports, and the reproducible comparison script.

## Headline numbers

| Metric | Stock-source PSUM | XOR-source PSUM | XOR change |
| --- | ---: | ---: | ---: |
| NCU duration | 496.608 us | 500.128 us | +0.709% |
| SM throughput | 82.99% | 81.43% | -1.88% |
| Tensor pipe, elapsed | 76.01% | 74.71% | -1.70% |
| Eligible warps/cycle | 0.1156 | 0.1047 | -9.42% |
| Long-scoreboard ratio | 10.272 | 11.577 | +12.71% |
| Barrier ratio | 4.168 | 4.655 | +11.69% |
| Total shared conflicts | 3,843,628 | 3,762,095 | -2.12% |
| Shared-load conflicts | 466,884 | 518,315 | +11.02% |
| Shared-store conflicts | 3,161,522 | 3,008,925 | -4.83% |
| Shared-store instructions | 211,348 | 844,948 | +299.79% |
| Local load/store instructions | 0 / 0 | 844,800 / 211,200 | introduced |

The NCU duration is explanatory only. The unprofiled three-series AB/BA
performance result is the gate and rejected XOR with aggregate estimators
0.98418x pooled, 0.98572x order-balanced, 0.99015x AB, and 0.98131x BA.

## Six-dimension analysis

### 1. SM occupancy and launch geometry

Both binaries launch 148 CTAs of 256 threads in 74 two-CTA clusters: one
measured wave on 148 SMs. Both use 50 registers/thread and 214,828 bytes of
shared memory/block. Shared memory limits residency to one CTA/SM and eight
active warps/SM, giving 12.5% theoretical and about 12.52% achieved occupancy.
XOR does not change launch geometry or recover occupancy.

### 2. Thread-block balance

The one-wave persistent launch avoids a partial tail wave. Average active
warps/SM are 8.009 for PSUM and 8.015 for XOR; the per-SM extrema are
7.854–8.090 and 7.871–8.094 respectively. The PM traces show sustained
long-scoreboard activity across the active interval, not a candidate-only
long-tail imbalance. The runtime endpoint distribution is identical in both
arms.

### 3. Instruction stalls and source hotspots

XOR raises long-scoreboard pressure by 12.71% and barrier pressure by 11.69%;
eligible warps fall 9.42%. PC sampling agrees: long-scoreboard samples rise
18,173 → 18,688 and barrier samples 7,492 → 7,620. The source cubins lack
`.debug_line`, so the source report maps these samples only to `?:0`.
Attribution is therefore limited to exact PC/SASS and aggregate metrics; no
fabricated C++ line is claimed.

### 4. Tensor Core utilization

Tensor-pipe activity falls from 76.01% to 74.71% of elapsed peak. Codegen
evidence independently proves that both variants retain 16
`tcgen05.mma.cta_group::2` PTX operations and 16 `UTCQMMA.2CTA` SASS
operations, so the decline is not a loss of the cooperative MMA contract. It
reflects more non-MMA work and waiting around unchanged useful MMA work.

### 5. SM utilization timeline

Both PM traces are broadly flat through their active intervals with persistent
long-scoreboard pressure. XOR has 499 active long-scoreboard samples versus
492 for PSUM and a slightly longer elapsed interval. The helper could not
extract B200 SM/DRAM throughput time-series instances for these reports, so no
stronger overlap or sawtooth claim is made.

### 6. Memory access pattern

DRAM traffic is effectively unchanged: reads move only +0.006% and writes
+0.259%. L1/L2 hit rates improve slightly, but this does not offset the
instruction cost. XOR reduces shared-store wavefronts 2.49%, while
shared-load wavefronts rise 3.91%. More importantly, the scalar four-phase
transpose expands shared stores fourfold and produces compiler local traffic.
NCU reports zero formal “spilling requests”; the local instructions therefore
indicate compiler-materialized local arrays/non-constant indexing rather than
a ptxas spill counter.

## Code-generation invariant

The exact measured cubins and isolated same-key rebuilds have identical SASS
and resource text. CUBIN container hashes are not byte-identical across NVCC
rebuilds, so the report does not overstate container reproducibility. The
authoritative measured-cache SASS, emitted PTX, resource reports, hashes, and
compressed disassemblies live under
`serving_native/evidence/28_moe_w13_prefill_psum/codegen/{psum,xor}/`.

Both variants preserve:

- PTX `tcgen05.mma.cta_group::2`;
- SASS `UTCQMMA.2CTA`;
- TMEM allocation/load/deallocation;
- TMA and mbarrier operations;
- cluster barriers and the two-CTA launch.

## Decision

Reject and do not dispatch the XOR-source variant. It solves a small portion
of shared-store conflict pressure at a larger scalarization/local-memory cost.
The stock-source PSUM route remains the only candidate worth assessing at the
containing-region gate; that required gate later failed, fixing the overall
campaign outcome as `no-replacement`.
