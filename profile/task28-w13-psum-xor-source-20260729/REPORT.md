# Task 28 XOR-source PSUM NCU report

## Scope

This is the bounded XOR packed-scale-transpose source attempt against the
exact stock-source PSUM denominator: E32, 32,982 valid rows, 35,200 aligned
rows, K6144, N4096, packed-int32 scales, expected-M1024, PDL on, 148 SMs. The
profiled launch is one warmed kernel selected with NCU launch skip/count.

## Headline

The kernel takes 500.128 us under NCU replay, slower than stock-source PSUM's
496.608 us. Although total shared conflicts fall 2.12%, XOR introduces
844,800 local loads and 211,200 local stores, quadruples shared-store
instructions, raises long-scoreboard and barrier pressure, and lowers tensor
activity. The source attempt is rejected.

## Six dimensions

1. **Occupancy/geometry:** unchanged grid 148, block 256, two-CTA clusters,
   one wave, 50 registers/thread, 214,828 bytes shared memory/block, and
   12.5% theoretical / 12.52% achieved occupancy.
2. **Balance:** active warps/SM average 8.015 with a tight 7.871–8.094
   per-SM range; no partial-wave tail explains the regression.
3. **Stalls:** long scoreboard rises to 11.577 (+12.71%) and barrier to 4.655
   (+11.69%); PC samples are 18,688 and 7,620 respectively.
4. **Tensor core:** tensor-pipe activity falls to 74.71%; codegen still proves
   16 `tcgen05.mma.cta_group::2` / `UTCQMMA.2CTA` operations.
5. **Timeline:** persistent long-scoreboard pressure spans 499 active PM
   samples. B200 throughput time-series instances were unavailable.
6. **Memory:** DRAM is effectively unchanged. Shared-store conflicts fall to
   3,008,925, but shared-load conflicts rise to 518,315. Executed shared
   stores rise 211,348 → 844,948, with new local load/store traffic.

NCU's “spilling requests” counter remains zero. The local traffic is therefore
reported as compiler-materialized local arrays/non-constant indexing, not
mislabelled as ptxas spilling. The exact source report lacks debug-line
mapping and resolves only to `?:0`; PC/SASS and aggregate metrics remain valid.

## Artifacts

- `reports/full_xor.ncu-rep.gz`, SHA256
  `66e75eb76d6404bb8c306688fb42814f86983179d07b1a5058d3454261f54840`
- `reports/source_xor.ncu-rep.gz`, SHA256
  `7429248a0a899073692eb42ea43ed3b6435d77e3283ffd5b53a2aa01b90a3f09`
- `analysis/metrics_{all,key}_xor.json`
- `analysis/details_xor.txt`, `stall_hotspots_xor.txt`, and
  `pm_timeline_plots.txt`

All collection ran through `with_flexible_gpu.sh` with Task-28-local caches.
NCU timing is diagnostic; the unprofiled alternating gate independently
rejected XOR.
