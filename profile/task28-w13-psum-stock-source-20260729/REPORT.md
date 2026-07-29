# Task 28 stock-source PSUM NCU report

## Scope

This is the exact pinned-post1 PSUM leaf used as the denominator for the
bounded XOR source experiment: E32, 32,982 valid rows, 35,200 aligned rows,
K6144, N4096, packed-int32 scales, expected-M1024, PDL on, 148 SMs. The
profiled launch is one warmed kernel selected with NCU launch skip/count.

## Headline

The kernel takes 496.608 us under NCU replay, reaches 82.99% SM throughput and
76.01% tensor-pipe activity, and is limited to 12.5% occupancy by 214,828
bytes of shared memory/block. It launches 148 blocks of 256 threads as 74
two-CTA clusters, uses 50 registers/thread, and runs one wave/SM.

## Six dimensions

1. **Occupancy/geometry:** grid 148, block 256, cluster size 2, one wave,
   50 registers/thread, 12.5% theoretical and 12.51% achieved occupancy.
2. **Balance:** active warps/SM average 8.009 with a tight 7.854–8.090
   per-SM range; there is no partial-wave tail.
3. **Stalls:** long scoreboard is 10.272 cycles/issue and barrier is 4.168;
   PC sampling records 18,173 long-scoreboard and 7,492 barrier samples.
4. **Tensor core:** tensor-pipe activity is 76.01%; codegen proves 16
   `tcgen05.mma.cta_group::2` / `UTCQMMA.2CTA` operations.
5. **Timeline:** long-scoreboard pressure is sustained through 492 active PM
   samples. B200 throughput time-series instances were unavailable.
6. **Memory:** DRAM reads/writes are 1,023,657,984 / 259,804,416 bytes;
   L1/L2 hit rates are 97.86% / 78.51%. Shared loads/stores incur 466,884 /
   3,161,522 conflicts, with no local load/store instructions.

The source-counter report has no usable debug-line mapping and honestly
attributes all samples to `?:0`. See the sibling comparison report for the
full PSUM/XOR diagnosis.

## Artifacts

- `reports/full_psum.ncu-rep.gz`, SHA256
  `083520ecc4fdcf847f02ddf6adb6f2619b65ee3b44259a0995e78a34182eb4f1`
- `reports/source_psum.ncu-rep.gz`, SHA256
  `0fe063b88772dd5ffc4963a4c4a0e5f653ce8c000610d1a8552f092b96be74ae`
- `analysis/metrics_{all,key}_psum.json`
- `analysis/details_psum.txt`, `stall_hotspots_psum.txt`, and
  `pm_timeline_plots.txt`

All collection ran through `with_flexible_gpu.sh` with Task-28-local caches.
NCU timing is diagnostic; unprofiled alternating samples remain authoritative.
