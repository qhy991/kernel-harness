# Round 0 — NCU floor analysis of the fused leader (task8 / D5)

Profiled `fused_splitk_reduce_kernel` (the promoted default) at M=32 via Nsight Compute
on GPU 3 (sm_100 / CC 10.0). Raw CSV: `ncu_fused_M32.csv`, driver: `ncu_driver.py`.

## Key metrics (2 profiled launches, consistent)

| Metric | Value |
|--------|-------|
| GPU Memory Throughput (SoL) | 1.21–1.23 % |
| DRAM Throughput | 1.13–1.14 % |
| Compute (SM) Throughput | 0.80–0.82 % |
| Grid / Block | 16 blocks × 256 threads (nw8) |
| Waves Per SM | 0.05 |
| Achieved Occupancy | 12.0–12.4 % (theoretical 25 %) |
| Registers Per Thread | 126 |
| Duration (under NCU replay) | ~11.6 µs (cold-L2 gate is 9.65 µs; NCU adds replay overhead) |

## Interpretation

The kernel touches **~1 % of both the memory and the compute roofline**. It is therefore
neither bandwidth- nor FLOP-bound: the residual latency is **launch + scheduling +
per-CTA dependency-chain + epilogue** cost — exactly the launch-overhead-bound regime the
plan diagnosed. This is why the two Phase-2 levers that worked were structural, not
arithmetic:

1. **Collapse two launches into one** (fused in-kernel reduction) — removes a full launch
   + inter-launch gap.
2. **Re-arm a reused semaphore instead of a per-call `torch.zeros`** — removes a ~6 µs
   memset launch (microbench) that dominated the ~10 µs span; this alone moved
   min_speedup_conservative 1.147 → 1.403.

NCU flags that the grid runs only **16 blocks on 148 SMs** (Waves/SM 0.05, ~12 %
occupancy) — the kernel is tiny relative to the GPU because the output is a single
`[M,128]` tile split 16 ways. More blocks (higher `split_k`) would raise SM utilization,
but the sweep showed `split_k=24` is unstable (24-way reduction variance) and 8/12 are
slower, so `split_k=16` is the practical sweet spot. The ~1 % throughput means there is no
recoverable memory/compute stall to chase in Triton — the remaining cost is irreducible
launch/scheduling latency.

## D6 decision

The hand-written CuTe-DSL/CUDA stretch (D6) is **not warranted**. It is gated on "Triton
plateaus below 1.25× with NCU confirming launch overhead is the wall." Triton cleared both
1.25× and 1.30× (min_cons **1.403**; M16 1.612, M32 1.403). A raw CUDA kernel could shave a
little more fixed launch overhead, but the target is already exceeded and D6 carries the
highest implementation/correctness cost — out of scope for this round.
