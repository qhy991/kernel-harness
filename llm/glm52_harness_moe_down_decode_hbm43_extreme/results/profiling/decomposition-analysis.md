# Profiling Decomposition — moe_down_proj_decode seed (AC-4 evidence)

GPU: NVIDIA B200 (id 1, idle). torch 2.11.0+cu130, triton 3.6.0, deep_gemm 0.1.4, CUDA 13.2.
Timer for the ladder below: the harness's own CUPTI cold-L2 device-kernel **span** timer
(`testbench.harness.timing.bench_gpu_time_with_cupti`, `span = max(kernel.end) - min(kernel.start)`),
so numbers are directly comparable to `run.sh`. Raw artifacts in this directory:
`pack_ncu_m16.ncu-rep` (NCU), `run_nsys_m16.nsys-rep` (nsys), `decompose_cupti.log`, `capture_kernels.log`.

## What run() actually launches
Exactly **two** device kernels per call (confirmed by CUPTI per-kernel capture and nsys):
1. `_pack_ue8m0_scales` — the fused Triton scale-pack (writes packed `xs`,`ws`).
2. `deep_gemm::sm100_fp8_fp4_gemm_1d1d_impl` — the masked grouped GEMM (`disable_ue8m0_cast=True`).

No hidden memset/allocation kernels appear in the timed window.

## Cold-L2 device-span ladder (harness-consistent)
| Shape | e2e | GEMM floor | pack | e2e−(pack+gemm) gap | e2e HBM% | GEMM HBM% |
|------:|----:|-----------:|-----:|--------------------:|---------:|----------:|
| M=16 | 31.264 µs | 28.368 µs | 2.672 µs | +0.224 µs | 40.99% | 45.18% |
| M=32 | 31.184 µs | 28.320 µs | 2.688 µs | +0.176 µs | 41.84% | 46.07% |

Reference path (`disable_ue8m0_cast=False`, library rebuilds the layout every call): ~46.3 µs / ~28% HBM — i.e. the seed's prepack already recovers ~15 µs vs the library default.

## Recoverable vs irreducible
- **Irreducible (this campaign): the GEMM floor**, ~28.34 µs cold-L2 (~45–46% HBM). It streams `w_fp8` (~100 MB, the bulk of `bytes_hbm`). We preserve it (no NCU evidence yet of recoverable GEMM headroom; replacing it is out of scope unless proven).
- **Inter-kernel gap**: ~0.2 µs in the tight timed loop — negligible. (The multi-hundred-µs gap seen in a cold single-shot capture is host-side Python dispatch between the two launches; it collapses under warmup+tight-loop, and the harness span excludes host dispatch.) **Fusing pack→GEMM to remove the gap buys ~0.2 µs at most — not the lever.**
- **Recoverable: the pack kernel device time**, ~2.67–2.69 µs. NCU (M=16) shows why it is slow, not why it is necessary:
  - `launch__grid_size = 1536`, `block_size = 128`, `waves_per_multiprocessor = 0.65` → the launch does not fill the GPU even once; it is a single partial wave.
  - `gpu__dram_throughput = 0.26%` of peak, `compute_memory_throughput ≈ 3%` of peak, `sm__throughput ≈ 5%`.
  - `dram__bytes_write.sum = 0` → the 786 KB `ws` broadcast write is absorbed by L2 (write-back); it never touches DRAM inside the kernel, so the write is essentially free at BW level.
  - Conclusion: the pack is **latency- / wave-quantization- / launch-drain-bound**, moving <1 MB at ~3% of peak. It is not doing expensive work; it is a tiny, poorly-shaped kernel.

## Memory footprint of the pack (per call)
- Reads: `w_scale (8,48,16) f32` = 24 KB, `x_scale (8,128,16) f32` = 64 KB → ~88 KB.
- Writes: `ws (8,6144,4) i32` = **786 KB** (the weight scale, broadcast across each 128-row N-block), `xs (8,128,4) i32` = 16 KB → ~802 KB.
- The 786 KB `ws` broadcast dominates the output; at B200 L2/HBM write BW this is ~0.1 µs of pure BW, so ~2.5 µs of the current 2.67 µs is pure overhead/latency headroom.

## Budget to targets (GEMM floor treated as fixed)
| Shape | 43% ceiling | pack+gap budget @43% | now | 44% ceiling | pack+gap budget @44% |
|------:|------------:|---------------------:|----:|------------:|---------------------:|
| M=16 | 29.806 µs | **≤ 1.438 µs** | 2.896 µs | 29.128 µs | ≤ 0.760 µs |
| M=32 | 30.342 µs | ≤ 2.022 µs | 2.864 µs | 29.652 µs | ≤ 1.332 µs |

**M=16 is the binding shape**: the pack (incl. gap) must fall from ~2.90 µs to ≤ ~1.44 µs — roughly a 2× cut. M=32 needs only ~0.84 µs cut. The pack cost is nearly M-independent (weight-scale broadcast dominates; only the tiny `xs` activation pack scales with M), so one faster pack kernel serves both shapes.

## Implication for the native pack (task5)
A native CUDA/CuTe/CuTile pack should target the NCU findings directly:
- Raise GPU fill above one wave (more, better-shaped CTAs; grid-stride over the 802 KB output) so the launch is not a single partial wave.
- Fully coalesce the small scale reads and use vectorized (128-bit / `int4`) coalesced stores for the broadcast `ws` write (4 consecutive rows in a 128-row N-block share the same packed int32).
- Keep the activation `xs` pack riding along in the same launch (single-launch, per `BL-20260718-fused-repack-single-launch`).
- Keep the public masked DeepGEMM call with `disable_ue8m0_cast=True` (per `BL-20260718-deepgemm-ue8m0-prepack`), output byte-identical to `deep_gemm.get_mn_major_tma_aligned_packed_ue8m0_tensor`.

Feasibility read: hitting ≤2.02 µs (M=32 @43%) looks very likely; hitting ≤1.44 µs (M=16 @43%) is plausible but not guaranteed — it depends on how low the irreducible single-wave launch/latency floor of a ~0.8 MB kernel is on B200. This is exactly what the native-pack measurement (task7) must settle.
