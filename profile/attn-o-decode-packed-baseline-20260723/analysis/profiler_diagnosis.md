# Nsight diagnosis

Profiler timings below are causal evidence only. They are not substituted for
the alternating paired acceptance measurements.

## Nsight Systems: direct packed GEMM

Ten launches were collected inside one NVTX range for each variant and bucket.

| Bucket | Stock kernel median | Compiled-N/K median | Kernel speedup |
|---|---:|---:|---:|
| M16 | 28.208 us | 19.104 us | 1.477x |
| M32 | 28.448 us | 25.760 us | 1.104x |

Both use the same 148x256 launch. Kernel names prove that stock has dynamic
N/K while the candidate specializes N=6144 and K=16384. There is one GPU
operation per call; the candidate adds no conversion, packing, or copy kernel.

## Nsight Systems: captured FP8 layer region

Graph-node tracing records ten replays. Every replay has activation quantization
followed by GEMM on stream 141:

| Bucket / variant | Quant median | GEMM median | Sum of kernel medians |
|---|---:|---:|---:|
| M16 stock | 1.872 us | 28.352 us | 30.224 us |
| M16 candidate | 1.984 us | 19.280 us | 21.264 us |
| M32 stock | 2.064 us | 28.480 us | 30.544 us |
| M32 candidate | 2.048 us | 22.896 us | 24.944 us |

The corresponding kernel-sum speedups are 1.421x and 1.225x. Quantization is
unchanged within normal trace variation, and there is no adapter tax on the
device. CUDA-event graph replay, which includes graph-launch effects, reproduced
the direction in two sessions: 1.374x/1.346x at M16 and 1.084x/1.173x at M32.
Every graph comparison had max absolute error zero.

The first graph-level Nsight collection intentionally remains in `reports/`;
it records `cudaGraphLaunch` calls but not graph nodes because Nsight Systems
defaults to whole-graph tracing. The follow-up uses
`--cuda-graph-trace=node` and is the device-node authority.

## Nsight Compute: six dimensions

1. **Launch geometry and waves.** Both variants launch 148 blocks on 148 SMs,
   exactly one wave, so there is no last-wave underfill to remove.
2. **Occupancy and resources.** Dynamic shared memory is 231,212 bytes/block,
   limiting each SM to one 256-thread block and 12.5% theoretical occupancy.
   Achieved occupancy is 12.34-12.44%. The candidate reduces registers from 37
   to 36 but cannot admit a second block; there are no spills.
3. **Compute utilization.** M16 reaches only 13.78% stock / 14.25% candidate SM
   throughput; M32 reaches 27.46% / 27.14%. Tensor-pipe elapsed activity is
   2.21%/2.65% at M16 and 4.40%/4.98% at M32. Compute is not the ceiling.
4. **Memory hierarchy.** All variants read approximately 102 MB. Stock reaches
   3.19/3.16 TB/s DRAM-read bandwidth at M16/M32; the candidate reaches
   3.78/3.62 TB/s. Overall memory throughput rises from 43.09% to 51.27% at M16
   and 42.84% to 48.79% at M32. The nearly invariant bytes establish
   weight-streaming as the dominant data movement.
5. **Warp issue and stalls.** Only about 0.078 eligible warps/scheduler/cycle
   are available. Long scoreboard is the largest stall class
   (13.0-15.5 instructions per issue), followed by barriers at about 5.3-5.7.
   The one-block/SM tcgen05/TMA pipeline is latency-limited as well as
   streaming-limited.
6. **Executable code.** Fixed N/K cut executed instructions by 15.20% at M16
   and 15.72% at M32, and active cycles by 19.89%/14.45%, without changing
   bytes, grid, block, shared memory, or algorithm. See
   `kernel_config_and_sass.md` for the static SASS audit.

NCU instrumentation expands the short kernel and reports duration speedups of
1.185x/1.147x; those are not mixed with the lower-overhead Nsight Systems or
paired-run timings. PM-sampling timelines are qualitative because these kernels
have only 23-29 active samples and no sampled throughput series.

## Binding limit

The stock kernel is not launch-count bound: each call already contains one
DeepGEMM launch, and the captured layer contains only quantization plus GEMM.
It is a one-wave, one-block/SM, weight-streaming tcgen05/TMA kernel with little
eligible-warp latency hiding. Compile-time N/K specialization removes
generalized device instructions and improves effective bandwidth. The remaining
deployment blocker is above the device kernel: Python registry/hit accounting
is paid in eager mode, while CUDA Graph replay amortizes it at capture time.
