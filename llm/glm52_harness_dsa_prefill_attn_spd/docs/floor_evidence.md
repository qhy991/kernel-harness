# Floor + NCU Evidence — glm52 / dsa_prefill_attn (Prefill)

Idle B200 GPU 0 (`CUDA_VISIBLE_DEVICES=0`). Harness `KDA_HARNESS_ROOT=/home/qinhaiyan/Kernel-Harness`
(git `621586c`, sgl_kernel 0.4.4, torch 2.11.0+cu130, CUDA 13.0). Seed=0.
Candidate == frozen seed, sha256 `05201e7e6fb059fa95f21eeb4b81eeaca06ac02c9ffb6ff58f3d9b4a01982083`.

## Baseline (AC1) — stock `flash_mla_sparse_fwd`, CUPTI cold-L2 device-kernel median

| M | ref_us | AI (FLOP/byte) | bound | achieved TFLOP/s | **MFU** | achieved GB/s | BW% | calc_diff |
|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 1024 | 281.88 | 1289 | compute | 1036 | 46.05% | 803 | 10.0% | 0.0 |
| 2048 | 556.44 | 1547 | compute | 1050 | 46.67% | 678 | 8.5% | 0.0 |
| 4096 | 1109.64 | 1719 | compute | 1053 | 46.80% | 612 | 7.7% | 0.0 |

Log: `docs/logs/baseline_repro.log`. Ridge 281.2 FLOP/byte; AI 1289–1719 ≫ ridge →
**compute-bound**, BW only 8–10%. This is the OPPOSITE regime to the decode DSA task
(which was BW/occupancy-starved at grid=M=16/32). Prefill fills the grid (M CTAs).

## Span / single-launch (AC3)

Committed evidence: `docs/artifacts/nsys/nsys_m1024_kern_sum.txt` (nsys kernel summary).
The timed op is **exactly one launch per `run()`**: `sm100::fwd::head64::sparse_attn_fwd_kernel<...>`
(CuTe/tcgen05, SM90_TMA_LOAD/STORE, head64) shows **7 instances for 7 `run()` calls** (1
launch each), median 273.5 µs (matches the 281.9 µs CUPTI gate). Every radix_sort /
randperm / normal kernel in the trace has 1024–5120 instances = `build_inputs` construction
(per-row `torch.randperm`), OUTSIDE the timed window. The single-kernel span floor IS the
kernel itself — no multi-launch host gap to remove (contrast decode, where split-KV could
shrink a span).

> Raw report `docs/ncu/nsys_m1024.nsys-rep` is **local-only** (repo-root `.gitignore`
> ignores `*.nsys-rep`; regenerable). Regenerate:
> `CUDA_VISIBLE_DEVICES=0 nsys profile -o docs/ncu/nsys_m1024 -t cuda python profiling/profile_dsa.py --M 1024 --iters 5 --warmup 2`
> then `nsys stats --report cuda_gpu_kern_sum docs/ncu/nsys_m1024.nsys-rep`.

## NCU of stock kernel (AC3) — the headroom

Committed evidence: `docs/artifacts/ncu/ncu_m1024_details.txt`, `ncu_m4096_details.txt`
(metric extracts from the NCU reports, cold-L2, `--cache-control all`).

> Raw reports `docs/ncu/ncu_m1024.ncu-rep` / `ncu_m4096.ncu-rep` are **local-only**
> (repo-root `.gitignore` ignores `*.ncu-rep`; regenerable). Regenerate:
> `CUDA_VISIBLE_DEVICES=0 ncu -k regex:sparse_attn_fwd -c 1 --cache-control all --section SpeedOfLight --section Occupancy --section LaunchStats --section SchedulerStats --section WarpStateStats -o docs/ncu/ncu_m1024 python profiling/profile_dsa.py --M 1024 --iters 1 --warmup 0`.

| Metric | M=1024 | M=4096 |
|---|---:|---:|
| Duration (µs) | 274.4 | 1100 |
| **Compute (SM) Throughput %** (top pipe = **Tensor Core**) | **68.15** | **70.70** |
| DRAM Throughput % | 22.88 | 21.52 |
| L2 Hit Rate % | 72.0 | — |
| Grid Size | 1024 | 4096 |
| Block Size / Regs per thread | 384 / 128 | 384 / 128 |
| Waves Per SM | 6.92 | 27.68 |
| **Theoretical Occupancy %** | **18.75** | 18.75 |
| Achieved Occupancy % | 17.63 | 17.61 |
| Block Limit (registers / smem) | **1 / 1** | 1 / 1 |
| Active Warps / Scheduler | 2.83 | 2.84 |
| **No-Eligible-warp cycles %** | **59.87** | 59.07 |
| Warp cycles / issued instr | 7.05 | — |

### Diagnosis
- **Tensor-Core-pipe bound at 68–71% SoL.** ALU pipe 28% (gather index math, softmax),
  Mem Pipes Busy 57%. Not memory bound (DRAM 22%, L2 hit 72%).
- **Occupancy wall (mild form):** register (128/thread) + smem pin the kernel to
  **1 CTA/SM** → theoretical occupancy 18.75%, only ~11 active warps/SM. Grid is fully
  populated (6.9–27.7 waves), so this is NOT grid-starvation — it is per-SM warp
  starvation. 59–60% of cycles have **no eligible warp**: too few resident warps to
  hide the MMA→shared-memory scoreboard latency (43% of the 7.05 stall cycles are
  short-scoreboard waits on smem, i.e. MMA operands not yet staged).

### Compute (TC-SoL) ceiling — the floor that governs the fix
At 68.15% TC SoL (M=1024), a hypothetical 100%-TC-utilized kernel would take
274 × 0.6815 ≈ **187 µs → ~1.47×**. At M=4096: 1.41×. So the ≥1.15× target sits
**inside** the tensor-core ceiling — headroom EXISTS on paper (contrast decode, where
the gather floor equalled the ceiling → hard no-go). The realizable question: can extra
resident warps (2 CTAs/SM, or a warp-specialized producer/consumer that overlaps gather
+ MMA) cut the 60% no-eligible-warp cycles enough to lift TC SoL from 68% past ~78%
(the 1.15× line)?

### Mechanism candidates (feed T3 / Codex)
1. **FlashMLA/sgl-kernel fork** — reduce per-CTA register/smem to fit 2 CTAs/SM, or
   rebalance producer(TMA)/consumer(MMA) warps to raise eligible-warp count. Risk: the
   kernel is DeepSeek/NVIDIA-tuned; smaller tiles may drop MMA efficiency and net-lose.
2. **Task-local CuTe/CUDA single-launch sparse MLA** with in-kernel FP32 reduce and a
   deeper software pipeline / persistent scheduler to hide the smem scoreboard stall.
   Highest ceiling, highest effort/risk.

Constraints reaffirmed: single-launch, in-kernel FP32 reduce; forbidden = BF16
partial+LSE merge, pure Triton, DeepGEMM/FlashInfer primary, .venv overwrite.
