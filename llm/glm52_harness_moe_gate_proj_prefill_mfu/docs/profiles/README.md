# Preserved profiler evidence — moe_gate/prefill main GEMM

Raw and text-exported NCU + nsys artifacts backing the per-shape binding bounds in
`docs/results.md` (AC-6). Captured on idle **B200 GPU 3** (bracketed by pre/post
`nvidia-smi --id=3 --query-compute-apps=pid` idle checks), deep_gemm 0.1.4, CUPTI cold-L2.

The judged candidate is **byte-identical to the reference** (`sha256 3f96f1f1…73dd`), so
the differential (reference vs best candidate) is **identical dispatch and identical
metrics** on every shape — the reference profile below *is* the candidate profile. No knob
variant won, so nothing else is shipped to profile.

> Note: the raw `*.ncu-rep` / `*.nsys-rep` / `*.sqlite` binaries are kept locally in this
> directory but are gitignored (repo policy at the root `.gitignore`, plus a local
> `.gitignore` for `*.sqlite`). The committed `*.txt` exports carry the **full** per-shape
> metric sections (SpeedOfLight, Occupancy, ComputeWorkloadAnalysis, WarpStateStats,
> MemoryWorkloadAnalysis) and the nsys kernel summaries — the reviewable evidence — and all
> binaries are regenerable byte-for-byte from the exact commands below.

## Files (per shape M ∈ {1024, 2048, 4096})
- `ncu_maingemm_m<M>.ncu-rep` / `.txt` — NCU on the main GEMM `sm100_fp8_fp4_gemm_1d1d_impl`
  (`--kernel-name regex:sm100_fp8 --launch-count 1`), sections SpeedOfLight, LaunchStats,
  Occupancy, ComputeWorkloadAnalysis, WarpStateStats, MemoryWorkloadAnalysis.
- `nsys_call_m<M>.nsys-rep` / `nsys_kernsum_m<M>.txt` — nsys CUDA timeline of one masked
  call (30–60 iters in the `cudaProfilerStart/Stop` region); `cuda_gpu_kern_sum` gives the
  per-kernel time split (main GEMM vs preprocessing chain).

## Exact commands
```bash
# NCU main-GEMM metrics (per shape)
ncu --profile-from-start off --kernel-name regex:sm100_fp8 --launch-count 1 \
  --section SpeedOfLight --section LaunchStats --section Occupancy \
  --section ComputeWorkloadAnalysis --section WarpStateStats --section MemoryWorkloadAnalysis \
  -f -o docs/profiles/ncu_maingemm_m<M> \
  $VENV/python bench/ncu_target.py <M> baseline 3
ncu --import docs/profiles/ncu_maingemm_m<M>.ncu-rep --page details > docs/profiles/ncu_maingemm_m<M>.txt

# nsys per-call kernel timeline (per shape)
nsys profile -o docs/profiles/nsys_call_m<M> -f true -t cuda \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  $VENV/python bench/ncu_target.py <M> baseline 30
nsys stats --report cuda_gpu_kern_sum docs/profiles/nsys_call_m<M>.nsys-rep
```

## Consolidated main-GEMM metrics (from the `.ncu-rep` files above)

| M | NCU Duration | Compute(SM) tput | Memory tput | DRAM tput | Occupancy | Grid×Block | Waves/SM | top pipeline | dominant stall (share) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1024 | 76.19 us | **72.26%** | 64.19% | 30.56% | 12.47% | 148×256 | 1 | TC (72.3%) | MMA/smem scoreboard (56.1%) |
| 2048 | 137.44 us | **81.04%** | 74.12% | 24.74% | 12.52% | 148×256 | 1 | TC (81.0%) | MMA/smem scoreboard (55.9%) |
| 4096 | 270.11 us | **87.73%** | 73.94% | 20.53% | 12.49% | 148×256 | 1 | TC (87.7%) | MMA/smem scoreboard (55.9%) |

Reading (per shape, backed by its own metrics):
- **Tensor Core is the top-utilized pipeline on every shape**, rising 72.3% → 81.0% → 87.7%
  with M. The single dominant warp stall is the MMA/shared-memory scoreboard dependency
  (~56% of stall cycles on all three) — warps waiting on the async tcgen05 MMA and TMA
  data, the signature of a **well-pipelined, tensor-core-bound** GEMM, not a scheduling,
  occupancy, or bandwidth defect.
- DRAM throughput *falls* with M (30.6 → 20.5%): more compute-bound at larger M, never
  memory-bound. Occupancy is a flat 12.5% (shared-memory limited by the warp-specialized
  tcgen05 design) on every shape — not the limiter.
- The low TC utilization at M=1024 (72.3%) is the small-per-expert-M wave/tail effect
  (each expert ≈8 BLOCK_M=128 tiles over a persistent grid of 148), which is exactly why
  M=1024's main-GEMM-only MFU (~56%) is the lowest and furthest from target.

## nsys per-call kernel split (`nsys_kernsum_m<M>.txt`)

| M | main GEMM | scale-pack ×2 | schedule prep (scatter_gather+div_floor+arange) | preprocessing total |
|---:|---:|---:|---:|---:|
| 1024 | 80.5% | 8.8% | 10.7% | ~19.5% |
| 2048 | 87.7% | 5.9% | 6.4% | ~12.3% |
| 4096 | 91.8% | 4.6% | 3.7% | ~8.2% |
