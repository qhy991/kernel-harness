# Task 34 T3 M4096 router TopK NCU report

**Kernel:** `_router_triton_kernel`, `BLOCK_M=4`, four warps  
**Shape:** FP32 logits `[4096,256]`, FP32 bias `[256]`, TopK 8  
**Target:** NVIDIA B200, SM100, 148 SMs  
**Profiler:** Nsight Compute 2026.1.1  
**Source:** SGLang `bcff32eb5d44b550616499dd5080a761a2bf435a`

## Setup

The harness launches the exact default-off Task 34 T3 callable after ten
untimed warmups. Triton emits line information by default. NCU captures one
kernel inside an explicit CUDA profiler range. The full report includes PM
sampling, while the source report collects per-PC source counters.

## Headline metrics

| Metric | T3 | Source |
|---|---:|---|
| Duration | 12.064 us | `gpu__time_duration.sum` |
| Grid / block | 1024 / 128 | launch metrics |
| Waves per SM | 0.8649 | `launch__waves_per_multiprocessor` |
| Registers/thread | 64 | `launch__registers_per_thread` |
| Achieved occupancy | 36.63% | `sm__warps_active...pct` |
| SM throughput | 35.75% | `sm__throughput...elapsed` |
| DRAM read throughput | 4.57% | `dram__bytes_read...elapsed` |
| L1 hit rate | 16.29% | `l1tex__t_sector_hit_rate.pct` |
| Shared-memory instructions | 479,232 | `smsp__sass_inst_executed_op_shared.sum` |
| Local load/store spills | 0 / 0 | SASS local-op metrics |

T3 is 18.18% slower than stock under NCU. Although it lowers registers/thread
and raises achieved occupancy, it converts the row reduction into heavy
cross-warp/shared-memory work: shared instructions rise 29.25x. Short
scoreboard reaches 3.999 stalled warps per issued warp, compared with 0.427
for stock, and barrier stalls rise from 0.0095 to 1.035.

Source sampling confirms the mechanism. Of 542 samples, 188 (34.7%) are short
scoreboard and 49 (9.0%) are barrier stalls. The hottest location is Triton's
reduction implementation at `standard.py:263`, with 101 short-scoreboard
samples. NCU attributes an estimated 38.59% local opportunity to the MIO
scoreboard dependency. The grid is already below one resource wave; a smaller
persistent grid would reduce fill further without removing this reduction
cost.

## Reproduction

```bash
export PYTHONPATH=<task34-sglang>/python
export TRITON_CACHE_DIR=<this-run>/harness/cache
with_flexible_gpu.sh -- ncu --profile-from-start off --set full \
  --section PmSampling --section PmSampling_WarpStates \
  -k 'regex:_router_triton_kernel' -c 1 \
  -o <this-run>/reports/full_t3 \
  /home/qinhaiyan/Kernel-Harness/.venv/bin/python \
  <this-run>/harness/run_ncu.py

with_flexible_gpu.sh -- ncu --profile-from-start off --set source \
  --section SourceCounters -k 'regex:_router_triton_kernel' -c 1 \
  -o <this-run>/reports/source_t3 \
  /home/qinhaiyan/Kernel-Harness/.venv/bin/python \
  <this-run>/harness/run_ncu.py
```

Raw report SHA256:

- full: `17a7c6bd08aa802b3e936cdcc7410611b6c4a2751ed4b396853145da782d2b23`
- source: `9fef60fadb52c94d3b988fbfd326acc997767616872d52468486687dd32ff678`
