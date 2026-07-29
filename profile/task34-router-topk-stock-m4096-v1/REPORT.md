# Task 34 stock M4096 router TopK NCU report

**Kernel:** `_router_triton_kernel`, stock `BLOCK_M=1`, one warp  
**Shape:** FP32 logits `[4096,256]`, FP32 bias `[256]`, TopK 8  
**Target:** NVIDIA B200, SM100, 148 SMs  
**Profiler:** Nsight Compute 2026.1.1  
**Source:** SGLang `bcff32eb5d44b550616499dd5080a761a2bf435a`

## Setup

The harness invokes the production
`biased_grouped_topk_gpu` interface. FlashInfer is predicate-ineligible for
GLM-5.2 because `1 * 1 < 8`, so the captured kernel is the unified Triton
router. Triton 3.6 invokes `ptxas -lineinfo` by default. The harness performs
ten untimed warmups, then brackets exactly one production call with CUDA
profiler start/stop. NCU selects the first `_router_triton_kernel` inside that
range.

The full report includes `PmSampling` and `PmSampling_WarpStates`; the source
report includes `SourceCounters`. PM sampling has only six to eight active
samples because the kernel is about 10 microseconds, so aggregate counters and
source sampling carry more weight than timeline shape.

## Headline metrics

| Metric | Stock | Source |
|---|---:|---|
| Duration | 10.208 us | `gpu__time_duration.sum` |
| Grid / block | 4096 / 32 | launch metrics |
| Waves per SM | 1.3838 | `launch__waves_per_multiprocessor` |
| Registers/thread | 93 | `launch__registers_per_thread` |
| Achieved occupancy | 23.33% | `sm__warps_active...pct` |
| SM throughput | 37.65% | `sm__throughput...elapsed` |
| DRAM read throughput | 5.40% | `dram__bytes_read...elapsed` |
| L1 hit rate | 46.74% | `l1tex__t_sector_hit_rate.pct` |
| Shared-memory instructions | 16,384 | `smsp__sass_inst_executed_op_shared.sum` |
| Local load/store spills | 0 / 0 | SASS local-op metrics |

The kernel is latency/instruction bound, not DRAM-bandwidth bound. NCU reports
47.24% scheduler cycles with no eligible warp and a theoretical 31.25%
occupancy limited by 93 registers/thread. Its partial second wave has a
theoretical 50% uniform-block tail opportunity, which is the hypothesis tested
directly by Task 34 T1--T3.

Source sampling records 445 samples: wait 100 (22.5%), selected 97 (21.8%),
long scoreboard 77 (17.3%), math-pipe throttle 52 (11.7%), and short
scoreboard 28 (6.3%). There are no local-memory spills. NCU also estimates a
3.711% upper opportunity from non-fused FP32 operations, but this is below the
campaign margin once wrapper and region effects are considered.

## Reproduction

```bash
export PYTHONPATH=<task34-sglang>/python
export TRITON_CACHE_DIR=<this-run>/harness/cache
with_flexible_gpu.sh -- ncu --profile-from-start off --set full \
  --section PmSampling --section PmSampling_WarpStates \
  -k 'regex:_router_triton_kernel' -c 1 \
  -o <this-run>/reports/full_stock \
  /home/qinhaiyan/Kernel-Harness/.venv/bin/python \
  <this-run>/harness/run_ncu.py

with_flexible_gpu.sh -- ncu --profile-from-start off --set source \
  --section SourceCounters -k 'regex:_router_triton_kernel' -c 1 \
  -o <this-run>/reports/source_stock \
  /home/qinhaiyan/Kernel-Harness/.venv/bin/python \
  <this-run>/harness/run_ncu.py
```

Raw report SHA256:

- full: `730d2cb17d12dbf27a2d027080f97a7ba1b976777f5b778f3b8971acb03cb361`
- source: `6db1f95241057031eed91aa88052ef9e528e1c2781a36779dc5c3b1590911df8`
