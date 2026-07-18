I have the key evidence now. One important nuance: reducing `num_sms` can improve last-wave fill numerically, but it also lowers concurrent CTAs, so it only wins when the tail-wave reduction beats the lost parallelism and any persistent scheduling overhead.
**1. Waste-only MFU ceiling**

Your assumption is directionally right: with logical-flop MFU, eliminating padded-row work improves MFU roughly in proportion to `actual padded row work / useful logical row work`, assuming the kernel body throughput and overheads stay unchanged.

One nuance: from the inventory numbers, the tile waste appears to be measured as `extra_rows / useful_rows`, not `extra_rows / padded_rows`.

Example for `M=1024`: `sum_masked=8192`, and `6.25%` implies `512` extra rounded rows, i.e. `8704 / 8192 = 1.0625`.

So the ceiling is:

| Shape | Baseline MFU | Tile-waste gain | Waste-only MFU ceiling | Still needs to 65% |
|---:|---:|---:|---:|---:|
| `M=1024` | `47.85%` | `1.0625x` | `50.84%` | `1.278x` |
| `M=2048` | `55.98%` | `1.0391x` | `58.17%` | `1.117x` |
| `M=4096` | `57.41%` | `1.0156x` | `58.31%` | `1.115x` |

If instead the waste percentages were defined as `extra_rows / padded_rows`, the formula would be `MFU / (1 - waste)`, giving about `51.04% / 58.26% / 58.32%`. But your inventory values match `extra/useful`, so the more defensible ceilings are `50.8% / 58.2% / 58.3%`.

No shape reaches 65% from perfect tail-tile elimination. `M=1024` remains far away; `M=2048` and `M=4096` still need about `11-12%` more after all recoverable row-rounding waste is gone.

Also: the capacity pad is not a comparable recoverable compute term if the masked scheduler already walks only `ceil(masked_m[e] / 128)` blocks per expert. It is allocation/static-shape slack, not executed GEMM rows, unless NCU or code inspection shows extra blocks are actually launched.

**2. Caller-visible lever ranking**

For this exact `K=2048, N=6144, E=8, BLOCK_M/N=128` geometry, I would rank the visible levers like this:

| Rank | Lever | Realistic MFU gain | Why |
|---:|---|---:|---|
| 1 | `set_num_sms` | `0-3%` typical, maybe a little more on `M=2048` | Only lever with plausible direct impact on wave/tail shape. Current last-wave util is `52% / 16% / 92%`; `M=2048` has the biggest numerical tail. But reducing SMs trades better final-wave fill against lower parallelism, and with ~209 KB SMEM the kernel is likely one CTA/SM, so max-SM launch is usually near optimal unless the tail is pathological. |
| 2 | `set_pdl(True)` | `0-1%`, occasionally small positive/negative | PDL can reduce launch/dependency overhead or improve producer/consumer launch overlap in graph-like pipelines. For a single long compute-bound GEMM body at `95-319 us`, launch-side savings are diluted. It could produce a harness win only if measurement noise and call path overhead dominate p10/p90 comparison, which they probably do not here. |
| 3 | `expected_m` variation | `0-1%` | Since recipe is already locked and scheduler skips empty tail tiles, `expected_m` mostly affects metadata/static assumptions, not tile shape or the actual grouped GEMM body. The sibling gate-proj full surface being `<=1.01x` is strong negative evidence. |
| 4 | `compiled_dims` | `0-1%` unless it changes generated code materially | You state tile/stage/cluster/swizzle are locked in compiled `get_best_config`; current `compiled_dims=nk`. If `M` specialization does not change the body schedule, this is mostly compile-cache/config plumbing. It is worth testing for evidence, not worth expecting a target-closing gain. |
| 5 | `set_tc_util` | likely `<=0%` for target, possibly negative | If this is an occupancy/throttling hint rather than a real tile/body change, lowering TC utilization generally cannot improve a compute-bound GEMM unless it avoids a specific scheduler pathology. With AI above ridge and the body already TC-heavy, this is not a credible 1.1-1.3x lever. |

Could any produce a genuine harness win, defined as `ref_p10 / cand_p90 > 1.0`? Yes, barely, but only `set_num_sms` or possibly `set_pdl(True)` are plausible. The expected size is small, likely around noise to low single digits. None of these caller-visible levers plausibly closes the hard target.

The sibling `moe_gate_proj_prefill <=1.01x` result matters: same DeepGEMM family, same visible knobs, same compiled-config lock. That heavily discounts “try knobs harder” as a path to 65%.

**3. Residual gap and NCU evidence**

Yes: after row-rounding waste, the remaining gap is most likely intrinsic throughput of this masked FP8 grouped GEMM body plus unavoidable grouped/masked overheads: per-block dequant, bf16 epilogue/store, tile scheduling, expert-boundary handling, and less-than-perfect wave utilization. For `M=2048/4096`, the residual `~1.115x` is small enough that NCU should decide whether there is a real bottleneck left. For `M=1024`, the residual `~1.278x` after perfect tile waste removal is large enough that caller-side knobs are not a credible answer.

For a rigorous NO-GO, capture one uncontended NCU report per shape, ideally both `--set full` and source counters. The decision should be based on these metric groups:

**Launch and wave/tail**
- `launch__grid_size`
- `launch__waves_per_multiprocessor`
- `launch__shared_mem_per_block`
- `launch__occupancy_limit_shared_mem`
- `launch__occupancy_limit_blocks`
- `sm__warps_active.avg.pct_of_peak_sustained_active`
- `sm__maximum_warps_per_active_cycle_pct`
- `sm__cycles_active.avg/max/min` or the Memory Workload Distribution page
- PM sampling timeline for tail shape:
  - `pmsampling:smsp__warps_issue_stalled_wait.avg`
  - `pmsampling:smsp__warps_issue_stalled_short_scoreboard.avg`
  - `pmsampling:smsp__warps_issue_stalled_long_scoreboard.avg`

**Tensor core / compute SOL**
- `sm__throughput.avg.pct_of_peak_sustained_elapsed`
- `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`
- `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`
- `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`
- If available for this FP8 path, enumerate and capture tensor-op or tcgen05-related instruction/op metrics. The generic B200 doc lists HMMA/BF16 examples, but for DeepGEMM FP8 tcgen05 you should enumerate `action.metric_names()` and search for tensor/tcgen05/mma/f8 counters.

**Memory non-bottleneck confirmation**
- `dram__bytes_read.sum`
- `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`
- `dram__bytes_write.sum`
- `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`
- `lts__throughput.avg.pct_of_peak_sustained_elapsed`
- `l1tex__throughput.avg.pct_of_peak_sustained_active`
- `l1tex__t_sector_hit_rate.pct`
- `lts__t_sector_hit_rate.pct`

**Stalls and source attribution**
- `smsp__issue_active.avg.pct_of_peak_sustained_active`
- `smsp__warps_eligible.avg.per_cycle_active`
- `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`
- `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`
- `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`
- `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`
- `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`
- Source-counter PCs:
  - `smsp__pcsamp_sample_count`
  - `smsp__pcsamp_warps_issue_stalled_wait`
  - `smsp__pcsamp_warps_issue_stalled_short_scoreboard`
  - `smsp__pcsamp_warps_issue_stalled_long_scoreboard`
  - `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`
  - `smsp__pcsamp_warps_issue_stalled_barrier`

A strong NO-GO profile would look like this: high tensor-pipe activity during the steady state, low DRAM/L2 percentage of peak, no dominant fixable long-scoreboard or barrier hotspot, source stalls concentrated around expected MMA/dequant/epilogue regions, and a PM timeline showing only the known wave/tail effect. That would support “near speed-of-light for this DeepGEMM masked body under logical-flop accounting.”

An escalation profile would look different: low tensor active despite compute-bound arithmetic intensity, large `long_scoreboard` or `short_scoreboard` at specific load/dequant lines, barrier stalls, severe per-SM active-cycle imbalance beyond the known tile tail, or PM sampling showing a long utilization ramp/decay not explained by block count.

**4. Missing legitimate lossless/stateless angle**

Given your constraints, I do not see a credible lossless/stateless path to close the full gap.

The only legitimate angles are:

- Convert masked prefill to contiguous grouped GEMM if the API/graph constraints allow it. This is lossless, but not necessarily stateless, and may violate why masked is used. It attacks masked-layout overhead and capacity/static-shape slack more directly than caller knobs.
- Improve scheduling/body inside DeepGEMM: persistent/CLC scheduling, better expert tile ordering, different tile shape/stage/cluster/swizzle, or specialized `M,N,K,E` kernel. But you explicitly say those are locked in compiled `get_best_config`, so this is not caller-visible.
- Fuse adjacent MoE work to amortize reads/writes or epilogue. Usually not stateless at the operator boundary and not applicable if the harness times only this call.
- Change quantization packing, e.g. UE8M0/int-packed re-quantization. You already ruled this out, and the masked API rejects it.
- Exploit harness behavior. Not legitimate for the hard target and would not survive the `candidate == reference` setup.

Bottom line: waste removal caps at about `51% / 58% / 58%`; visible knobs are likely `<=1.03x` and probably `<=1.01x` except possibly `num_sms` on `M=2048`; the remaining gap should be decided by NCU. If NCU shows high steady-state tensor utilization and no fixable stall class, the evidence-backed answer is NO-GO for 65% under the current DeepGEMM masked API and locked config.
