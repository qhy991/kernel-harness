# GLM-5.2 B300 fusion audit

Date: 2026-08-01

## Decision

Eight phase-specific tasks were added without replacing the existing 28 tasks.
The later exact-contract audit added one more B300-only decode task rather than
silently changing the B200-compatible task:

| task pair | why it belongs in Kernel Harness | production denominator |
|---|---|---|
| `indexer_q_rope_quant_{decode,prefill}` | repeated DSA Q transform whose side-output scale must remain observable | `fused_q_indexer_rope_first_quant` |
| `indexer_k_norm_rope_store_{decode,prefill}` | repeated K transform with a stateful paged-cache write | `fused_k_indexer_norm_rope_store` |
| `moe_swiglu_quant_{decode,prefill}` | largest non-GEMM compute kernel in the short/decode-heavy trace | `silu_and_mul_masked_post_quant` |
| `moe_swiglu_quant_b300_decode` | preserves the traced E=32, physical T=8192 slab and all real decode graph buckets M=1/2/4/8/12/16/32 | the same fused stock callable at exact B300 ABI |
| `router_gemm_topk_{decode,prefill}` | B300 still launches router GEMM and top-k as adjacent kernels | FP32 `linear` then `moe_fused_gate` |

The first three production paths are already fused. They are tasks because there is
measurable residual headroom and a useful exact ABI to optimize, not because the
harness should time a slower decomposition. Router projection plus routing is the
new, still-open fusion boundary.

## Evidence read on B300-M2

Primary captures and reviews:

- `/mnt/b300-shared/home/qinhaiyan/wwxq/bench_results/nsys_op_single/`
- `/mnt/b300-shared/home/qinhaiyan/wwxq/bench_results/nsys_infini_hotspot_20260729T152819Z/`
- `/mnt/b300-shared/home/qinhaiyan/wwxq/bench_results/nsys_s32768_decode_winners_20260730T182858Z/`
- `/mnt/b300-shared/home/qinhaiyan/wwxq/bench_results/nsys_s32768_new_ops_no_opt0_20260801T011304Z/`
- `/mnt/b300-shared/home/qinhaiyan/wwxq/bench_results/nsys_moe_swiglu_valid_cta_20260802c/`
- `/mnt/b300-shared/home/qinhaiyan/wwxq/bench_results/nsys_moe_swiglu_stock_paired_20260802a/`
- `/mnt/b300-shared/home/qinhaiyan/wwxq/bench_results/nsys_moe_swiglu_paired_20260802a/`
- `/mnt/b300-shared/home/qinhaiyan/wwxq/SGLang-DGMK/glm52_opt/default_path_ops_and_shares.md`
- `/mnt/b300-shared/home/qinhaiyan/wwxq/SGLang-DGMK/glm52_opt/e2e_gpu_kern_categories.md`

In the short-prompt, decode-heavy `nsys_op_single/opt0_k2026` capture:

| kernel | GPU time | calls | mean |
|---|---:|---:|---:|
| `silu_mul_quant_varlen_kernel` | 6.7% / 2956.1 ms | 78,000 | 37.899 us |
| fused add RMSNorm | 1.5% / 655.0 ms | 160,056 | 4.092 us |
| `_router_triton_kernel` | 0.5% / 238.5 ms | 76,950 | 3.099 us |
| `router_gemm_kernel` | 0.4% / 196.4 ms | 75,600 | 2.598 us |
| `act_and_mul_kernel` | 0.4% / 185.1 ms | 80,028 | 2.314 us |
| `concat_mla_absorb_q_kernel` | 0.4% / 170.8 ms | 80,028 | 2.135 us |
| `_quantize_k_cache_fast_kernel` | 0.2% / 100.0 ms | 80,028 | 1.250 us |
| fused K indexer norm/RoPE/store | 0.1% / 50.6 ms | 21,546 | 2.348 us |
| fused Q indexer RoPE/quant | 0.1% / 42.1 ms | 21,189 | 1.986 us |

The S=32768 decode trace changes the mix: FlashMLA is 22.0%, DeepEP/NCCL are
prominent, `act_and_mul` is 1.3%, `concat_mla_absorb_q` is 1.2%, fused RoPE is
0.4%, cache quant is 0.2%, router top-k is 0.2%, and the fused Q indexer is 0.1%.
This is why task-level speedup is evidence about a boundary, not an end-to-end
claim.

The full default-path category rollup also assigns 52.5% of GPU kernel time to
NCCL plus DeepEP in its short/decode-heavy capture. Those kernels cannot be modeled
honestly as a single-GPU elementwise fusion task.

### Exact S=32768 critical-path accounting

Across `winners_r1`, the query contains 28200 matched W13/activation/W2 triples:
75 layers x 47 decode iterations x 8 GPUs. The median W13, activation and W2
durations are 100.257 us, 42.305 us and 53.216 us. W13 overlaps the activation
by only 0.640 us; PDL starts W2 0.544 us before the activation finishes. The
median removable activation time is therefore 41.153 us inside a 194.722 us
three-kernel region. A zero-cost activation would cap that region at 1.2680x;
a 2.6 us candidate predicts 1.2469x.

The second winners trace gives the same 42.305 us activation and 41.152 us
removable time. Both OPT0 traces report 42.336 us activation and about 41.216 us
removable time. This agreement is why valid-CTA SwiGLU is the highest-confidence
single-kernel target: its leaf time is not hidden beneath W13/communication.

The machine-readable ABI and all four trace summaries live in
`serving_native/evidence/moe_swiglu_quant_b300/production-contract.json`.

### Paired candidate/stock trace and tail-bucket finding

The paired trace runner arms nsys only after the same fixed-KV invocation has
built all request prefixes. Both captures use S=32768, global BS=128, local
steady M=16, TP8/DP8/EP8, output=48 and the same server flags. Each capture has
28,200 matched triples (75 layers x 47 iterations x 8 ranks).

| median metric | stock | valid-CTA | effect |
|---|---:|---:|---:|
| activation | 42.304 us | 3.008 us | 14.0638x |
| removable activation critical path | 41.152 us | 1.760 us | -95.72% |
| W13-activation-W2 region | 194.849 us | 132.578 us | 1.4697x / -31.96% |

The candidate trace also caught a real dispatch hole. Of its 28,200 activation
launches, 28,125 use grid=128. The remaining 75 are all on DP0 in the final
decode iteration and use the stock grid=65,536. This is consistent with an
unaudited small/tail batch, and the server capture set includes M=1 while the
first allowlist covered only M=16/32. The candidate and Harness now cover all
captured graph buckets M=1/2/4/8/12/16/32.

The repeat fixed-KV trace at
`nsys_moe_swiglu_graph_buckets_20260802d/candidate.sqlite` has 28,200 grid=128
launches, exactly 3,525 per rank, and zero grid=65,536 fallbacks. Its measured
window did not reproduce a small tail, so grid=8 is not required to appear in
every replay; M=1 is covered by per-rank startup selection, graph capture and the
full physical-ABI Harness gate. Against the same stock denominator, the region is
194.849 -> 133.152 us (1.4634x, -31.66%), consistent with the prior -31.96% trace.

The exact decode-window category ranking in
`nsys_moe_swiglu_paired_20260802a/decode_bottlenecks.json` is W13 21.19%, other
DeepGEMM 20.31%, DeepEP 17.07%, W2 11.39% and FlashMLA 6.65%. W13/W2 are balanced
across ranks (duration CV about 0.01), while DeepEP low-latency dispatch has
cross-rank start skew p50=4.784 us and p99=280.974 us. That makes distributed
DeepEP dispatch/combine the next task boundary after closing this graph-tail gap.

The executed follow-up is recorded in
`testbench/docs/GLM52_B300_DEEPEP_MOE_FOLLOWUP_20260802.md`. It promotes MoE
alignment 16 only for CUDA graph capture after 12/12 exact physical-slab bucket
gates, confirms 28.109 ms median TPOT over three fixed-KV samples, rejects QP40
because dispatch+combine regresses 2.58%, and closes padded W2-to-DeepEP zero-copy
as a no-go.

## Production ABI preserved

- Both DSA task pairs use an existing context length of S=65536. Incremental
  prefill appends positions `[S,S+M)`; decode uses one position S for every batch
  row. They do not emulate prefix-zero full prefill.
- The K input is the non-contiguous `kw[:, :128]` view of a 160-wide projection.
  Its page-size-64 cache uses 132 bytes per token: 128 FP8 bytes followed by four
  FP32 scale bytes. Correctness dequantizes and checks only assigned cache rows;
  untouched historical rows are not rewritten.
- The Q result includes both FP8 Q and the head-gate tensor after q-scale folding.
- Masked MoE checks only valid expert rows and returns the production transposed
  packed-UE8M0 scale layout. Padding is poisoned and cannot become a hidden oracle.
- The exact B300 task keeps input `[32,8192,4096]` and output
  `[32,8192,2048]` while checking exactly `M*topk` live routed rows for every
  captured graph bucket. The older task uses a compact synthetic/B200 slab and
  is deliberately retained under its old name.
- Router correctness gates top-k IDs exactly and weights numerically. The parameter
  remains BF16 while the stock path uses its cached FP32 copy.

These choices close the largest gap between a local microbenchmark and the cached
serving path. They do not remove the need to replay the containing SGLang region in
eager and CUDA-graph modes and then measure end-to-end TTFT/ITL.

The expanded seven-bucket B300 gate is
`runs/glm52/moe_swiglu_quant_b300_decode/20260801T182130Z-855918/result.json`:
all seven shapes are byte-exact with `calc_diff=0`, all pass a different post-timing
seed, all win, none regress, and geomean speedup is 2.8357x. Candidate latency is
16.000-16.176 us versus stock 44.784-46.112 us.

The production-configuration fixed-KV confirmation uses DeepEP `low_latency`,
chunked-prefill-size=max-prefill-tokens=8192, mem-fraction-static=0.78,
CUDA-graph max BS=16, S=32768, global BS=128 and output=240. TPOT is
32.717 -> 28.097 ms (1.1644x, -14.12%) with cache hit 0.998. Candidate startup
selects every captured M=1/2/4/8/12/16 bucket on all eight ranks; the baseline
selects none. Raw evidence is
`bench_results/moe_swiglu_graph_buckets_prod_ll_20260802e`.

## Initial B200 execution

All eight stock candidates passed initial and unseen-seed post-timing correctness
on `verda-b200x4` with `calc_diff=0` in representative decode M=16 and prefill
M=1024 probes. Those low-repeat runs establish API and numerical compatibility;
they are not performance verdicts because candidate and reference are identical.

All 20 canonical shapes across the eight tasks subsequently passed the same
correctness and unseen-seed checks in full-shape low-repeat sweeps.

One local variant, `router_jit_gemm`, uses SGLang's JIT router GEMM for decode M<=16
and retains the exact production FP32 path as fallback for larger shapes. Increasing
the inner CUPTI sample from the two-iteration diagnostic to the default 30 iterations
removed the earlier launch-scale variance. Its full eligible decode run is:

`runs/glm52/router_gemm_topk_decode/20260801T053943Z-4007d5/result.json`

- M=16: `calc_diff=0`, exact top-k IDs, 10.096 us versus 27.424 us;
  median 2.721x, conservative p10 2.712x, timing spread 1.010x.
- M=32: exact FP32 fallback, 71.344 us versus 71.615 us; neutral with conservative
  speedup 0.998x and timing spread 1.016x.
- Final status: `COMPLETE_WIN`; 1/2 shapes won, none regressed, and post-timing
  correctness passed on a different seed.

This is a valid harness gate but remains provisional evidence because it was measured
before the new task and candidate were committed, and the shared worktree contains
unrelated user changes. It still needs a clean rerun and validation in the containing
MoE/serving region before production promotion.

## Deferred task candidates

| candidate boundary | evidence | why deferred |
|---|---|---|
| MLA Q concat + RoPE + KV-cache quant/store | concat 0.4-1.2%, RoPE 0.4-0.5%, cache quant 0.2% | crosses attention-module and paged-cache ownership; first define one end-to-end cache mutation/consumer ABI rather than three synthetic outputs |
| FlashMLA split-K + combine | 22.0% in S=32768 decode | already a specialized attention region; treat as a FlashMLA backend task with real block tables/cache, not generic operator fusion |
| DeepEP dispatch/GEMM/combine | large share in both captures | distributed EP synchronization and rank-max latency require a serving-native multi-rank task |
| NCCL collectives + consumers | 31.3% in the default-path rollup | topology/collective problem; invalid as a single-GPU kernel task |

The next additive harness work should start with the MLA cache-mutating region and
the distributed DeepEP containing region. Leaf-only Q/O/indexer wins have previously
shown 10-14% local gains while representing roughly 1% of total GPU kernel time, so
they should not be prioritized without a new fusion mechanism or serving evidence.
