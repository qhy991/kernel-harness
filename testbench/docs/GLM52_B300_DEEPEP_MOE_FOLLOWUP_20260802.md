# GLM-5.2 B300 DeepEP and MoE follow-up

Date: 2026-08-02 to 2026-08-03

## Decisions

1. Keep DeepGEMM alignment 16 for W13 and W2 in every audited decode CUDA-graph
   bucket M=1/2/4/8/12/16.
2. Make that policy graph-only. Eager W13 misses the conservative gate and eager W2
   regresses, so eager and unsupported calls retain stock alignment 128.
3. Reject the 40-QP DeepEP configuration. It improves combine and lowers raw waits,
   but worsens the dominant dispatch stage and dispatch+combine total.
4. Reject and revert W2 direct-to-DeepEP registered-buffer zero-copy. The padded
   layout is not accepted by the stock ABIs, formal eager timing regresses, and the
   experimental graph path is unsafe.
5. Do not name a slow link or GPU from raw DeepEP wait columns. Route-normalized
   repeats preserve the logical wait shape across a physical-device rotation while
   absolute counter totals vary by roughly 25%.
6. Treat eager DeepEP as a diagnostic lane only. Correct graph-native dispatch and
   combine are both about 30 us; eager QP tuning is not a production graph gate.
7. Reject graph-entry scheduling changes based on the nsys millisecond tail. An
   unprofiled fixed-KV replay reduces host graph-launch duration by about 188x and
   does not reproduce the every-fourth-replay tail; its remaining optimistic TPOT
   ceiling is below 0.3%.
8. Reject V-apply BMM+quant fusion before o_proj. It removes 78 graph nodes, but
   destroys useful PDL overlap and regresses the production producer-through-GEMM
   boundary by 1.536 us/layer.
9. Keep FlashMLA r2a+c2 opt-in/default-off. Its exact production-graph stack saves
   1.055 us/layer, but a 50+50+50 fixed-KV P1/r2a/P1 serving bracket resolves only
   a +0.0955% midpoint estimate whose paired confidence interval crosses zero and
   whose magnitude is smaller than baseline drift.
10. Reject router-to-DeepEP int64-ID promotion. It removes exactly 150 graph nodes
    and saves 2.944 us/layer in the producer boundary, but exposes a 3.713 us/layer
    longer readiness gap before dispatch; the fixed-KV A-B-A point estimate is a
    0.1027% regression.
11. Use a dedicated post-attention norm/router Harness task with order-balanced
    CUDA Graph capture. The former eager lane falsely called an identity candidate
    a 1.1218x win; balanced graph replay correctly returns 0 wins and 0 regressions.
12. Reject DeepGEMM BF16 residual accumulation as an o_proj/RMSNorm shortcut. It
    reproduces the stored BF16 residual but cannot reproduce normalization of the
    pre-round FP32 sum.
13. Reject the first cooperative and last-CTA norm/router megakernel mechanisms.
    Both are correct, but the cooperative boundary is 20.704 versus 8.672 us at M1,
    and nsys measures the atomic router/top-k kernel at 6.080 us versus 4.384 us for
    the two stock kernels.

The current SGLang campaign head used for the final router serving gate is
`1571b72db014603ebfaad6d59cbbde1740b23b3e` on
`opt/glm52-moe-swiglu-b300-winners`; its production nsys pair was captured at
`ee97170ee4a96b03d7fba84f3cf02fc9fea1ac35` before the generic A-B-A runner-only
follow-up commit.

## Fixed production contract

All decisions target the same serving lane:

| axis | value |
|---|---:|
| host | B300-M2, 8 x NVIDIA B300 SXM6 AC |
| topology | TP8 / DP8 / EP8 |
| KV cache per request | 32768 tokens |
| global decode batch | 128 |
| steady local decode M | 16 |
| CUDA-graph capture buckets | 1, 2, 4, 8, 12, 16 |
| DeepEP mode | low latency |
| max dispatch tokens/rank | 1024 |
| local experts / physical slab | 32 / 8192 |
| top-k | 8 |

The W13/W2 leaf callables do not consume KV tensors directly. KV still matters to
their end-to-end share and overlap, so the final check uses the real fixed-KV server
rather than predicting TPOT from one GPU.

## MoE alignment: graph win, eager no-go

The exact physical-slab M16 formal gate produced opposite mode decisions:

| op | mode | reference | alignment 16 | median speedup | paired p10 | decision |
|---|---|---:|---:|---:|---:|---|
| W13 | eager | 156.144 us | 150.496 us | 1.0347x | 1.0263x | no-go |
| W13 | graph | 139.904 us | 130.336 us | 1.0722x | 1.0619x | pass |
| W2 | eager | 125.680 us | 130.864 us | 0.9663x | 0.9474x | regression |
| W2 | graph | 79.568 us | 73.200 us | 1.0971x | 1.0753x | pass |

This is why the implementation does not remove alignment 16 from W2: its graph
result is stronger than W13 even though its eager result is worse. The correct
boundary is execution mode, not operator name.

Raw formal results:

- `bench_results/b300_moe_w13_alignment16_formal_m16_20260802t/result.json`
  (`83700c3a06314dd48b06b037b9177c78debbfc4ffd58170de72a7389fb6d41b1`)
- `bench_results/b300_moe_w2_alignment16_formal_m16_20260802u/result.json`
  (`c83fcc508c21136eb6883712e7366b84fa1e3e27e750c214e2176d7b7c80865f`)

### Every captured graph bucket

The serving-native registry now exposes each real capture bucket as an independent
task. Twelve out of twelve W13/W2 graph runs passed initial, graph, post-timing
unseen-seed and graph unseen-seed correctness.

| op | M | reference us | candidate us | median speedup | paired p10 |
|---|---:|---:|---:|---:|---:|
| W13 | 1 | 43.888 | 40.448 | 1.0921x | 1.0586x |
| W13 | 2 | 58.208 | 52.368 | 1.0997x | 1.0808x |
| W13 | 4 | 82.800 | 77.632 | 1.0663x | 1.0608x |
| W13 | 8 | 119.536 | 111.904 | 1.0686x | 1.0617x |
| W13 | 12 | 131.312 | 120.608 | 1.0867x | 1.0647x |
| W13 | 16 | 139.552 | 130.080 | 1.0716x | 1.0549x |
| W2 | 1 | 24.448 | 22.912 | 1.0912x | 1.0559x |
| W2 | 2 | 33.728 | 32.240 | 1.0686x | 1.0316x |
| W2 | 4 | 49.120 | 44.704 | 1.0899x | 1.0706x |
| W2 | 8 | 68.624 | 62.496 | 1.1093x | 1.0702x |
| W2 | 12 | 73.680 | 65.872 | 1.1106x | 1.0936x |
| W2 | 16 | 80.272 | 71.904 | 1.0991x | 1.0877x |

W13 geomean is 1.0808x with minimum p10 1.0549x. W2 geomean is 1.0947x
with minimum p10 1.0316x. Raw results and per-file hashes are recorded in
`serving_native/evidence/moe_alignment_b300/validation-20260802.json`.

### Fixed-KV serving non-regression

The new graph-only source was started with the real weights and the previous exact
production settings: low-latency DeepEP, chunked prefill=max prefill tokens=8192,
mem fraction 0.78, graph max BS=16, S=32768, global BS=128 and output=240.

Three TPOT samples were 28.1088, 28.0763 and 28.1471 ms. Median was 28.1088 ms
with stdev 0.0355 ms and cache hit 0.998 in every sample. The historical candidate
under the same contract was 28.097 ms, a difference of only 0.0418%.

Startup hit records contain W13 and W2 for every M=1/2/4/8/12/16 bucket, 75 layers
per bucket. Replay does not re-enter Python dispatch. Raw directory:
`bench_results/moe_graph_only_prod_ll_20260802v`.

## DeepEP rank-max baseline and diagnostics

The exact eight-rank reference measures:

| stage | rank-max median | rank-median max/min |
|---|---:|---:|
| dispatch | 0.287648 ms | 1.0410 |
| combine | 0.043648 ms | 1.1452 |

Dispatch dominates the isolated pair. These are local CUDA-event durations gathered
by rank maximum; they do not provide a shared clock for cross-rank start skew.

The installed `deep_ep 1.2.1+9af0e0d` wait-stat ABI differs from its Python text.
The binary requires one contiguous `int64[8]` vector per process, not an `int64[8,8]`
tensor on each process. The Harness keeps formal timing first, resets counters in a
separate diagnostic lane, then all-gathers the vectors into a global 8x8 matrix.
Counter units and column direction are left unnamed because this installed API does
not define either. The official source at commit `9af0e0d` does not contain the
statistics arguments at all, so the vendor version suffix cannot substitute for
source provenance.

For 30 calls, dispatch's hottest raw column is 5 and combine's is 7. A cyclic
`CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7,0` probe moves dispatch's hot column to 2 while
median latency stays 0.284096 versus 0.284480 ms. The coordinate follows neither a
fixed logical rank nor physical GPU 5, so it is not evidence of one defective link.

The runner also gathers two exact route-load matrices after formal timing:

- expert assignments, counting all top-k assignments;
- unique token routes, counting one token once per destination rank.

Three 15-call route-normalized runs used identical matrices. Expert-assignment
column totals were `[143,124,114,137,133,126,114,133]`; unique-token route totals
were `[90,86,81,85,88,94,77,81]`.

| mapping | dispatch median | total raw wait | hottest column | corr(wait, assignments) |
|---|---:|---:|---:|---:|
| identity A | 0.283680 ms | 36,277,394 | 7 | -0.1734 |
| rotate one | 0.286144 ms | 26,488,344 | 7 | -0.0208 |
| identity B | 0.287680 ms | 27,304,845 | 7 | 0.0350 |

The column shape is repeatable (identity A/B Pearson 0.9329) and survives physical
rotation (Pearson 0.9527), but it is not positively correlated with either route
metric. Columns 6-7 stay hot even though their route counts are not highest. This
rejects both route volume and a fixed physical GPU as the explanation. The raw
counter magnitude is too variable for an optimization gate; the stable shape is
consistent with logical-rank arrival/order effects and must be checked against the
production graph timeline.

## Graph-native DeepEP baseline and Harness correction

The first graph probe exposed two Harness defects rather than a kernel defect:

- `recv_count.tolist()` copied CUDA data to the CPU from inside capture;
- a failed reference-only graph lane could still return exit 0.

The corrected runner exposes a fixed graph-safe receive prefix, compares valid rows
as exact per-expert quantized-byte multisets (receive order is nondeterministic),
checks eager-versus-graph output before and after timing on every rank, and aggregates
all rank verdicts. Both production-capacity graph references then passed:

| stage | graph rank-max median | p95 | max | rank-median max/min |
|---|---:|---:|---:|---:|
| dispatch | 0.029504 ms | 0.030080 ms | 0.033216 ms | 1.0975 |
| combine | 0.029872 ms | 0.030560 ms | 0.031296 ms | 1.0764 |

The production nsys capture independently reports mean device-kernel duration
12.668 us for dispatch and 21.598 us for combine, the same scale as the graph-native
leaf results. By contrast, the 0.28 ms eager dispatch includes a different launch/
arrival regime and must not drive a production graph optimization.

The nsys dispatch duration p50 is roughly 12-14 us per device, so the containing
graph still needed a cross-rank arrival audit before the apparent wait could be
called removable communication work.

## Production graph arrival: nsys tail is a no-go

`testbench/bin/analyze_deepep_graph_arrival.py` now associates each rank's dispatch
kernels with complete `cudaGraphLaunch` windows, rejects partial boundary replays,
discovers the actual dispatch stream per replay, and aligns all 75 layers x two
dispatch phases. Production uses more than one dispatch stream, so assuming one
fixed stream per rank is invalid.

Three independent fixed-KV traces give the same causal boundary:

| trace | complete graphs | first dispatch-stream kernel skew p50 / p99 / max | dispatch skew p50 / p99 / max | correlation |
|---|---:|---:|---:|---:|
| stock | 46 | 264 / 2,435 / 2,530 us | 259 / 2,444 / 2,539 us | 0.999796 |
| valid-CTA | 40 | 365 / 2,401 / 2,581 us | 367 / 2,400 / 2,584 us | 0.999984 |
| all graph buckets | 46 | 198 / 4,149 / 4,599 us | 193 / 4,148 / 4,598 us | 0.999998 |

The latest rank at the first stream kernel and dispatch matches in 44/45, 39/39
and 45/45 steady replays. Thus the quant/attention/router/top-k sequence between
those boundaries carries an existing offset; it does not create the communication
skew. The dominant late rank also changes across traces, so this is not evidence
for a bad fixed GPU or link.

The first dispatch phase's p99 tail after the latest rank arrives is only
15.43-16.71 us. Its second phase completes within 6.86-8.45 us p99 across ranks,
and later-layer dispatch start skew is 8.47-19.08 us p99. Summed DeepEP duration
therefore mostly counts resident waiting; it is not the removable critical tail.

The profiled tail is periodic. In the final candidate trace, graph indices modulo
four have first-dispatch-skew medians 3,081.7, 182.5, 173.8 and 168.5 us. But nsys
also inflates `cudaGraphLaunch` host calls to 4.43-4.55 ms median, so a profiler-free
cross-check was required before changing production scheduling.

The opt-in trace records `time.perf_counter_ns` immediately around asynchronous
`backend.replay`, writes nothing until 40 samples are complete, and does not
synchronize CUDA. It was armed after the exact 32K KV warmup under real weights,
global BS=128, local M=16, eight B300s and DeepEP low-latency:

| unprofiled metric, first sample excluded | result |
|---|---:|
| host replay call p50 / p99 / max | 23.81 / 39.40 / 42.08 us |
| cross-rank call-start skew p50 / p99 / max | 64.25 / 78.99 / 79.22 us |
| modulo-four skew p50 | 65.72 / 67.93 / 63.62 / 62.82 us |
| fixed-KV TPOT / cache hit | 28.2479 ms / 0.998 |

The every-fourth multi-millisecond tail disappears and the API is about 188x
shorter without nsys. Even erasing the largest observed 79.22 us start skew would
save at most 0.2805% of TPOT before paying for a barrier or affinity intervention.
This closes rank pinning, GPU remapping, per-token barriers and DeepEP kernel tuning
from this signal as no-go paths. Raw provenance is in
`serving_native/evidence/deepep_b300/nsys-graph-arrival-20260802.json`.

## QP40 is a no-go

AUTO with 256 experts and EP8 resolves the reference to 32 QPs/rank. Raising it to
40 produced:

| metric | 32 QP | 40 QP | change |
|---|---:|---:|---:|
| dispatch | 0.284096 ms | 0.294624 ms | +3.71% worse |
| combine | 0.044032 ms | 0.041984 ms | -4.65% better |
| dispatch + combine | 0.328128 ms | 0.336608 ms | +2.58% worse |

Raw dispatch wait/call decreased, but the dominant absolute latency regressed. The
QP48/QP64 sweep was therefore stopped rather than optimizing a diagnostic counter.

## W2 to registered DeepEP buffer is a no-go

The DeepEP combine buffer has logical output N=6144 but padded stride 6240. Stock
DeepGEMM requires row-major contiguous output and stock vendor combine asserts a
contiguous BF16 three-dimensional tensor. Relaxing the DeepGEMM check made an eager
prototype numerically correct, but formal paired eager p10 was 0.9520. The
experimental graph path then hit an illegal memory access while the unchanged
reference graph was stable.

The DeepGEMM layout patch was restored before the graph-only serving replay. The
zero-copy candidate remains evidence only and is not a production option.

## Router threshold expansion is a Harness-proxy false positive

The registered `glm52/router_gemm_topk_decode` candidate looked compelling against
its generic Harness reference at M16, but production does not use that reference.
Its real fallback is `sglang.jit_kernel.dsv4.linear_bf16_fp32` (BF16 x BF16 with
FP32 output), and upstream deliberately uses the JIT projection only through M=4
on SM100/SM103.

An exact production comparison swept M=1/2/4/8/12/16, both eager and CUDA graph,
and included the top-k consumer. Top-k IDs were exact for every bucket. The graph
projection+top-k paired results were:

| local M | p50 speedup | p10 speedup | decision |
|---:|---:|---:|---|
| 1 | 1.1691x | 1.0430x | candidate wins |
| 2 | 1.1361x | 1.0298x | candidate wins |
| 4 | 1.2061x | 1.1192x | candidate wins; already selected in production |
| 8 | 1.0399x | 0.9701x | conservative regression |
| 12 | 0.9926x | 0.9249x | regression |
| 16 | 0.8898x | 0.8231x | clear regression |

Therefore the M<=4 production threshold remains unchanged. This also identifies a
Harness realism defect: a candidate-versus-generic-oracle result must not tune a
production dispatch threshold. The exact evidence is under
`serving_native/evidence/router_gemm_b300/`, and atomic recipe 41 preserves the
procedure separately.

## Shared-expert SwiGLU + packed-UE8M0 quant fusion

The final stock trace contains one repeated sparse-layer boundary on every rank:

`shared W13 -> act_and_mul(BF16 write) -> per-token FP8 quant -> shared W2`

The first fused prototype computed the correct mathematical SwiGLU but bypassed the
observable BF16 intermediate write. That changed 58-1392 FP8 codes depending on M.
The corrected kernel explicitly performs FP32 -> BF16 -> FP32 before absmax, scale
selection and packing. A registered unittest now requires byte-exact FP8 codes and
packed UE8M0 scales for M=1/2/4/8/12/16.

The first request-level A/B was invalid even though it looked neutral: the opt-in
guard accepted `uint8`, while the real GLM-5.2 shared-expert down weight is native
`float8_e4m3fn` (`[6144,2048]`, scale `[48,16]`). Nsys still contained all 28,200
old activation+quant pairs. The guard now accepts the exact native FP8 dtype, emits
one bounded selection record per rank, and both runners require stock=0/8 and
candidate=8/8 before timing.

After that correction, paired post-KV nsys gives an unambiguous device result:

| metric | stock | fused | change |
|---|---:|---:|---:|
| calls, all ranks | 28,200 pairs | 28,200 fused | one-for-one |
| calls/rank | 3,525 | 3,525 | exact |
| old pairs remaining in fused | n/a | 0 | pass |
| boundary median | 4.000 us | 1.824 us | 2.193x, -2.176 us/layer |
| 75-layer projection | 300.0 us | 136.8 us | -163.2 us/token |
| rank-median full graph span | 26.256 ms | 26.032 ms | -0.224 ms |

The apparent rank-max graph saving is 1.789 ms, but it is not credible: independent
traces had profiler-induced start-skew medians of about 2.181 ms and 0.331 ms. This
is the same nsys periodic-tail failure class closed earlier. Rank-median span is
supporting evidence; the exact boundary distribution is the mechanism evidence.

The unprofiled serving gate used real weights, eight B300s, S=32K, global BS=128,
local M=16, 99.8% KV hit, output=240, and five independent cache rebuilds per label:

| label | n | median ITL | mean | stdev | min-max |
|---|---:|---:|---:|---:|---:|
| stock | 5 | 27.687 ms | 27.707 ms | 0.083 ms | 27.650-27.852 |
| fused | 5 | 27.698 ms | 27.802 ms | 0.271 ms | 27.653-28.285 |

Thus this is a **device-side winner but not a serving promotion**. The implementation
remains default-off. Its evidence is under
`serving_native/evidence/shared_expert_swiglu_quant_b300/`. Recipes 42, 43 and 44
separately preserve selection proof, intermediate-round correctness and sub-noise
nsys diagnosis.

## Steady-graph filtering and router padded-ID mask fusion

An all-row SQLite ranking initially appeared to contain more than one million
1-3 us PyTorch/CUB helper kernels. That count was not steady decode. The stock
trace has 3,821,977 CUDA kernel rows in total, but device 0 has one captured graph
with exactly 3,041 distinct nodes replayed 47 times. Filtering on graph rows
removes capture/warmup/eager setup contamination and restores the expected
75-layer multiplicity. Atomic recipe 45 records this as a mandatory nsys step.

The graph-only production router sequence at local M=16 is:

| node | calls, all ranks | mean device latency |
|---|---:|---:|
| BF16xBF16->FP32 NVJet projection | 28,200 | 4.523 us |
| cuBLASLt split-K reduce | 28,200 | 2.906 us |
| unified Triton sigmoid/correction/top-k | 28,200 | 3.631 us |
| padded-row top-k ID mask | 28,200 | 1.593 us |

The existing one-kernel router projection cannot replace the first two nodes at
M=16: its graph projection alone is about 12.032 us, slower than the exact
production projection+reduce before top-k. The practical candidate is instead to
fold the final ID mask into the existing top-k store. It is default-off and only
selects for the exact 256-expert/top-8 CUDA path with a live CUDA int32 token-count
scalar, identity expert placement, no EPLB/remap, no route simulation and no
routed-expert capturer.

The default-off implementation and its direct-kernel plus full `select_experts`
tests are committed in SGLang as `7264a8f4a`.

Correctness is byte-exact for top-k weights and IDs over valid-row counts
0/1/2/7/12/15/16. A full `select_experts` probe also proves the intended branch
is selected and produces eight `-1` IDs in the padded M=16 tail row.

Event timing while another eight-GPU service owned the machine showed large
context-scheduling outliers and is not a gate. A process-local nsys trace instead
captured separate stock and fused CUDA graphs and measured only their graph nodes:

| graph-only metric | stock | fused | change |
|---|---:|---:|---:|
| router kernel p50 | 2.496 us | 2.816 us | +0.320 us |
| separate mask p50 | 1.216 us | removed | -1 node |
| exact boundary span p50 | 3.664 us | 2.816 us | 1.301x, -0.848 us/layer |
| 75-layer projection | 274.8 us | 211.2 us | -63.6 us/token |

The trace contains 18 replays per arm. They are interleaved, and the measured
pairs alternate stock/fused then fused/stock. The paired boundary speedup remains
1.165x at its minimum, 1.193x at p10 and 1.302x at p50; therefore temporal order
does not explain the graph-node win.

Thus the mechanism passes the device boundary even though the added scalar load
makes the surviving router kernel slower. The projected saving is only about
0.23% of the current 27.7 ms TPOT, so this remains an experimental candidate until
a clean production containing trace and the identical 32K-KV/global-BS-128
unprofiled A/B resolve it. Evidence is under
`serving_native/evidence/router_pad_mask_b300/`.

## Follow dependencies upward from communication

The graph audit now reconstructs repeated reported-stream neighborhoods around
communication and ranks their producer/consumer boundaries. It deliberately does
not call these CUDA Graph dependency edges: the nsys SQLite export has no edge
table, and several neighbor gaps are negative because persistent kernels,
programmatic-dependent launch, or profiler timestamp semantics allow overlap.
The analyzer therefore supplies candidates; source inspection supplies the tensor
dependency and ABI proof.

The representative stock replay is graphId 2 with 3,041 nodes, three reported
streams and 47 complete replays. Source and the 75-layer multiplicity agree on the
MoE path:

`router projection -> split-K reduce -> router top-k -> padded-ID mask -> int64 copy -> DeepEP dispatch -> W13 -> SwiGLU+quant -> W2 -> DeepEP combine -> shared/routed BF16 add -> next-layer add+RMSNorm -> group quant -> DeepGEMM`

This separates three different optimization classes:

1. A small serialized ABI adapter immediately before communication can be folded
   into its producer. This is a normal guarded kernel fusion.
2. Work after a communication output can be fused with the first source-proven
   compute consumer, but not with raw resident-wait duration.
3. A reduction feeding or following GEMM needs a GEMM-prologue, cooperative or
   persistent megakernel design; ordinary pointwise epilogues cannot preserve its
   semantics.

`testbench/bin/analyze_cuda_graph_fusion_boundaries.py` persists these distinctions,
including negative gaps and explicit `dependency_proven_by_trace=false`. The raw
report and guards are under
`serving_native/evidence/graph_fusion_boundaries_b300/`.

## Router, mask and DeepEP int64-ID fusion

The first source-proven communication-adjacent candidate follows the chain upward
from DeepEP dispatch. Both DeepEP normal and low-latency `dispatch_a` execute
`topk_ids.to(torch.int64)`, and the backend consumes `const long *`. At local M=16
that conversion is a one-block copy of 128 IDs. The new guarded router mode writes
the final masked int64 ABI directly, deleting both the mask and conversion nodes.
It only selects for the same strict router-mask domain plus an actual DeepEP A2A
backend; stock int32 behavior remains the default everywhere else.

The complete B300 Harness task uses S=32768 and all captured M buckets:

| M | median paired speedup | conservative p10 | result |
|---:|---:|---:|---|
| 1 | 1.2987x | 1.2706x | win |
| 2 | 1.2948x | 1.2828x | win |
| 4 | 1.3210x | 1.3001x | win |
| 8 | 1.3078x | 1.2953x | win |
| 12 | 1.3058x | 1.2946x | win |
| 16 | 1.3129x | 1.2844x | win |

All six buckets have byte-exact weights and masked int64 IDs, unseen-seed
post-timing correctness, zero regressions, 1.3068x geomean and 1.2706x minimum
conservative speedup.

The stronger mechanism result comes from a node-traced M16 micrograph with 18
interleaved replays per arm:

| graph-only metric | stock | fused | change |
|---|---:|---:|---:|
| nodes | router + mask + int64 copy | router int64 store | -2 nodes |
| router mean | 2.526 us | 2.729 us | +0.203 us |
| exact boundary p50 | 5.152 us | 2.752 us | 1.895x |
| exact boundary p90 | 5.248 us | 2.880 us | lower |
| 75-layer projection | 386.4 us | 206.4 us | -180.0 us/token |

Paired speedup is 1.700x at minimum, 1.804x at p10 and 1.895x at p50. The
surviving producer does grow, so the saving is calculated from the complete
boundary rather than deleted kernel time alone. This is about 0.65% of a 27.7 ms
TPOT, but remains a device-boundary projection rather than a serving claim.

The later real-weight production trace confirms the graph rewrite but rejects the
critical-path projection. Stock has 3,041 nodes/replay; candidate has 2,891, exactly
removing 75 masks and 75 int32-to-int64 copies. After aligning the 46 complete
replays shared by every stock rank, the producer/adapter boundary improves from
6.720 to 3.776 us p50, saving 2.944 us/layer. However, the last-ID-producer-end to
first-DeepEP-dispatch-start gap grows from 8.384 to 12.097 us. The two dispatch
kernels themselves move only from 20.640 to 20.800 us, while the complete router
through dispatch-pair boundary regresses from 35.713 to 36.704 us. The deleted
adapter work had occupied readiness slack; it was not on the distributed critical
path. Full-graph rank-median p50 improves by 109.061 us, but candidate p90 worsens
from 26,499.806 to 29,379.701 us and is not promotion evidence.

The unprofiled fixed-KV gate then ran 50 measured samples in each arm, ordered
`router_before -> router_ids -> router_after`, with two excluded warmups, S=32768,
cached=32704, global BS=128, output=48 and exact ordered prompt sets. Median ITL is
31.382890 -> 31.418194 -> 31.389046 ms. The baseline midpoint is 31.385968 ms, so
the candidate point estimate is **-0.032226 ms/token (-0.1027%)**, versus only
+0.006155 ms baseline drift. The paired midpoint-minus-candidate median is
-0.023984 ms with bootstrap CI95 `[-0.089206, +0.000647]` ms; candidate-vs-before
is strictly negative at CI95 `[-0.092351, -0.003042]` ms. This is a production
**no-win/default-off** result despite exact node deletion and a local device win.

Evidence is under `serving_native/evidence/router_deepep_ids_b300/`. Recipe 46
preserves direct producer-to-communication ABI fusion; recipe 65 separately
preserves the readiness-slack diagnosis so future agents do not turn exposed
distributed waiting into an unsafe megakernel target.

## Next megakernel surfaces

The dependency audit changes the next-task ranking:

| boundary | observed multiplicity/share | required design | decision |
|---|---|---|---|
| scaled shared/routed BF16 add -> next add+RMSNorm -> quant | 74 complete inter-layer contexts | three-input add+RMSNorm(+quant), preserving routed scale 2.5 and the stored BF16 round | device-region win; fixed-KV E2E neutral; keep default-off |
| per-token group quant -> dynamic DeepGEMM | 411 contexts total; 390 in the three dominant consumer classes; quant producers about 934.6 us/replay for those classes | persistent producer/consumer or cluster-visible staging with exact packed UE8M0 ABI; never repeat row quantization per N tile | dominant source families audited; reopen only with a new backend scheduling mechanism |
| DeepGEMM -> fused add+RMSNorm | 78 contexts; normalization consumer about 352.1 us/replay | cooperative/two-phase megakernel because RMSNorm reduces a complete row and writes residual | investigate after three-input seam |
| dispatch -> W13 and W2 -> combine | 75 contexts; dominant region time | overlap/backend scheduling, not a monolithic kernel across distributed synchronization | do not count resident wait as fusion headroom |

For the highest next source task, algebraic reassociation is not bit-exact. Current
production first stores `bf16(shared + 2.5*routed)`, then adds residual and normalizes.
A candidate must explicitly reproduce that intermediate round inside the fused
kernel. Existing recipe 43 already supplies this correctness guard; it should be
run independently from recipe 46.

## Three-input post-MoE megakernel result

The highest-ranked source task is now implemented as the additive Harness task
`moe_shared_add_norm_quant_b300_decode` and an exact sm100 CUDA candidate. Its
contract is deliberately wider than a normal RMSNorm benchmark:

`combined = bf16(shared + 2.5*routed) -> residual += combined -> normed_bf16 -> FP8 + packed UE8M0 scale`

All four outputs are observable. The normalized BF16 feeds the GLM-5.2 DSA
indexer, and the scale is a byte-packed downstream ABI; neither may be dropped or
validated through a lossy float conversion. The formal S=32768 B300 gate reports:

| M | candidate | stock | paired speedup | conservative p10 | result |
|---:|---:|---:|---:|---:|---|
| 1 | 26.752 us | 64.832 us | 2.4244x | 2.4045x | win |
| 2 | 26.832 us | 65.248 us | 2.4333x | 2.4202x | win |
| 4 | 26.224 us | 63.664 us | 2.4268x | 2.4071x | win |
| 8 | 26.368 us | 64.176 us | 2.4378x | 2.4187x | win |
| 12 | 26.384 us | 64.416 us | 2.4446x | 2.4198x | win |
| 16 | 26.512 us | 64.608 us | 2.4371x | 2.4072x | win |

The corrected run `20260802T085016Z-8f09be` is `OFFICIAL`, exact on timed and
unseen seeds, and wins all six buckets with 2.4340x geomean. It supersedes
`20260802T062316Z-f3dfe8`: that earlier experiment omitted the production routed
coefficient 2.5 from both candidate and reference, so its 1.0326x result is invalid.

The paired production nsys traces contain 47 steady replays on all eight ranks.
Exactly 74 three-node contexts become 74 one-node contexts, reducing graph nodes
from 3,041 to 2,893 (`-148 = 74x2`). The source-proven boundary falls from 7.008 us
to 6.656 us p50, saving 0.352 us/layer; rank-median full-graph p50 falls by
49.155 us. Stock kernel durations overlap, so the boundary span—not their sum—is
the valid deletion ceiling. The candidate nsys long tail is isolated to
`replay_index % 4 == 1`; a 40-sample unprofiled host-launch trace has no periodic
millisecond tail (22.602 us p50, 24.565 us p90).

Source inspection also fixes the integration constraint. With DeepEP enabled,
sparse-layer inputs and outputs use `SCATTERED` mode and the target decoder's
postprocess is trivial, so shared/routed may be carried separately to the next
layer. Generic `post_residual_addition` cannot be reused unchanged: it computes
`hidden + (residual + extra)` and changes BF16 rounding. The production path must
select only for that exact trivial boundary, fall back by first materializing
`bf16(shared+2.5*routed)`, and pass normalized BF16 as the third prequantized tuple
element to the FP8 projection while explicitly selecting that BF16 element for
the parallel NVIDIA DSA indexer. Launch-only preflight proves selection on 8/8
ranks before timing.

The final unprofiled fixed-KV serving A/B is neutral. Stock mean/median ITL is
27.706/27.694 ms; fused is 27.754/27.667 ms. The +0.027 ms median delta matches
the nsys projection `74x0.352 us = 26.048 us`, but one 28.142 ms fused sample
raises its mean and stdev. The candidate therefore stays opt-in/default-off.

Evidence is under
`serving_native/evidence/moe_shared_add_norm_quant_b300/`. Recipes 47, 49 and 50
store packed-metadata comparison, scalar dependency tracing and multi-consumer
ABI splitting as separate atomic experiments.

## q_a producer fusion and cross-stream scheduling result

The next source-proven boundary is also implemented as the additive Harness task
`q_a_norm_quant_q_b_b300_decode`. It fuses only the shared producer:

`qkv_a[:, :2048] (stride 2624) -> RMSNorm -> FP8 group quant -> {q_b, DSA}`

The contract preserves exact normalized BF16 for DSA plus FP8 values and packed
UE8M0 scales for q_b. All M buckets `{1,2,4,8,12,16}` pass exact timed and unseen
correctness. The formal repeat-10 run wins 6/6 shapes at 1.6786x geomean and
1.6608x minimum conservative speedup. This is a producer fusion rather than a
q_b GEMM prologue: with q_b N=16384, a conventional N-tiled prologue would repeat
the same row reduction and quantization many times.

Production profiling exposed the scheduling hazard that an isolated task cannot
model. V1 kept q_b submission first after deleting the standalone quant launch.
In the 21/78 layers that launch a new DSA branch, q_b then moved ahead of DSA;
DSA p50 duration increased from 6.048 to 11.136 us and the two-branch tail from
15.712 to 17.248 us. Despite removing exactly 78 graph nodes, the no-profiler
fixed-KV serving median regressed by about 0.20%.

V2 submits DSA first only on the exact fused path and then q_b. Its paired trace
still removes exactly 78 nodes, lowers the producer boundary p50 from 4.256 to
3.936 us (1.0813x), and improves rank-median full-graph p50 by 108.96 us
(about 0.419%). The local q_b branch starts later and no longer overlaps DSA, so
the final decision uses the complete graph plus order-balanced serving rather
than claiming that every local interval improved.

With real GLM-5.2 FP8 weights on 8xB300, TP8/DP8/EP8, KV=32768/request,
global BS=128, local M=16 and no profiler, five stock-before / five candidate /
five stock-after runs give candidate median ITL 27.6208 ms. Conservative
stock-after comparison is +0.103% median (28.33 us/token) and +0.094% mean
(26.08 us/token); pooled-stock median comparison is +0.170%. This is a small
order-balanced production win, so the path remains opt-in/default-off pending
broader replication. Evidence is under
`serving_native/evidence/q_a_norm_quant_q_b_b300/`. Recipes 51, 52 and 53 keep
strided-view reconstruction, rejection of repeated GEMM-prologue producer work,
and post-fusion heavy-kernel ordering as separate experiments.

## V-apply BMM + quant before o_proj is a production no-go

The next high-frequency seam was first reconstructed from the live BF16 branch,
not from the similarly named FP8 helper:

`BF16 V BMM -> packed group-128 FP8 quant -> o_proj DeepGEMM`

At local M=16, the BMM inputs are `[64,16,512]` with stride
`(512,32768,1)` and `[64,512,256]` with stride `(131072,1,512)`.
Stock `torch.bmm(..., out=batch_major_view)` already writes the parent
`[16,16384]` activation in the exact layout consumed by quantization. There is
no transpose or layout-copy graph node to delete; the attainable mechanism is
only one producer launch/materialization.

The fused Triton producer is byte-exact, including packed UE8M0 scales, over all
six Harness buckets. An early formal result reported a 1.2419x geomean win, but
its own timing protocol was `NO-CUPTI`: the eager CUDA-event fallback measured a
whole Python wrapper and did not reproduce the production CUDA Graph, PDL overlap
or neighboring kernels. That result is retained as false-positive evidence and
the fallback is now classified probe-only.

An isolated node-traced CUDA Graph also looked neutral: the stock producer
boundary was 5.088 us p50 and the W8 fused producer was 5.056 us. The exact
fixed-KV production trace reversed the conclusion:

| production-local metric | stock | W8 fused | change |
|---|---:|---:|---:|
| graph nodes/replay | 3,041 | 2,963 | -78 |
| BMM duration | 5.600 us | n/a | fused |
| quant duration | 5.024 us | n/a | fused |
| BMM/quant PDL overlap | 3.328 us | n/a | preserved in stock boundary |
| true producer span | 7.296 us | 8.896 us | +1.600 us/layer |
| o_proj start offset | 6.848 us | 8.416 us | +1.568 us/layer |
| producer-through-o_proj | 33.280 us | 34.816 us | 0.9559x, +1.536 us/layer |

Reducing the candidate to four warps worsened its producer span to 11.265 us and
the complete chain to 37.216 us, a 3.936 us/layer regression. This closes both
W8 and W4 without spending an unprofiled serving run: the source-proven local
critical boundary already regresses. A conventional V-apply/o_proj megakernel is
also unattractive because every o_proj N tile would repeat the same V reduction
and activation quantization.

Evidence is under `serving_native/evidence/v_apply_quant_b300/`. Recipes 54-60
remain separate atomic checks for runtime branch/dtype tracing, proving a layout
copy exists, reproducing production overlap, measuring the overlapped boundary,
testing containing-graph resource contention, classifying no-CUPTI timing as
probe-only, and aligning complete replays per rank.

## FlashMLA r2a fills the existing kernel pipeline, but serving is inconclusive

The next candidate follows the dependency chain inside the dominant sparse
attention kernel instead of concatenating every adjacent launch into a larger
kernel. The P1 main kernel serialized Q staging and the first KV producer stage
because Q shares a unioned shared-memory range with physical dequant slot 0. r2a:

1. maps logical KV buffer 0 to non-aliased physical slot 1;
2. overlaps the first KV TMA stage with Q TMA+UTCCP;
3. removes only the raw-gather wait whose destination is disjoint from Q; and
4. retains/narrows every RoPE/dequant wait that protects the truly aliased slot.

Allocation size, ring depth, mathematical operations and graph-node count stay
unchanged. This is the useful megakernel mechanism here: fill a proven idle
pipeline stage while preserving ownership barriers. Fusing the following combine
and V BMM monolithically would instead risk losing their existing PDL overlap and
increasing the already 231,632-byte dynamic-shared-memory main kernel.

The exact fixed-KV B300 production trace contains 78 FlashMLA stacks per complete
replay on each of eight ranks. Against a freshly captured P1+c2 denominator:

| production-graph metric | P1+c2 | r2a+c2 | change |
|---|---:|---:|---:|
| sparse main p50 | 18.304 us | 17.248 us | -1.056 us, 1.0612x |
| combine start offset p50 | 14.272 us | 13.216 us | -1.056 us |
| complete main+combine boundary p50 | 21.664 us | 20.609 us | -1.055 us, 1.0512x |
| following V BMM start offset p50 | 21.217 us | 20.192 us | -1.025 us |
| through following V BMM p50 | 26.848 us | 25.792 us | -1.056 us |
| full graph, aligned rank-median p50 | 30,485.512 us | 30,430.407 us | -55.105 us, +0.1808% |
| full graph, aligned rank-max p50 | 30,841.641 us | 30,670.797 us | -170.844 us, +0.5539% |

Thus the local saving reaches the next consumer rather than disappearing inside
the attention stack. It is nevertheless a sub-percent full-graph signal, so it
requires an unprofiled order bracket rather than a single serving comparison.

The measured shared object came from a dirty experiment tree. It was not promoted
by provenance alone. A new clean FlashMLA branch
`goal/glm52-r2a-serving-abi` commits the mechanism and hardened dynamic serving
ABI at `f7fbb4effebbe15508517de9832b234f05f3cfa2`. The clean build has shared-object
SHA256 `7f72ef723eec56669b700c03ab408a33c896c440d93604ba8625edda64ea082c`.
All four device-source hashes, normalized SASS hash and per-function resources are
identical to the measured binary. M16/3073-page and M32/5121-page tests are
bitwise exact for output and LSE over affine, reverse, duplicate and `-1` sentinel
indices. Both B200 and B300 also pass with every non-empty launch tensor placed in
an aligned nonzero-storage-offset view. The clean SO subsequently loaded on 8/8
B300 serving ranks and completed all graph buckets through M=32; the hit record
contains 234 clean-provider selections at M16 and M32, while unsupported buckets
fall back to stock.

The unprofiled serving gate uses the same real-weight lane as the nsys trace:
8xB300, TP8/DP8/EP8, KV=32768/request, global BS=128, local M=16 and output=48.
Each independently started arm builds 32,704 cached tokens once, excludes two
decode-shaped warmups, then measures 50 deterministic unique 64-token suffixes.
All 150 requests report cache hit exactly 0.998046875 and the ordered prompt-set
hashes match across P1-before, r2a and P1-after.

| arm | mean ITL | median ITL | stdev |
|---|---:|---:|---:|
| P1 before | 31.370888 ms | 31.367383 ms | 0.110927 ms |
| r2a | 31.366085 ms | 31.354369 ms | 0.100870 ms |
| P1 after | 31.377238 ms | 31.401287 ms | 0.101123 ms |

The midpoint-of-baseline-medians estimate is a 0.029966 ms/token reduction
(+0.0955%), but P1 median drift is 0.033903 ms. The paired per-request midpoint
effect is +0.018037 ms at the median with bootstrap 95% CI
`[-0.051423, +0.053194]` ms; candidate-vs-before and candidate-vs-after intervals
also cross zero. The serving result is therefore `inconclusive`, not an end-to-end
win. r2a remains opt-in/default-off despite the causal device-boundary improvement.

Evidence is under `serving_native/evidence/flashmla_r2a_c2_b300/`. Recipes 61-64
keep dynamic KV ABI validation, alias-safe pipeline fill, fixed-KV A-B-A drift
bracketing and dirty-binary recovery as four independent experiments.

## Post-attention norm/router megakernel result

The next compute-only dependency surface was reconstructed across all 75 sparse
layers without crossing DeepEP:

`o_proj output + residual -> fused add+RMSNorm -> BF16 router projection -> split-K reduction -> sigmoid/correction/top-8`

The exact fixed-KV production trace aligns 46 complete replays on every rank, for
27,600 sparse-layer samples. At local M=16, p50/p90 kernel durations are 4.544/4.928
us for normalization, 4.544/4.704 us for nvjet projection, 2.944/3.168 us for its
split-K reduction and 3.680/3.808 us for top-k. PDL produces median inter-kernel
gaps of -0.800, -1.472 and -1.088 us, so the valid stock denominator is the complete
12.257 us p50 boundary, not the 15.712 us sum of kernel medians.

The preceding o_proj boundary was also checked across all 78 layers. Its DeepGEMM
is 26.401 us p50 and add+RMSNorm is 4.544 us, with a -0.640 us gap and 30.368 us
complete span. SM100 TMA reduction-add looked like a lower-risk fusion, but the
numerical gate rejected it before timing: the BF16 residual had zero mismatches,
while normalized BF16 differed in 20,488 of 98,304 elements with max absolute
error 0.015625. FlashInfer reduces the unrounded FP32 sum and only separately
stores its rounded BF16 residual, so reloading that residual loses required state.

The additive Harness task `post_attn_norm_router_b300_decode` now uses the exact
production M<=4 dsv3 / M>4 nvjet dispatch, all graph buckets 1/2/4/8/12/16, and a
1.03x conservative threshold. It also exposed and fixed a measurement bug. The
direct identity candidate won 6/6 eager shapes at 1.1218x geomean because Python
launch gaps were included. Separate R->C and C->R graph-capture banks reduce the
same identity sequence to 0 wins, 0 regressions and 6 neutral shapes at 1.0081x
geomean; M16 is about 11.4-11.5 us, the same scale as production nsys.

Two real mechanisms then passed correctness and failed latency:

| mechanism, M=1 | candidate boundary | stock boundary | result |
|---|---:|---:|---|
| 256-CTA cooperative norm/router/top-k, two grid barriers | 20.704 us | 8.672 us | 0.4189x, reject |
| stock norm + last-CTA atomic router/top-k | 10.689 us | 8.608 us | 0.8053x, reject |

The cooperative launch did not fail because of an occupancy mistake. Runtime
residency passed; cuobjdump reports 3,200 shared bytes and 120 registers/thread at
M1, rising to 128 at M16. This proves only deadlock-free feasibility—the two
whole-grid barriers still dominate a short overlapped boundary.

The last-CTA version removes that barrier: every expert CTA publishes its logit,
fences, and increments a completion counter; the final CTA runs top-k. A 100+100
node-traced graph replay resolves the mechanism rather than timing noise:

| nsys kernel median | latency |
|---|---:|
| stock dsv3 router GEMM | 1.824 us |
| stock Triton router top-k | 2.560 us |
| fused last-CTA router/top-k | 6.080 us |

The fused kernel is already 1.696 us slower than the stock pair before containing
graph effects. Expanding the producer CTA to retain 256-way sigmoid parallelism
costs more than the deleted launch; shrinking it serializes sigmoid work. There is
no reason to run an eight-rank serving gate for this mechanism.

During these probes, three different `.cu` builds shared the same recorded
candidate SHA because the Harness hashed only `candidate.py`. The result store now
freezes the entrypoint plus sibling CUDA/C++/config sources before timing, hashes
relative paths and exact bytes, persists that in-memory snapshot, and reviewer-side
audits every file. Recipe 70 keeps that provenance fix independent from the kernel
negative results.

Evidence, the node-traced nsys report and raw Harness results are under
`serving_native/evidence/post_attn_norm_router_b300/`. Recipes 66-71 keep the
pre-round numerical gate, residency proof, graph-replay protocol, barrier-tail
rejection, source-bundle provenance and last-CTA gate as separate experiments.

## Next execution order

1. Keep FlashMLA r2a+c2 default-off. Reopen it only for a stronger mechanism or a
   separately pinned workload where sparse attention has a larger end-to-end share;
   adding repetitions to the same +0.0955% signal is not the next highest-return task.
2. Keep router-to-DeepEP int64 IDs default-off. Production nsys removed exactly 75
   masks and 75 copies, but exposed +3.713 us/layer of readiness slack and the
   fixed-KV A-B-A point estimate regressed by 0.1027%.
3. Keep the completed post-MoE megakernel default-off: it is a 1.0529x production
   graph-boundary win but only a neutral +0.10% median fixed-KV serving result.
4. Keep the completed q_a producer fusion opt-in/default-off: it wins the formal
   Harness gate by 1.6786x and the order-balanced fixed-KV production gate by a
   conservative +0.103% median, after correcting the v1 q_b/DSA order inversion.
5. Reopen one of the 390 dominant `quant -> dynamic DeepGEMM` consumers only with
   persistent producer/consumer or cluster-visible staging that avoids repeated
   row quantization across N tiles; conventional tiled prologues are closed.
6. Treat shared-expert and router-mask fusions as experimental device winners.
   Router-DeepEP-ID now has its own negative serving result; do not repeat it
   without a mechanism that advances communication readiness rather than deleting
   work hidden under that readiness wait.
7. Keep the tested post-attention megakernels closed. BF16 accumulation loses the
   pre-round normalization state, all-resident grid barriers are too expensive, and
   last-CTA router/top-k is slower than the stock kernel pair. Reopen only for a new
   tensor-core/router algorithm that first beats 1.824+2.560 us in node-traced graph
   replay, or an o_proj design that carries the exact FP32 pre-round state without
   global barriers.
8. Gate every new candidate on exact production fallback, proven 8-rank selection,
   byte/semantic correctness, all graph buckets, paired post-KV nsys, and the same
   32K-KV/global-BS-128 unprofiled lane.
9. Do not resume router M>4, eager QP, route remap, padded zero-copy, rank pinning,
   per-token barrier or graph-entry scheduling sweeps without a new production
   mechanism.
