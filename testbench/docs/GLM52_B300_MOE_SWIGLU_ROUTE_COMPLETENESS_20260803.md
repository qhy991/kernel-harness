# GLM-5.2 B300 MoE SwiGLU route-completeness correction

Date: 2026-08-03

## Decision

The former `cuda_valid_cta` result is invalid and must not be cited as a winner.
It launched `M*topk` non-looping CTAs, but that is one source rank's assignment
count and only the mean receive load after EP exchange. A destination rank owns
`sum(masked_m)` rows, which can be larger. The production diagnostic observed
destination totals `[143,124,114,137,133,126,114,133]` for source M16/topk8, so
the 128-CTA implementation could omit 15 valid rows on the first destination.

The replacement is `cuda_grid_stride`. It keeps a graph-static
`num_real_tokens*topk` CTA pool but advances each CTA's route work ID by
`gridDim.x` until the device-side prefix sum of `masked_m` is exhausted. The pool
size is now explicitly a throughput choice, never a correctness bound.

This changes the scheduling algorithm rather than splitting the same oversized
launch into smaller launches. Every invocation scans the current device
`masked_m`; it does not cache an expert subset from one request. For 143 rows the
scheduler sees 128 CTAs and 15 of them perform a second item. For the 1024-row
single-expert stress, the same 128 CTAs perform eight items each.

Programmatic dependent launch needs a second constraint. A looping CTA may not
trigger W2 after its first work item, because later routed rows are still
unwritten. Each CTA now triggers immediately before its final store, determined
by `work_id + gridDim.x >= sum(masked_m)`. Empty CTAs follow the stock implicit
completion path.

## Harness correction

The historical B300 task is retained and renamed in metadata as a
`source_balanced_proxy`; it is not silently repurposed. Two additive task families
model destination work:

| task | M16 source assignments | M16 destination assignments | distribution |
|---|---:|---:|---|
| `moe_swiglu_quant_b300_decode` | 128 | 128 | multinomial proxy |
| `moe_swiglu_quant_b300_ep_skew_decode` | 128 | 143 | observed receive skew |
| `moe_swiglu_quant_b300_ep_hotspot_decode` | 128 | 1024 | one local expert |

All three retain the production `[32,8192,4096]` BF16 W13 slab, float8 output,
packed int32 UE8M0 scale storage and captured M sweep
`1/2/4/8/12/16/32`. The new task inputs record `source_assignments`,
`received_assignments`, `cta_pool`, `route_profile` and `ep_size` separately.
The cost model uses destination assignments rather than `M*topk` for skewed
tasks.

Serving-native exposes matching `ep_skew` and `ep_hotspot` workloads. Its B300
`expected_m` follows `_DeepEPDispatcherImplLowLatency` exactly:
`(M*EP*topk + E) // E`; production deliberately adds `E`, not `E-1`.

Generated-task bridges may import CUDA from another checkout. Kernel Harness now
honours an optional candidate `artifact_paths()` declaration and freezes those
external source bytes into the pre-timing candidate bundle. This closes the gap
where only a small bridge file identified a materially different `.cuh` build.

## Exact correctness and leaf timing

The standalone B300 validation compares every active FP8 code and packed scale
byte against stock:

| destination work | CTA pool | candidate | stock | mismatches |
|---:|---:|---:|---:|---:|
| 128 | 128 | 14.336 us | 45.760 us | 0 |
| 143 | 128 | 13.856 us | 44.640 us | 0 |
| 256 | 128 | 14.176 us | 45.024 us | 0 |
| 1024 | 128 | 17.184 us | 45.088 us | 0 |

Formal generated tasks use CUPTI cold-L2 device-kernel timing, balanced adjacent
R/C and C/R pairs, warmup 8, repeat 10, 30 inner iterations, poisoned output
buffers and an unseen post-timing seed:

| route profile | shapes | geomean speedup | minimum conservative speedup | audit |
|---|---:|---:|---:|---|
| observed destination skew | 7/7 win | 9.1493x | 8.4163x | OFFICIAL |
| EP8 single-expert hotspot | 7/7 win | 3.4216x | 3.2098x | OFFICIAL |

At M16 the observed-skew kernel is 4.544 versus 41.984 us; the 1024-row hotspot
is 13.056 versus 44.000 us. Every shape has `calc_diff=0`, exact FP8 and packed scale
bytes, post-seed correctness and zero regression.

Official raw results:

- `serving_native/evidence/moe_swiglu_grid_stride_b300/generated-task-ep-skew-20260803/result.json`
- `serving_native/evidence/moe_swiglu_grid_stride_b300/generated-task-ep-hotspot-20260803/result.json`

Serving-native eager and CUDA Graph lanes also pass initial, graph, post-timing
and different-seed checks. Observed-skew eager/graph speedups are 1.9492x/3.6900x
with conservative paired p10 1.8082x/3.5583x. The single-expert hotspot remains
1.9826x/3.2690x with conservative paired p10 1.8555x/3.1110x. These are leaf wins
only; KV tensors are not in this operator ABI.

## PDL-safe 8-GPU profiler result

The route-complete candidate was traced on B300-M2 with the production model,
TP8/DP8/EP8, 32,768-token prompts, global BS 128, local M16, output length 48
and a measured 0.998 cache-hit rate. The same-condition stock trace is retained
as the denominator. Across 28,200 W13 -> activation -> W2 triples:

| median metric | stock | route-complete | change |
|---|---:|---:|---:|
| masked SwiGLU+quant | 42.304 us | 3.776 us | 11.2034x |
| removable activation critical path | 41.152 us | 2.144 us | -94.79% |
| W13-to-W2 containing region | 194.849 us | 155.489 us | 1.2531x / -20.20% |

The activation grid audit records 28,125 launches at grid 128 and the 75-layer
tail at grid 8. It records zero physical-slab grid 65,536 launches. Thus this
trace covers both the steady graph bucket and a tail bucket without reintroducing
the route-incomplete fallback.

After removing the old activation launch tax, the largest summed-duration
categories are W13 23.34%, other DeepGEMM 19.37%, DeepEP 16.02%, W2 12.43% and
FlashMLA 6.33%. DeepEP dispatch is the clearest remaining imbalance: its
per-rank duration CV is 15.59%, while aligned rank start skew is 4.57 us p50,
295.59 us p99 and has a 4.90 ms maximum outlier. Summed CUDA durations include
overlap and waiting, so these percentages rank investigation targets; they do
not by themselves establish end-to-end wins.

Compact profiler evidence is under
`serving_native/evidence/moe_swiglu_grid_stride_b300/nsys-pdl-safe-20260803/`.

## Why the 32K KV state still matters

The activation callable itself does not read KV cache, so changing KV length does
not change its single-GPU math. KV length does change attention cost, memory
pressure, overlap, graph scheduling and the activation's fraction of end-to-end
latency. Therefore leaf speedup cannot be projected directly to TPOT.

Production promotion uses B300-M2, TP8/DP8/EP8, 32,768 cached prompt tokens,
global BS 128, local M16 and DeepEP low latency. Profiler evidence is restricted
to the W13-to-W2 containing region. End-to-end timing uses thirty distinct
fixed-KV prompt batches per independently launched arm in
`winners_before -> swiglu -> winners_after` order. Every arm uses identical
ordered prompt-set hashes; cache counters must report 32704/32768 hits for every
batch. An additional untimed 128-request x 48-token greedy probe must match every
output token ID across all arms.

## Benchmark-script provenance

The fixed-KV promotion driver is deliberately not presented as an upstream
SGLang benchmark. `glm52_opt/scripts/run_moe_swiglu_b300_ab.sh` orchestrates the
three services and `run_fixed_kv_decode_series.py` sends the requests. Both are
project-local audit scripts. A ShareGPT token-plan builder is also project-local.

The execution path is nevertheless the real service: the driver launches
`sglang serve` with the production model, TP8/DP8/EP8, FP8 KV cache, FlashMLA and
DeepEP, then uses the public `/generate`, `/flush_cache`, `/metrics` and
`/server_info` endpoints. Its latency, last-request TTFT, output-throughput and
cache-counter calculations follow SGLang's built-in
`python -m sglang.benchmark.one_batch_server` implementation. The additions are
one cache build per arm, distinct paired suffixes, A-B-A bracketing, exact cache
counter enforcement and full output-ID retention.

The baseline is the previously promoted `combined_winners` stack, not pristine
upstream stock. Only the middle arm additionally enables `moe_swiglu_quant` with
`cuda_grid_stride`. A separate built-in `one_batch_server` result is retained as
a script-provenance cross-check; it is diagnostic because one official-script
row cannot replace the thirty-batch drift and correctness gate.

That cross-check directly resolves
`python/sglang/benchmark/one_batch_server.py` (49,609 bytes, SHA256
`fae46de1b87447bc637dead8618c662cf59c18b9e29b5999223ffc5beb9fd139`).
Under the same B300 TP8/DP8/EP8, S32768, global-BS128 and output-48 contract,
the built-in row moves from 31.765 ms for `combined_winners` to 29.233 ms for
the candidate: -2.531 ms, -7.97%, or 1.0866x. This agrees with the direction
and scale of the natural-token high-N result. Compact provenance and results
are under
`serving_native/evidence/moe_swiglu_grid_stride_b300/builtin-one-batch-crosscheck-20260803/`.

## Labeled 50-example quality gate

An additional GSM8K gate freezes upstream `test.jsonl` (1,319 rows, 749,738
bytes, SHA256
`3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14`),
uses rows 0--4 as the five-shot prefix and scores rows 5--54. Temperature is
zero, top-p is one, maximum output is 512 tokens, the template explicitly sets
`enable_thinking=false`, and any empty response invalidates an arm.

The fresh-service A/B/A score is 49/50 -> 48/50 -> 49/50. A second independent
candidate start again scores 48/50. Both baseline answer vectors are identical;
both candidate answer vectors are also identical. The configurations differ on
exactly dataset index 37: both baselines answer 2 correctly, while both
candidates answer 0. Full prose is much less stable--the baseline starts match
only 18/50 response strings--which is why answer-level retention matters.

A targeted A/B/A then submits only index 37 with `num_threads=1`, CUDA Graph max
BS 1 and proven M1 candidate selection on all eight ranks. All three arms answer
2 correctly. This excludes a deterministic single-request failure for that
question and localizes the 50-request shift to concurrent continuous-batching
and evolving kernel-shape/admission behavior. Fifty examples cannot establish a
population accuracy loss, but the metric is not identical under the requested
small concurrent workload, so it does not clear promotion.

Compact full-response evidence is under
`serving_native/evidence/moe_swiglu_grid_stride_b300/gsm8k50-aba-20260803/`
and
`serving_native/evidence/moe_swiglu_grid_stride_b300/gsm8k-index37-single-aba-20260803/`.

## Promotion status

The old 14.72% TPOT claim is invalid because it came from a route-incomplete
implementation and only one request-level row per launch order. The corrected
candidate completed a thirty-batch random-ID A-B-A at 8.1240% lower midpoint
ITL, but all three output hashes differed and that older runner did not retain
IDs. It therefore remains diagnostic only.

The superseding ShareGPT plan samples 8,192 of 94,145 conversations, tokenizes
3,869 of them and builds 128 independent natural-token streams. Its SHA256 is
`a4e1b1668ef1121242492439094c8c53fc72aef97e6aff213339fdfa6abc0fea`.
Every arm used two warmups and thirty distinct measured batches; every cache-hit
counter was exactly 0.998046875.

Median ITL is 33.302566 -> 30.747176 -> 33.290016 ms. The baseline-midpoint
reduction is 2.549115 ms (7.6559%), with paired-median bootstrap CI95
[2.549494, 2.563912] ms. This is a stable performance result across 3,840 natural
requests per arm, not a one-request expert-subset effect.

Production promotion nevertheless remains blocked on output determinism. The
two baseline probes differ at 4,584/6,144 token positions; candidate distances
to the brackets are 4,551 and 4,697. Thus the candidate is not more divergent
than baseline self-drift, and leaf bytes are exact, but the required exact
end-to-end equality has not passed. `cuda_grid_stride` remains opt-in rather
than joining `combined_winners`.

The labeled subset strengthens that conservative decision: the candidate is
two percentage points below both 50-question baseline brackets and reproduces
the same one-question answer change after a fresh candidate start. The M1
single-request isolation passes, so this is not recorded as a leaf arithmetic
failure; it is recorded as an unresolved concurrent-serving quality shift.

Compact random-ID and ShareGPT A-B-A evidence is retained under
`serving_native/evidence/moe_swiglu_grid_stride_b300/fixed-kv-*-aba30-20260803/`.
Performance JSON filenames include `output_gate_failed` so downstream tooling
cannot silently reinterpret them as promotion results.
