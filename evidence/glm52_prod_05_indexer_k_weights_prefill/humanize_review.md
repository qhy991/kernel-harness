# Maintainer-style review of the final indexer experiment

## Comprehension

The fixed NVIDIA checkpoint reaches a BF16 `wq_b` and a fused BF16
`wk_weights_proj`. The stock method schedules wq on the alternate stream and wk
on the current stream, then Q on current and K/cache-store on alternate before
a final current-stream wait. Candidates in the corrected campaign change only
the wk backend or select the method's already-supported single-stream branch.

```mermaid
flowchart TD
    A["BF16 x and q_lora"] --> B["alternate: BF16 ReplicatedLinear wq_b"]
    A --> C["current: BF16 ReplicatedLinear wk_weights_proj"]
    C --> D["split key and head gates"]
    B --> J["stage-1 reciprocal-stream join"]
    D --> J
    J --> E["current: fused Q RoPE/FP8/gate"]
    J --> F["alternate: fused K norm/RoPE/FP8/cache store"]
    E --> G["final current-stream wait"]
    F --> G
    G --> H["compare Q, gates, and complete cache"]
```

## Historical review synthesis

The SGLang human-review corpus sweep covered all 32,639 episodes in the
available June-2026 refresh. The exact DSA-indexer query matched 2 threads/2
PRs/3 comments; broader attention and stream/graph/performance/model sweeps
matched 1,565 threads across 792 PRs (6,003 comments). Recurring maintainer
requirements were exact checkpoint/config selection, dtype-specific evidence,
reproducible commands, quantified synchronization, graph-safe fallback, and
model/topology validation before promotion.

Those standards caused a material pre-finalization correction: the initial
campaign had assumed FP8 `indexer.wq_b` plus generic RoPE. Official pinned
config and safetensors evidence proves BF16 wq with max-position/base
1048576/8000000. The old region evidence is preserved but explicitly
superseded; all final performance conclusions use the corrected campaign.

## Findings

### Blocker: no reproducible performance win

- Direct ATen fused prepare/store paired medians are 1.009863x, 0.980541x, and
  0.997941x.
- Direct TGV medians are 0.568669x, 0.567336x, and 0.517108x.
- The preliminary single-stream trial is 0.974558x, 1.201739x, and 0.971418x;
  its single favorable run is contradicted by two regressions and very wide
  tails. It also changed the linear-method adapter, so an immutable exact-stock
  schedule control is required before schedule attribution.

None meets the shared requirement of stable >=1.03x repeated improvement.

### Blocker: containing/topology acceptance is unavailable

The measured workload ends at fused prepare/store and does not include
score/top-k or the selected DSA attention backend. The first all-GPU dummy run
also used an invalid TP4/DP1/EP1 script and stopped in distributed
initialization before health/request/profile. The script is corrected to
TP4/DP4/EP4, DP attention, DeepEP, and explicitly routed local-M4096 requests,
but has no successful retry yet. The production TP8/DP8/EP8 gate cannot run on
this four-GPU host.

### Major: zero observed overlap does not justify single stream

Corrected stock Nsys launches four kernels and observes zero device-kernel
overlap inside the capture. Its CUDA-event time is 0.885728 ms versus
0.135856-0.140880 ms unprofiled, so absolute gaps and spans are too perturbed
for a production bottleneck claim. Under the same instrumentation,
preliminary single-stream span grows 402.942 -> 757.310 us and host range
1072.645 -> 1581.976 us. The serialized device order is real, but the candidate
also changed host linear dispatch; the relative result therefore motivates the
exact-stock rerun and does not independently measure a production schedule tax.

The exact source dependency graph is two max-gated stages. Capture-local
durations put wq_b and Q on the longer branches (79.136 us combined, 79.6% of
profiled kernel sum), with wk and K on the shorter branches. That is the
supportable critical-path statement; unprofiled launch overhead is not proven.

### Major: correctness scope must stay precise

Each saved result compares reference/candidate once before timing on the same fixed
deterministic tensors. Floating Q/gates use rtol/atol 2e-2; shape and dtype are
exact. The entire re-poisoned uint8 cache is byte-exact. This is adequate for
the recorded pre-check but is not fresh-input or post-timing validation. The
runner now adds a post-series fresh-seed replay; a new GPU artifact is required
before associating that stronger contract with a performance series.

### Warning: LoRA is not validated

The fixed recipe has LoRA disabled. Static inspection found a pre-existing
stale import of a removed module-global fusion flag in the LoRA manager. This
goal does not alter or silently validate that path; any LoRA deployment must
fix and test it separately.

## Recommendation

Do not promote a kernel, backend, or schedule. Keep stock dual-stream SGLang as
the unconditional fallback. A future attempt needs lower-overhead critical-path
evidence before choosing whole-region fusion or another device kernel, followed
by fixed-checkpoint correctness, score/top-k + attention containment, and TP8
end-to-end validation. The reverted K-before-Q source commit is historical evidence only;
its original measurements used the superseded ABI and are not a production
performance claim.
