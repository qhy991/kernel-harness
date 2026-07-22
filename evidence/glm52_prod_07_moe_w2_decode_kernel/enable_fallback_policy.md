# Production W2 decode enable and fallback policy

Date: 2026-07-22

> **Current policy:** no goal-07 replacement is enabled. Run the reference with
> `SGLANG_GLM52_OPT=0`; the default `serving_safe` profile without an explicit
> operator allowlist also performs no implicit W2 swap. Stock SGLang/DeepGEMM is
> active for every W2 bucket.

## Current table

| Operator | Local M | Scheduling hint | Packed ABI | Required topology | Goal-07 replacement | Active implementation |
|---|---:|---:|---|---|---|---|
| W2 / `moe_down_proj` | 16 | plan 4 | exact int32 UE8M0 | TP8/DP8/EP8 | disabled | stock SGLang/DeepGEMM |
| W2 / `moe_down_proj` | 16 | current source 5 | exact int32 UE8M0 | TP8/DP8/EP8 | disabled | stock SGLang/DeepGEMM |
| W2 / `moe_down_proj` | 32 | plan 8 | exact int32 UE8M0 | TP8/DP8/EP8 | disabled | stock SGLang/DeepGEMM |
| W2 / `moe_down_proj` | 32 | current source 9 | exact int32 UE8M0 | TP8/DP8/EP8 | disabled | stock SGLang/DeepGEMM |
| W2 / `moe_down_proj` | any other/unknown | any | any | any | disabled | stock SGLang/DeepGEMM |

The 4/8 plan workloads and the explicitly named 5/9 current-source probes are
separate evidence lanes. No result from one scheduling hint is transferred to
the other.

## Fail-closed contract for any future promotion

A future static oracle may enable only an individually measured
`operator x local-M x expected_m x ABI x topology x graph-mode` bucket that has
all of the following:

1. at least a 1.03x alternating paired p50 leaf speedup with no correctness
   failure on fresh, separately allocated and poisoned outputs;
2. exact production FP8 and packed int32 UE8M0 tensors, without a timed adapter;
3. preserved stream, output-buffer, recipe, signal, SM-allocation, return-value,
   and CUDA Graph semantics;
4. a non-regressing complete eight-rank DeepEP dispatch -> W13 -> fused
   SwiGLU+quant -> W2 -> DeepEP combine result; and
5. a non-regressing TP8/DP8/EP8 SGLang end-to-end result.

Every unsupported case must call stock without a host read of `masked_m`, a
device synchronization, allocation/copy/pack tax, or process-global tuning
mutation on the serving hot path. In particular, recipe-bearing calls and any
call carrying `overlap_args` remain on stock unless a candidate explicitly
implements and validates those contracts. The existing CPU regression test
checks that SGLang bypasses the GLM52 replacement for recipes/overlap and
preserves stock arguments, SM scope, and return identity.

## Why no bucket is enabled now

Paired GPU results, profiler evidence, graph replay, and full-region acceptance
are still pending. The host also lacks the eight ranks required for production
acceptance. An isolated alignment win, a one-GPU leaf win, or an EP4 diagnostic
would therefore remain disabled pending the unmodified eight-rank gates.

The pinned post1 DeepGEMM grouped-masked API itself lacks the overlap keywords.
That does not prevent measurement of current Blackwell routed W2, where source
disables down/combine two-stream overlap, but it prevents this host from
certifying an overlap-enabled topology. Stock fallback stays active rather than
assuming that contract.
