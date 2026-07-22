# External production-validation blocker

Date: 2026-07-22

## Blocking facts

This host has four physical NVIDIA B200 GPUs. The production acceptance gate is
one node with eight ranks at TP8/DP8/EP8. The available four-rank lane is an
independent TP4/DP4/EP4 diagnostic and cannot satisfy or weaken that gate.

In addition, the pinned `sgl-deep-gemm==0.1.4.post1` grouped-masked Python API
does not expose the `enable_overlap`, `max_block_n`, and `signal` keywords. The
current Blackwell routed-W2 source path disables down-GEMM/combine two-stream
overlap and remains measurable without those arguments, but this package cannot
validate an overlap-enabled production branch.

No rank count, scheduling hint, or overlap result will be relabeled:

- M16/M32 are rank-local buckets and are never divided by world size;
- plan `expected_m=4/8` and current-source `expected_m=5/9` remain separately
  named; and
- TP4/DP4/EP4 evidence remains diagnostic, never TP8/DP8/EP8 evidence.

## Production evidence that cannot be completed here

| Required evidence | Status |
|---|---|
| Live EP8 `packed_recv_count` / `masked_m` for M16 and M32 | BLOCKED: eight ranks unavailable |
| Exact eight-rank recipe, SM allocation, stream, signal, overlap args, and selected config | BLOCKED: eight ranks unavailable; overlap-enabled post1 API also unavailable |
| Three uncontended all-stock full-region baselines using maximum rank latency | BLOCKED: eight ranks unavailable |
| Candidate-vs-stock TP8/DP8/EP8 full MoE-region correctness and paired latency | BLOCKED: eight ranks unavailable |
| Production CUDA Graph/overlap replay across dispatch, W13, quant, W2, and combine | BLOCKED: eight ranks unavailable |
| Eight-rank SGLang end-to-end decode comparison | BLOCKED: eight ranks unavailable |

## Useful host work retained separately

The following does not replace the blocked production gate and is currently
`PENDING` unless a raw artifact is linked:

| Available lane | Status |
|---|---|
| Single-B200 exact packed-ABI leaf, alternating paired portfolio | PENDING |
| Nsight Systems / Nsight Compute plus ptxas/PTX/SASS evidence | PENDING |
| Repeated one-GPU leaf CUDA Graph replay | PENDING |
| Four-rank TP4/DP4/EP4 diagnostic | PENDING; must remain labeled EP4 |

Static reachability and ABI evidence is preserved in
[`reachability.md`](reachability.md). Exact package/build identity is preserved
in [`stock_deep_gemm_provenance.json`](stock_deep_gemm_provenance.json) and the
DeepEP diagnostic overlay identity in
[`deepep_overlay_provenance.json`](deepep_overlay_provenance.json).

## Required external lane

Before any bucket is promoted, an eight-B200 environment must:

1. launch the exact current SGLang configuration at TP8/DP8/EP8 with
   `SGLANG_GLM52_OPT=0` and record immutable source, package, model, flags,
   topology, clocks, and import/cache identities;
2. capture live M16 and M32 dispatch outputs, including `masked_m`, 4/8 versus
   5/9 scheduling-hint identity, recipes, streams, graph state, SM reservation,
   overlap/signal arguments, return contract, and selected DeepGEMM config;
3. collect at least three uncontended stock baselines for the W2 leaf, the full
   dispatch -> W13 -> SwiGLU+quant -> W2 -> combine region, and SGLang decode,
   reporting maximum latency across ranks;
4. test only a locally justified candidate and preserve exact tensor/output,
   stream, recipe, signal, overlap, graph, and fallback semantics; and
5. require a >=3% paired p50 leaf win plus non-regressing full-region and
   end-to-end results before enabling that exact bucket.

Until then, every goal-07 bucket remains on stock.
