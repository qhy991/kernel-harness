# Task 03 attempt ledger

This ledger is append-only for the 2026-07-29 session.

## A0: production identity

1. **Contract and prior-art freeze — pass.**
   Read the task plan, both shared production contracts, environment audit,
   Task 14 committed report/ledger/review and named raw artifacts, the archived
   FP32-scale source/results/attempt DAG/problem, and the Task 01 plan. Their
   hashes or Git blobs are retained under `a0_contract_20260729a/`.

2. **Environment and exact bases — pass.**
   Kernel-Harness was exactly
   `a648060c502f2ebcdb2126af7ed6f33e49a46cc3`; SGLang was exactly
   `0a723222cf653758dcf5ad677453b226f1981444`. Four B200s, the pinned toolchain,
   CUTLASS 4.2.1, installed DeepGEMM identity, disk headroom, task-local caches,
   missing checkpoint weights, and missing TP8 lane were recorded.

3. **Runtime reachability and ABI — pass.**
   Two independent wrapper runs reached `Fp8LinearMethod.apply` for
   `q_b_proj`, not indexer `wq_b`, with BF16 input/output, FP8 E4M3 operands,
   and packed-int32 UE8M0 scales. The global experiment registry remained
   disabled and untouched. Eager and independent apply-graph outputs were
   exact and reproduced across processes.

4. **Graph and stream topology — pass.**
   Each apply graph has only the production quantizer and exact stock GEMM.
   Current GLM source does not pass the model's alternate stream into its
   attention object, so the generic q_b/indexer overlap branch is unreachable.
   q_a RMSNorm, the 64-head view/split, and reached RoPE remain on the
   attention stream.

5. **Explicit stock-versus-stock control — expected non-win.**
   Three eager leaf series of 50 AB/BA pairs per bucket were retained before
   disassembly completed. The candidate is explicitly marked
   `IDENTITY_CONTROL`, all accounting closes, and every series fails the
   required set of four >=1.03 estimators. These results are controls, not
   candidate timing.

## S0: stock one-SM gate

6. **Exact stock topology — fail; terminal stop.**
   Both selected specializations compile with `kNumMulticast=2`, select
   `Allocator2Sm` and the 2x1SM MMA route, launch cluster 2x1x1, and contain 90
   `UTCQMMA.2CTA` plus zero `UTCQMMA.1CTA`. This triggers the task plan's
   explicit instruction to stop before candidate timing when stock is not
   one-SM.

## Bounded routes after S0

7. **B1 CUTLASS 4.2.1 software-blockwise one-SM — not attempted.**
   The four allowed feasibility tiles were not built or timed because S0 is an
   earlier mandatory stop, not an optimization hypothesis to work around.

8. **B2 native block-scaled one-SM — not eligible.**
   B2 requires a correct B1 candidate within 10% of stock or a retained profile
   identifying software scale application. No B1 candidate exists.

9. **B3 profile-gated refinements — not eligible.**
   No B1/B2 candidate reached the within-3% or concrete-profile gate. Zero of
   the allowed two refinements per bucket were consumed.

10. **Optional current-source DeepGEMM control — not attempted.**
    No profile predicted an admissible scoped cost, and this optional route
    cannot replace the mandatory CUTLASS route.

11. **NCU — not invoked.**
    The only concrete profiler question would have been unresolved stock
    topology. Exact source, launch metadata, cubin and SASS resolved it
    conclusively, so an NCU run had no decision value.

## Forbidden repetitions

- Did not use the archived FP32-scale pack denominator, pack cost, wrapper, or
  approximately 2.87x result.
- Did not rerun packed-warp v1/v2/v3, lane-0 broadcast, or old static-N/K
  variants from Task 14.
- Did not silently substitute stock for an explicitly selected candidate.
- Did not edit the quantizer, packed scales, output dtype, model route, graph
  nodes, streams, non-target kernels, task oracle, generated task files, or
  legacy tree.

## Terminal decisions

| Bucket | Local decision | Production default |
|---|---|---|
| M16 N16384 K2048 | no-replacement | stock / off |
| M32 N16384 K2048 | no-replacement | stock / off |
