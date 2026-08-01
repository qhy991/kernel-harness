# B300 MoE SwiGLU+quant call path

This evidence pins one decode boundary only: GLM-5.2 on B300-M2 with
TP8/DP8/EP8, DeepEP AUTO low-latency decode, global batch 128 (local M=16),
and an existing 32768-token KV context.

The production path at SGLang commit
`fc4b5d22f2dbf5e82e6a5012cda9765de272daa6` is:

1. `DeepEPBuffer.low_latency_dispatch` receives routed tokens.
2. `pre_permute_deepep_ll_to_deep_gemm` materializes the expert-major slab.
3. `DeepGemmRunnerCore._run_masked_gemm` runs masked W13 through
   `grouped_gemm_nt_f8f8bf16_masked`.
4. `_varlen_deep_gemm_silu_mul_quant` calls
   `sglang.jit_kernel.dsv4.silu_and_mul_masked_post_quant`.
5. The same masked-GEMM runner consumes its FP8 activation and packed UE8M0
   scale in W2.
6. `DeepEPBuffer.low_latency_combine` returns the routed result.

The important distinction is physical capacity versus live work. DeepEP's
1024-token dispatch capacity per rank becomes a physical local-expert slab of
`T=1024*EP8=8192`. The activation input is therefore always
`[32,8192,4096]`, even though decode M=16 produces only `16*topk=128` live
routed assignments. The stock wrapper launches `8192*8=65536` CTAs and each
invalid CTA returns after reading `masked_m`; the candidate may change only the
grid to 128 CTAs and must retain the stock kernel body and output ABI.

The `winners_r1` trace contains 28200 W13/activation/W2 pairs: 75 layers, 47
decode iterations and 8 GPUs. Median activation duration is 42.305 us, its
median overlap with W13 is only 0.640 us, and W2 begins 0.544 us before it ends
through PDL. Thus about 41.153 us/layer is removable critical-path time; a fast
leaf is expected to affect the containing region and is not merely an
overlapped-kernel win.

The exact tensor layout, trace windows, grid rules, selection predicates and
fallback are machine-readable in `production-contract.json` beside this file.

## Validation on 2026-08-02

The generated B300 task passed its complete cold-L2 gate at 46.176 → 16.144 us
(2.8571x paired median; 2.8466x conservative p10) with byte-exact FP8 and
packed-UE8M0 outputs on both the initial and unseen post-timing seed.
Serving-native eager and CUDA-graph lanes also passed at 1.9489x and 3.7479x.

Most importantly, two fixed-KV service starts in opposite A/B order agreed:
at S=32768, global BS=128/local M=16 and 99.8% cache hit, TPOT fell from a
two-order mean of 32.6442 ms to 27.8402 ms (1.1726x, 14.72% lower). Each order
contains one request-level row, so this is order-replicated evidence rather
than a high-N confidence interval. Exact raw paths and hashes, including two
rejected infrastructure attempts, are in `validation-20260802.json`.
