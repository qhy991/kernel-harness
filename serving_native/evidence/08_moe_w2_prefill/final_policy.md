# Exact enable and fallback policy

## Production state

No production bucket is enabled. Normal-DeepEP prefill W2 continues to call
`grouped_gemm_nt_f8f8bf16_contig` with the row-wise `m_indices` layout and the
stock DeepGEMM defaults for every M, ABI, graph mode, and topology. No caller in
`DeepGemmMoeRunner` passes a PSUM option.

The generic SGLang wrapper exposes keyword-only experimental controls, but its
default call constructs exactly the previous `{}` DeepGEMM keyword set. This is
covered by the GPU-free forwarding test. Production runtime is already on the
stock path. Complete source removal would delete the external candidates and
workload and revert SGLang commit `07802235`; production execution does not
depend on any of them.

The locked single-B200 replay measured the primary PSUM candidate at
0.336816 -> 0.316400 ms, 1.064482x paired median with
1.059181–1.065541x p10–p90, and valid-row correctness. That passes the local
component-development threshold but does not enable a bucket. EP4 identity
dispatch/combine diagnostics passed separately and did not execute PSUM or the
full MoE region. No production-topology result exists.

## Experimental eligibility

The component candidate runs only after an untimed preflight proves all of the
following:

- exact `moe_w2_grouped_prefill_m4096` component workload;
- one-rank replay of a named EP8 rank, never relabeled as a live EP8 run;
- PDL enabled, DeepGEMM PSUM API present, and contiguous M alignment exactly 128;
- FP8 E4M3 lhs `[all_tokens, 2048]` and rhs `[32, 6144, 2048]`;
- packed `int32` UE8M0 scales with the captured production strides;
- BF16 contiguous output, `int32` contiguous PSUM endpoints, and no explicit
  recipe override.

Incompatibility is an error in the experiment, not a silent stock retry. No
asynchronous kernel failure is caught and retried. This prevents a fallback or
partially launched candidate from being mislabeled as a PSUM measurement.

## Promotion requirements

Even a component median gain of at least 3% is development evidence only. A
future production enable must additionally use checkpoint-derived EP8 routing,
retain `ep_scatter`'s final endpoint tensor without a pack/copy/synchronization,
precompile the exact JIT variants, validate valid rows and real `ep_gather`, and
pass eager/graph and overlap semantics. It must then improve the full eight-rank
`dispatch -> W13 -> SwiGLU+quant -> W2 -> combine` region and the SGLang prefill
metric with no enabled-bucket regression. Until that external gate passes,
stock contiguous W2 remains the only production path.

## Final decision for this session

No replacement. The PSUM attempt is retained as a promising component
candidate, while every production bucket remains on the stock row-wise
contiguous layout. The future eight-rank acceptance requirements above are
unchanged; they are not weakened to EP4 or single-GPU evidence.
