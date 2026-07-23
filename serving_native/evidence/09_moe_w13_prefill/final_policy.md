# Enable and fallback policy

## Current policy

Production W13 prefill remains on stock SGLang:

```text
SGLANG_GLM52_OPT=0
grouped_gemm_nt_f8f8bf16_contig(..., m_indices)
use_psum_layout=False
```

There is no registry entry, environment-controlled promotion, or automatic
shape branch for the PSUM experiment. Existing SGLang callers invoke the
wrapper with no new keyword arguments.

The selected external candidate passed its isolated component gate at
1.052746x paired median, and its NCU kernel ratio was 1.050884x. Those results
do not alter this policy because the live endpoint adapter, graph/overlap,
TP8 containing region, and end-to-end gates are absent.

The serving-native candidates are external experiments only. They fail closed
unless every frozen property matches:

- workload name `moe_w13_grouped_prefill_m4096`;
- one-B200 component context;
- FP8 E4M3 activation/weight and BF16 output;
- packed int32 UE8M0 scale shapes and strides;
- 32 local experts, K=6144, N=4096;
- 128-row alignment and 32 endpoint elements;
- PDL enabled and installed DeepGEMM PSUM support;
- no FP4/MXFP8 recipes.

## Promotion policy

A future integration may select PSUM only for the exact named W13 × prefill ×
packed-FP8 × normal-DeepEP × TP8 bucket after all of these pass:

1. checkpoint-derived EP8 routing/endpoint capture;
2. at least 3% paired W13 component median gain;
3. W13 and following SwiGLU+quant correctness;
4. graph, stream, recipe, signal, and overlap semantics;
5. full TP8 MoE-region improvement;
6. end-to-end SGLang accuracy and prefill improvement.

Unsupported dtypes, recipes, dimensions, topology, phases, modes, graphs, or
routing layouts must use the stock row layout without a device-to-host
decision. No gate is weakened by a favorable EP4 or isolated-kernel result.
