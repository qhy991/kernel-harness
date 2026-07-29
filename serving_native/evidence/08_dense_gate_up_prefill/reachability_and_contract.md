# Task 08 reachability, ABI, semantic, stream and graph contract

## Current source route

The frozen current-source route is:

```text
GLM-5.2 sparse layer (layer >= 3)
  -> DeepseekV2MoE standalone shared_experts
  -> MergedColumnParallelLinear gate_up_proj
  -> Fp8LinearMethod.apply
  -> production group-128 packed DeepGEMM
  -> BF16 [4096,4096]
  -> stock unclamped SwiGLU
  -> BF16 [4096,2048]
  -> unchanged shared down_proj and merge
```

Frozen metadata resolves `GlmMoeDsaForCausalLM`, hidden size 6144, one shared
expert of intermediate size 2048, first three layers dense, `hidden_act=silu`,
and no `swiglu_limit` or `gemm1_alpha`. Merged rows `[0,2048)` are gate and
`[2048,4096)` are up, consistent with Task 06's audited model/runtime order.

The production command resolves TP8/DP8/EP8, DP attention, DeepEP
low-latency, and DeepGEMM. Current model construction disables shared-expert
fusion for the DeepEP class backend unless fusion is explicitly enforced;
the frozen command does not enforce it. The exact early-dense `N=24576`,
routed grouped W13, Waterfill, fused-shared, decode and wrong-prefix routes
are excluded.

Checkpoint weight shards and an eight-GPU allocation are absent, so this is a
source-and-metadata reachability proof plus exact live one-B200 ABI execution,
not checkpoint-backed TP8 proof. No serving option was toggled to manufacture
standalone reachability.

## Exact packed ABI

| Tensor | Shape | Dtype/layout |
| --- | ---: | --- |
| caller hidden state | `[4096,6144]` | BF16 contiguous |
| quantized activation | `[4096,6144]` | FP8 E4M3 contiguous |
| activation scale | `[4096,12]` | int32 UE8M0, stride `[1,4096]` |
| merged gate/up weight | `[4096,6144]` | FP8 E4M3 contiguous |
| weight scale | `[4096,12]` | int32 UE8M0, stride `[1,4096]` |
| stock/B1 gate-up output | `[4096,4096]` | caller-owned BF16 contiguous |
| B2 fused output | `[4096,2048]` | caller-owned BF16 contiguous |

K6144 contains 48 K128 groups packed into twelve little-endian exponent
words. Candidates consume the exact existing tensors. The fault matrix
touches every group and all four packed byte positions for activation and
both weight halves; every required output changes while stock/candidate
comparisons remain valid.

## Activation semantics

Stock first converts gate/up GEMM accumulations to BF16. `silu_and_mul` reads
those BF16 values, evaluates unclamped `gate / (1 + exp(-gate)) * up` in FP32,
and converts the product to BF16. B2 reproduces the two BF16 conversions in
registers before the FP32 activation. The first raw-FP32 epilogue attempt
failed `calc_diff`; the corrected route is bitwise equal over all 8,388,608
output elements.

## Stream, graph and overlap mode

SGLang production initializes DeepGEMM PDL=true. Final probes set it once
after scheduler GPU assignment for both isolated modules; CUTLASS requests
the equivalent launch attribute directly. There is no PDL comparison or
mid-run toggle.

MLA makes breakable prefill graph mode incompatible, so the resolved
production prefill backend is disabled/eager. Graph performance is therefore
nonpromotional. Independent captures still prove poison overwrite, stable
output ownership, changed-input liveness, one candidate kernel, and actual
two-CTA cluster geometry on a nondefault stream.

The exact production SBO/TBO overlap critical path requires the absent TP8
checkpoint/runtime. It was not synthesized locally. The local fault gate does
prove that substituting only B2 leaves downstream quantization, shared down
projection and merge bitwise unchanged. The earlier mandatory eager
predecessor failure makes containing and overlap performance ineligible.

## Fail-closed production state

No normal SGLang call site invokes the dedicated Task 08 symbol. Ordinary
`fp8_gemm_nt` in the staged module is verified bitwise against current-source
stock. Wrong M tails fail before launch, explicit candidate errors propagate,
and no selected candidate delegates to stock. Production remains stock and
default off.
