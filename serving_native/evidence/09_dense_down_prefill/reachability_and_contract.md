# Task 09 reachability and ABI contract

## Frozen current-source route

Task 08 had already proved standalone shared-expert construction on the exact
SGLang head retained here. Task 09 audited and continued that valid evidence,
then executed the down leaf and surrounding local region on live B200 inputs:

```text
GLM-5.2 sparse layer
  -> standalone shared_experts
  -> stock gate_up_proj
  -> exact stock unclamped SwiGLU
  -> BF16 [4096,2048]
  -> shared down_proj Fp8LinearMethod.apply
  -> stock BF16-to-FP8 packed quantizer
  -> packed block-scale GEMM
       [4096,2048] x [6144,2048]^T
  -> caller-owned BF16 [4096,6144]
  -> unchanged shared/routed merge arithmetic
```

Current `glm4_moe.py` constructs `Glm4MoeMLP.down_proj` as
`RowParallelLinear`, invokes it after the stock activation, constructs
standalone `shared_experts` when the fused count is zero, and calls that module
from `_forward_shared_experts`. `fp8.py` resolves the DeepGEMM packed-scale
linear path. The SGLang head is
`4024710430a696b93f0d8347a2b484425aa091a7` and remained clean.

The early-dense, routed/grouped W2, fused-shared, Waterfill, decode, LoRA, bias,
wrong prefix, wrong shape, wrong topology, and graph-performance routes are
excluded.

## Exact ABI

| Tensor | Shape | Dtype/layout |
| --- | ---: | --- |
| SwiGLU output / quantizer input | `[4096,2048]` | BF16 contiguous |
| quantized activation | `[4096,2048]` | FP8 E4M3 contiguous |
| activation scale | `[4096,4]` | int32 UE8M0, stride `[1,4096]` |
| down weight | `[6144,2048]` | FP8 E4M3 contiguous |
| weight scale | `[6144,4]` | int32 UE8M0, stride `[1,6144]` |
| output | `[4096,6144]` | caller-owned BF16 contiguous |

K2048 has sixteen K128 groups packed into four little-endian exponent words.
The final matrix covers every group and all four byte positions for both
activation and weight scales. Candidates do no expansion, repack, transpose,
workspace conversion, allocation, helper launch, or output copy.

## Correctness, stream, graph, and merge

The final gate covers random, zero, signed ramp, extreme finite,
exponent-boundary, saturation-prone, first-M-tile, and last-M-tile inputs.
It also covers poisoned outputs, nondefault stream, input immutability, wrong
M, wrong scale strides, wrong output dtype, and wrong weight layout.

Stock, B1-128, and B1-256 leaf graphs were captured independently. Each is
one live kernel node, overwrites poison, changes when input or scale changes,
and restores bitwise. Complete stock and B1-256 shared-region graphs each have
six live nodes and preserve downstream merge output bitwise.

Production initializes DeepGEMM PDL=true once. CUTLASS uses the corresponding
PDL launch attribute. MLA makes the frozen prefill path eager, so graph
performance is nonpromotional.

## External overlap limit and production state

Local execution reached the exact operator sequence and merge arithmetic, but
not checkpoint-backed TP8/DP8/EP8 DeepEP SBO/TBO events: this host has four
B200s and no checkpoint. That missing external boundary was not synthesized
or relabeled.

No Task 09 production selector or symbol exists in SGLang. Ordinary calls
remain stock, the default is off, and the local performance veto makes an
external candidate lane ineligible.
