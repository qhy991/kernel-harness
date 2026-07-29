# Task 25 production reachability and contract

## Frozen production route

The route was closed from source and confirmed by the production dispatch
validator:

```text
DeepEP low-latency dispatch
  -> packed FP8/UE8M0 receive tensors and device masked_m
  -> stock DeepGEMM W13
  -> _varlen_deep_gemm_silu_mul_quant
  -> stock DeepGEMM W2
  -> DeepEP low-latency combine
```

The required server topology is explicit:

```text
--tp 8 --dp 8 --enable-dp-attention
--moe-a2a-backend deepep --deepep-mode low_latency
--moe-runner-backend deep_gemm
```

`auto` runner selection and the default all-to-all mode are not accepted
substitutes. The low-latency dispatcher computes the host-known token bucket,
keeps `masked_m` on device, dispatches with packed UE8M0 options, and later
combines the W2 result. In the pinned SGLang tree, the relevant low-latency
dispatch/combine code is in
`python/sglang/srt/layers/moe/token_dispatcher/deepep.py`; W13, activation,
and W2 are in
`python/sglang/srt/layers/moe/moe_runner/deep_gemm.py`.

## Authoritative semantic mode

The current GLM-5.2 configuration and runtime select:

- `hidden_act = silu`
- no `swiglu_limit`
- no `gemm1_alpha`
- no GEMM1 clamp
- gate is the first 2048 columns; up is the second 2048
- FP32 SiLU-by-up product before quantization
- `_MASKED_GEMM_FAST_ACT = false`
- JIT activation enabled
- swizzle disabled
- quantization group size 128
- router top-k 8
- DeepGEMM PDL enabled
- no activation overlap recipe or auxiliary stream in this leaf

The candidate supports only this exact mode. Clamp, alpha, swizzle, alternate
group/top-k, or unknown bucket requests fail closed before launch.

## Exact ABI

| Value | Contract |
| --- | --- |
| experts | 32 |
| slab rows per expert | 1024 |
| W13 activation input | BF16 `[32, 1024, 4096]`, contiguous |
| gate/up width | 2048 / 2048 |
| live routed rows | device `int32[32]` expert counts |
| host-known bucket | M16 or M32; launch rows are `M * 8` |
| output | FP8 E4M3 `[32, 1024, 2048]`, stride `[2097152, 2048, 1]` |
| scale storage | physical `int32 [32, 4, 1024]` |
| returned scale view | `int32 [32, 1024, 4]`, stride `[4096, 1, 1024]` |
| scale convention | 16 UE8M0 bytes per row, four bytes per packed word |
| downstream W2 scale ABI | packed `int32 [32, 6144, 4]`, stride `[24576, 1, 6144]` |

Output and scale allocations are distinct from each other and from the
read-only input. Inactive rows remain untouched. There is no unpacked FP32
scale tensor and no post-kernel packing operation.

## Stock identity

Stock launches exactly one specialization:

```text
silu_mul_quant_varlen_kernel<true, true, false, true, false>
```

It implements device masking, vectorized gate/up I/O, FP32 activation product,
per-128 reduction, FP8 conversion, direct packed UE8M0 output, and PDL in one
CUDA launch. Its JIT DSO SHA-256 is:

```text
8d3e7983... (full hash retained in generated/SHA256SUMS.generated)
```

The stock grid is `1024 * topk = 8192` CTAs. Each CTA reads the corresponding
device expert count and returns when its row is inactive. No hidden adapter,
copy, transpose, pack, or zero-fill kernel appears in the captured leaf graph.

## Candidate dispatch and stock preservation

`swiglu_quant_variant()` returns no candidate unless optimization, the exact
Task-25 profile, the op allowlist, and one explicit variant all agree. There
is deliberately no implicit winner. When armed, the production helper passes
the host-known routed token count to the exact-ABI eligibility check.

Automatic ineligibility returns `None` before allocation or candidate launch,
then executes the unchanged stock helper. Once a candidate launch is selected,
any error propagates; stock is not run afterward. The dispatch validator
recorded:

- default off: candidate calls 0, stock calls 1
- exact armed bucket: candidate calls 1, stock calls 0
- unsupported automatic request: eligibility miss, then stock before launch
- intentional post-selection failure: candidate calls 1, stock calls after
  error 0

Contiguous prefill activation, W13, W2, and unrelated model paths are not
selected by this Task-25 key. Stock W13 and stock W2 remain identical in all
attribution measurements.
