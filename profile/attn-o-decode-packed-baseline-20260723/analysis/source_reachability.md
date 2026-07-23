# Attention O-projection reachability and ABI

## Pinned source

- Kernel-Harness: `bcd005409e65786af82c86f621507ebef12b2766`
- SGLang: `f93f8867b4bc124c9809c9110ec7361ed11b6b4a`
- Installed DeepGEMM: `0.1.4`; import and artifact hashes are in
  `dependency_identity.txt`.

Both isolated worktrees were clean before this session. No SGLang production
source was changed during this goal.

## Current SGLang route

The reached path is:

```text
Glm4MoeAttention.forward_core
  -> self.o_proj(attn_output)
  -> RowParallelLinear.forward
  -> Fp8LinearMethod.apply
  -> deepgemm_w8a8_block_fp8_linear_with_fallback
  -> sglang_per_token_group_quant_fp8
  -> [OPT0] w8a8_block_fp8_matmul_deepgemm
  -> deep_gemm_fp8_fp8_bf16_nt
  -> deep_gemm_wrapper.gemm_nt_f8f8bf16
  -> deep_gemm.fp8_gemm_nt(..., compiled_dims="")
```

Source anchors in the pinned SGLang worktree:

- `python/sglang/srt/models/glm4_moe.py:242-251` constructs `o_proj` as
  `RowParallelLinear`, with attention TP ranks and `reduce_results=False`.
- `python/sglang/srt/models/glm4_moe.py:346-352` calls attention and then
  `self.o_proj(attn_output)`.
- `python/sglang/srt/layers/linear.py:1555-1576` reaches
  `self.quant_method.apply`.
- `python/sglang/srt/layers/quantization/fp8.py:956-989` maps the exact module
  prefix to `o_proj` and enters its operation context.
- `python/sglang/srt/layers/quantization/fp8_utils.py:784-849` quantizes the
  BF16 activation directly into the production FP8/packed-scale layout, tries
  the optional GLM-5.2 dispatch, then falls back to stock DeepGEMM.
- `python/sglang/kernels/ops/quantization/fp8_kernel.py:1368-1383` validates the
  packed ABI, allocates BF16 output, and invokes the registered DeepGEMM op.
- `python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py:175-193` calls
  `deep_gemm.fp8_gemm_nt` without compile-time dimensions.

The already-present opt-in route is:

```text
try_dispatch_fp8_gemm(op=o_proj, phase=decode, M)
  -> registry lookup with explicit op/M allowlists
  -> run_fp8_gemm
  -> _run_packed_fp8_gemm
  -> deep_gemm.fp8_gemm_nt(..., compiled_dims="nk")
```

Its anchors are `glm52_opt/dispatch.py:110-147`,
`glm52_opt/registry.py:39-47,107-163`, and
`glm52_opt/fp8_gemm.py:107-130,204-207`. The default `serving_safe` profile
enables no implicit decode swap, so stock remains active unless an operator is
explicitly allowlisted.

## Exact local ABI

| Field | M16 | M32 |
|---|---:|---:|
| activation | `[16,16384]` FP8 E4M3 | `[32,16384]` FP8 E4M3 |
| weight | `[6144,16384]` FP8 E4M3 | same |
| activation scale | `[16,32]` int32 UE8M0, stride `(1,16)` | `[32,32]`, stride `(1,32)` |
| weight scale | `[6144,32]` int32 UE8M0, stride `(1,6144)` | same |
| block size | `[128,128]` | same |
| output | `[16,6144]` BF16 | `[32,6144]` BF16 |
| world size of exact microbenchmark | 1 | 1 |

The M buckets are local DP-attention buckets and are not divided by DP world
size. There is no scale conversion, transpose, pack, host read, or
synchronization in the candidate. The only device work in captured layer
replay is the existing activation-quant kernel followed by the DeepGEMM kernel.

## Runtime confirmation

The exact `serving_native` reference invokes
`w8a8_block_fp8_matmul_deepgemm` with `SGLANG_GLM52_OPT=0`. The layer profiler
enters `Fp8LinearMethod.apply` with the real `o_proj` prefix and decode forward
context. Candidate logs contain
`glm52_opt HIT fp8_gemm/native_packed:o_proj:decode:m16` and the corresponding
M32 hit.

Nsight Systems graph-node traces show, on one stream (`141`), exactly:

1. `per_token_group_quant_8bit_v2_kernel`; then
2. `sm100_fp8_fp4_gemm_1d1d_impl`.

Stock kernel names contain compile-time dimensions `(0,0,0)`; candidate names
contain `(0,6144,16384)`. This confirms both the production route and the exact
configuration change under real CUDA Graph replay.
