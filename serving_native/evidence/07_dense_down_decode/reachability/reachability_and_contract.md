# Task 07 production reachability and frozen contract

## Audit basis

This session started from the required clean heads:

- Kernel-Harness `6b9b44b7667f2cd7132144869075d0477e45e012`
- SGLang `32165c92ec2a80e46db99e27430c4b7554379d9a`

Before source changes, the session read the Task 07 plan, `COMMON_RULES_V2.md`,
`ENVIRONMENT_AUDIT.md`, the older shared production contract, the complete
Task 06 terminal evidence set, both Task 27 fixed-N/K state records and variant
ledger, the `infini_kernel` end-to-end filtering record, the launcher/state
files, and every artifact linked by those records. `brief.py
dense_down_decode` reported no prior Task 07 recipe or best run.

The Task 06 evidence was used only for previously proved shared-expert
semantics and review patterns. Its performance numbers were not reused:
Task 07 is the distinct `M{16,32} N6144 K2048` down projection.

## Live path and exclusions

The stock source path at the pinned SGLang base is:

```text
DeepseekV2DecoderLayer sparse layer
  -> DeepseekV2MoE
  -> standalone shared_experts
  -> DeepseekV2MLP.gate_up_proj
  -> stock SiluAndMul (no GLM-5.2 clamp)
  -> DeepseekV2MLP.down_proj
  -> RowParallelLinear.forward
  -> Fp8LinearMethod.apply
  -> deepgemm_w8a8_block_fp8_linear_with_fallback
  -> production K128 per-token FP8 quantizer
  -> deep_gemm.fp8_gemm_nt
  -> caller-owned BF16 [M,6144]
  -> shared/routed merge
  -> residual consumer
```

The source evidence is:

- `python/sglang/srt/models/deepseek_v2.py:239-282` creates distinct
  `gate_up_proj` and `down_proj` modules with the loaded prefix ending in
  `shared_experts.down_proj`.
- `deepseek_v2.py:339-428` runs gate/up, exact `SiluAndMul`, then
  `down_proj`. The unclamped branch is selected when `swiglu_limit` is null.
- `deepseek_v2.py:700-729` creates a standalone shared expert only when
  `n_shared_experts > 0`, `num_fused_shared_experts == 0`, and no alternate
  per-rank fused-slot implementation owns it.
- `deepseek_v2.py:561-563` documents that nonzero
  `num_fused_shared_experts` remaps the shared weights into the routed expert
  set. Task 07 requires it to remain zero, so this route cannot target fused
  Waterfill/shared-routed execution.
- `deepseek_v2.py:770-788` separately binds the standalone shared gate/up and
  down FP8 weights and their common block size.
- `python/sglang/srt/layers/linear.py:1555-1585` calls the loaded
  `down_proj.quant_method.apply`; TP1/reduce-results-false means no
  post-projection all-reduce is added.
- `python/sglang/srt/layers/quantization/fp8_utils.py:784-836` retains the
  production per-token group quantizer and passes its packed scale directly
  to DeepGEMM. No Task 07 adapter, unpack, transpose, copy, or helper is
  present.

Early-dense MLPs, routed/grouped W2, prefill, fused shared experts, and other
same-shape linears have distinct module identity or mode metadata and fail the
Task 07 host contract before the dedicated entry can launch.

## Eager, graph, SBO, and merge topology

The normal reached DeepEP path is preserved:

- `deepseek_v2.py:1198-1224` forks standalone shared-expert work to
  `alt_stream` after `wait_stream`, records ownership on that stream, and
  records the completion event.
- `deepseek_v2.py:1404-1409` waits for that event on the current stream.
- `deepseek_v2.py:1409-1418` makes the shared output the merge owner and
  applies the routed output with `add_` (including the stock routed scaling
  branch).
- `deepseek_v2.py:1205-1210`, `1249-1330` distinguish SBO dispatch-overlap,
  SBO combine-overlap, and the non-SBO alternate-stream path. Task 07 does not
  alter those flags, hooks, streams, events, or nodes.

The local workload registry therefore has five boundaries for each M:

1. packed FP8 leaf;
2. BF16 `Fp8LinearMethod.apply`;
3. standalone shared `down_proj`;
4. whole standalone shared-expert gate-up/SwiGLU/down block; and
5. reached alternate-stream fork/join plus shared-owned routed merge.

Every boundary has eager and independently captured CUDA-Graph modes.
Reference-first and candidate-first graphs are captured separately after JIT
warmup. Graph validation mutates the reached input after capture, poisons the
output before replay, requires fresh deterministic output, stable pointers,
and forbids memcpy, allocation, host, or child-graph nodes.

A Hugging Face cache directory contains GLM-5.2 NVFP4 config and generation
metadata, but no model weight shard; no complete immutable checkpoint or
admitted TP8/DP8/EP8 lane was available locally. The local alternate-stream
workload is evidence for the reached single-process merge topology, not a
substitute for external acceptance.

## Frozen ABI

M16 and M32 are independent decisions with this exact ABI:

| Tensor | Shape | Dtype/layout |
| --- | --- | --- |
| caller activation | `[M,2048]` | BF16 contiguous |
| quantized activation | `[M,2048]` | FP8 E4M3 contiguous |
| activation scale | `[M,4]` | packed int32 UE8M0, stride `[1,M]` |
| down weight | `[6144,2048]` | FP8 E4M3 contiguous |
| weight scale | `[6144,4]` | packed int32 UE8M0, stride `[1,6144]` |
| output | `[M,6144]` | caller-owned BF16 contiguous |

K2048 has sixteen K128 scale groups packed into four exponent words. The
dedicated C++ entry checks M/N/K, tensor ranks, E4M3/int32/BF16 dtypes,
contiguity, output storage offset, scale shapes, and column-major scale
strides before launch. The host contract additionally fixes decode phase,
standalone shared layer/prefix/weight identity, TP1 topology, no fused/early
dense/routed mode, no bias/LoRA/clamp, stock activation, output ownership,
and the exact five boundary identities.

An explicit candidate error is propagated. There is no candidate-to-stock
retry, fallback, or reference delegation.

## Candidate isolation and production state

The A1 route changes only the per-call `compiled_dims` value from `""` to
`"nk"`. It does not modify a global registry or process state.

The B1 route is a dedicated unreachable-from-stock TVM-FFI entry. Stock calls
pass `task07_one_sm_tile_n=0`; the dedicated entry passes 128 or 256 only
after the exact ABI checks. Its generated layout is swap-AB, K128, cluster
`1x1x1`, with one multicast/CTA. No production heuristic or SGLang dispatch
default was changed.

Task 07 performed no production integration. Production remains stock and
default off.
