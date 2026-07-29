# Task 29 production reachability and exact contract

## Resolved route

The inherited, measured Task 28 route artifact proves that
`--moe-a2a-backend deepep --deepep-mode auto` resolves extend/prefill to
normal DeepEP and decode to low-latency DeepEP. The normal-DeepEP MoE
compatibility rule disables the otherwise breakable prefill CUDA graph, so
eager execution is authoritative.

The relevant path is:

`normal DeepEP dispatch_b -> ep_scatter -> contiguous stock W13 -> activation/packed quant -> stock W2 -> combine`

`dispatch_b` waits its DeepEP event on the current stream. Production
`ep_scatter` writes both the aligned row map and the retained device endpoint;
the same endpoint object stays in `DeepGemmRunnerInput.expert_start_loc`.
There is no endpoint reconstruction, host scan, D2H copy, predicate launch,
or synchronization added by Task 29.

[`route_and_endpoint.json`](route_and_endpoint.json) retains source slices,
hashes, the two actual `ep_scatter` kernel events, the exact fixed
distribution, and adversarial scatter checks. It was captured at the required
SGLang base `3df09d5576a5e5c153859b9d7231f93f0c9fc888`; Task 29 consumes that
contract without modifying scatter.

At SGLang commit `acf614cb955ab215c467a2d786c4a94818440728`:

- `deep_gemm.py:248-264` substitutes Task 29 only after unchanged stock W13.
- `deep_gemm.py:265-323` remains the exact stock fallback.
- `deep_gemm.py:325-348` sends the direct FP8 and packed-scale outputs into
  unchanged stock W2.
- `swiglu_quant_prefill.py:511-531` admits only exact TP8/DP8/EP8 normal
  DeepEP and rejects graph-mode drift.
- `swiglu_quant_prefill.py:629-692` returns unrelated shapes to stock before
  candidate launch but raises exact-bucket ABI failures once explicitly armed.

The full source hashes are in [`build_manifest.json`](build_manifest.json).

## Fixed endpoint and gaps

The endpoint for expert `e` is its aligned exclusive start plus its actual
valid assignment count. The fixed values are:

```text
[1061, 2127, 3161, 4246, 5396, 6553, 7672, 8707,
 9875, 11043, 12201, 13326, 14485, 15606, 16611, 17655,
 18768, 19867, 21015, 22116, 23167, 24167, 25187, 26200,
 27313, 28421, 29597, 30693, 31741, 32794, 33926, 35101]
```

There are 32 experts, 32,982 valid assignments, and 35,200 allocated rows.
The endpoint and retained row map are consumed on device. Every candidate
returns before touching an aligned gap, and the formal checks prove poisoned
FP8 and scale gap storage remains unchanged for fixed, empty, dominant,
uniform, skewed, repeated-endpoint, and tile-boundary distributions.

## Exact activation and packed-scale semantics

The authoritative stock denominator is the default
`SGLANG_OPT_FIX_MEGA_MOE_MEMORY=0` path:

1. gate-first contiguous BF16 `[35200, 4096]`;
2. precise FP32 `gate / (1 + expf(-gate)) * up`;
3. observable BF16 round-to-nearest intermediate;
4. reread BF16, group 128 values, and floor absmax at `1e-10`;
5. compute the UE8M0 ceil-power-of-two scale;
6. clamp to `[-448, 448]` and convert to E4M3 satfinite/RNE; and
7. pack four little-endian UE8M0 bytes directly into each `int32`.

Task 29 preserves the exact gate/up order, precise `expf`, multiply/round
order, scale construction, FP8 conversion, and packed byte order. It admits
only `swiglu_limit=None`, no swizzle, no `gemm1_alpha` or clamp limit,
group size 128, column-major TMA-aligned UE8M0 scale, PDL enabled, and the
frozen eager mode.

The returned ABI is:

| Tensor | Dtype | Shape | Stride |
| --- | --- | --- | --- |
| W13 output / candidate input | BF16 | `[35200, 4096]` | `[4096, 1]` |
| W2 activation | FP8 E4M3 | `[35200, 2048]` | `[2048, 1]` |
| packed scale view | `int32` UE8M0 | `[35200, 4]` | `[1, 35200]` |
| physical packed scale storage | `int32` | `[4, 35200]` | `[35200, 1]` |
| row map | `int32` | `[35200]` | `[1]` |
| endpoint | `int32` | `[32]` | `[1]` |

The scale view has storage offset zero and the same data pointer as its
physical allocation. No transpose, pack, zero-fill, adapter, memcpy, or
secondary candidate launch exists.

## Exact stock denominator

The same-process stock arm launches exactly:

1. precise BF16 `act_and_mul_kernel<..., Silu, true, false>` from JIT key
   `9cfabe61e413f94d`; and
2. packed `per_token_group_quant_8bit_v2_kernel<NaiveScheduler,128,8,...>`
   from JIT key `c69bee0da5fd3d76`.

Their retained DSOs hash to `22f328aeadc5...` and `f782dc6aee35...`.
The containing-region profile proves the stock W13 and W2 DeepGEMM kernel
identity sets are exactly equal between arms. Broad DeepGEMM precompile was
disabled; timed state was 148 SMs, PDL true, and 100% tensor-core target.

## Dispatch and failure behavior

Production selection is default off. It requires all four explicit settings:

```text
SGLANG_GLM52_OPT=1
SGLANG_GLM52_OPT_PROFILE=task29_swiglu_quant_prefill
SGLANG_GLM52_OPT_OPS=moe_swiglu_quant_prefill
SGLANG_GLM52_SWIGLU_QUANT_PREFILL_VARIANT=<exact variant>
```

With those unset, import and dispatch remain stock. With them set, startup
validates topology, GPU, Triton version, and exact eager mode, then
materializes the selected candidate after GPU assignment. Explicit
materialization or exact-bucket ABI failure raises. A selected kernel error
propagates and never retries stock. Masked decode and unrelated contiguous
shapes return to stock before metadata validation or output allocation.

All four formal correctness files prove exact FP8 bytes and packed words,
fresh input/endpoint mutation, a non-default stream, poisoned gaps, explicit
failures, default-off behavior, and unrelated-shape stock routing.
