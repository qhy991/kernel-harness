# Reachability and production contract

## Source identity

- SGLang commit:
  `f93f8867b4bc124c9809c9110ec7361ed11b6b4a`
- The SGLang worktree was clean when the trace was taken.
- The verified B200 balanced FP8 recipe selects `--tp 8`, `--dp 8`,
  `--enable-dp-attention`, and `--moe-a2a-backend deepep` in
  `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx:280-319`.
- `model_runner.py:3153-3160` records the local graph token count directly.
  Local M16/M32 is therefore not divided by DP degree.

## Reached call chain

1. `fused_moe_triton/layer.py:101-129` resolves a DeepEP-family backend to
   `MaybeTboDeepEPDispatcher`, with `async_finish=True` and
   `return_recv_hook=True`.
2. The low-latency dispatcher computes `expected_m` in
   `token_dispatcher/deepep.py:675-678` and returns the dispatch hook through
   `dispatch_a`; `dispatch_b` invokes that hook at lines 694-704.
3. On Blackwell with JIT DeepGEMM enabled, `_dispatch_core` passes
   `round_scale=True` and `use_ue8m0=True` to
   `Buffer.low_latency_dispatch` at lines 733-766.
4. The DeepGEMM MoE runner receives `hidden_states`,
   `hidden_states_scale`, `masked_m`, and `expected_m` at
   `moe_runner/deep_gemm.py:381-389`.
5. At lines 416-425, activation scales are cast only when the received scale
   is not already integer. A DeepEP packed `torch.int32` scale therefore
   bypasses this transform.
6. The runner allocates the fused gate+up BF16 output at lines 431-435 and
   calls the production grouped-GEMM wrapper at lines 442-453.
7. The wrapper retains its compile/execution hook and SM configuration scope.
   It dispatches a GLM-5.2 candidate only when `overlap_args`, `recipe_a`, and
   `recipe_b` are all absent; otherwise it fails closed to stock DeepGEMM
   (`deep_gemm_wrapper/entrypoint.py:26-99`).
8. W13 feeds `_varlen_deep_gemm_silu_mul_quant` at
   `moe_runner/deep_gemm.py:483-505`. W2 then preserves its separate overlap
   signal/return contract at lines 538-570 before DeepEP combine.

This establishes that the live FP8 W13 input scale is already packed UE8M0.
Adding a float32 adapter would change the ABI and add work; it is not a legal
production optimization.

## Geometry

| Lane | World size | Local experts | Slab | Local decode M | `expected_m` |
|---|---:|---:|---:|---:|---:|
| Goal statement | 8 | 32 | 1024 | 16 / 32 | 4 / 8 |
| Current source formula | 8 | 32 | 1024 | 16 / 32 | 5 / 9 |
| Local diagnostic | 4 | 64 | 512 | 16 / 32 | 3 / 5 |

All W13 cases use activation K6144 and fused output N4096. The current source
formula is `(local_M * group_size * topk + num_experts) // num_experts`, which
resolves to 5/9 on EP8 rather than the plan's 4/8. Both plan geometry and the
current-source geometry have separately named component workloads. Only an
eight-rank live trace may resolve which geometry is used by the production
server; no four-rank result changes the production contract.

## Benchmark ABI and timing

The added `serving_native` workloads:

- generate deterministic, rank-specific fresh tensors;
- expose frozen input dictionaries and poison shared output buffers;
- keep packed activation and weight scales as `torch.int32`;
- keep the W13 fused output order and masked-row semantics;
- invoke dispatch/combine hooks without a timed `.tolist()` or other
  device-to-host read;
- time alternating reference/candidate pairs with CUDA events and use the
  maximum rank latency for distributed work;
- record raw samples, exact candidate hashes, device/stream identities, DeepEP
  extension identity, and post-timing fresh-input correctness;
- set DeepGEMM PDL before setup and verify the resolved policy.

The local lower-level EP4 region intentionally runs eager and without the
production overlap schedule. It is useful for diagnosing whether a W13 launch
delta survives dispatch/combine, but it is not graph, overlap, TP8/DP8/EP8, or
server end-to-end acceptance.

## Reachability policy

The registry integration trial uses the existing fail-closed SGLang mechanism:

```text
SGLANG_GLM52_OPT=1
SGLANG_GLM52_OPT_PROFILE=serving_safe
SGLANG_GLM52_OPT_OPS=moe_gate_proj
SGLANG_GLM52_OPT_M_BUCKETS=moe_gate_proj:16|32
```

Unsupported M, dtype, recipes, or overlap calls remain on the wrapper's stock
path. These variables are a future acceptance configuration, not the current
deployment policy. Stock remains active unless both an individual bucket and
its complete EP8 server lane satisfy every gate.

SGLang can reapply GLM52 settings from `$SGLANG_GLM52_ENV_FILE`, the default
`/home/ubuntu/wwxq/cache/sglang/glm52_opt.env`, or repository
`glm52_opt/runtime.env`. The benchmark runner first performs that worker-startup
resolution and then re-pins its isolated reference process to OPT0. Production
rollback must likewise keep every applicable side-channel absent or resolving
to OPT0; exporting OPT0 alone is insufficient if a later worker file overrides
it.
