# Serving-native V2 fresh identity smoke

Status: **VALID IDENTITY CONTROL / NON-WIN**

This is the only GPU campaign cited for Goal 00. Earlier development probes are
excluded.

## Invocation

The complete matrix, all alternating series, graph-node/profiler captures, and
the device-backed task projection ran under one physical-GPU lease:

```text
$ /home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh -- \
    ./serving_native/run_v2_identity_smoke.sh \
    /home/qinhaiyan/glm52-v2-goal-runs/cache/00-serving_native_v2_contract/final-smoke-c1c48c3-20260728T1628Z
allocated physical GPU 0 (GPU-30b619de-87f2-1862-0d07-a595da8fe417) as logical GPU 0 for one locked command
[exit 0]
```

Campaign start: `2026-07-28T16:29:05+00:00`.

Bound source provenance in every result:

- Kernel-Harness:
  `c1c48c3d1e826c243727ed45d52ef8dbfeb3f701`, clean.
- SGLang: `0a723222cf653758dcf5ad677453b226f1981444`,
  clean and read-only.
- GPU: `GPU-30b619de-87f2-1862-0d07-a595da8fe417`,
  NVIDIA B200.
- Driver/CUDA/PyTorch: `610.43.02` / `13.0` / `2.11.0+cu130`.
- Timed clock samples: SM `1965 MHz`, memory `3996 MHz`, P0.

The wrapped projection gate reported:

```text
24 task dirs are in sync with glm52_ops
```

## Matrix

All rows used `series=3`, `warmup=3`, and `repeat=10`. Each result passed its
standalone fail-closed audit and was forced to a non-win because the candidate
is the identity control.

| Workload | Mode | Reference median (ms) | Candidate median (ms) | Series speedups | Auditor |
|---|---|---:|---:|---|---|
| `linear_attn_o_prefill_m4096` | eager | 0.298736 | 0.298992 | 0.998031, 1.002676, 0.995887 | valid non-win |
| `linear_attn_o_decode_m16` | eager | 0.072272 | 0.071440 | 1.013641, 1.017246, 1.014093 | valid non-win |
| `linear_attn_o_decode_m16` | CUDA Graph | 0.034192 | 0.034304 | 1.009857, 0.988272, 1.019716 | valid non-win |
| `linear_attn_o_decode_m32` | eager | 0.083568 | 0.082960 | 0.992629, 0.988702, 1.014839 | valid non-win |
| `linear_attn_o_decode_m32` | CUDA Graph | 0.034800 | 0.033936 | 1.014654, 0.989359, 1.040091 | valid non-win |

The isolated `1.040091x` identity series cannot promote: the other required
series fail the all-series threshold and identity controls are unconditionally
non-winning.

## Contract checks observed

- All five JSON documents have `self_audit.valid=true`,
  `performance_gate_passed=false`, `identity_control_forced_non_win=true`,
  correctness pass, zero fallback, and zero forbidden JIT/capture activity.
- Eager reference and candidate profiler kernel-identity sets match for all
  three eager rows.
- Each graph row contains 12 independent captures: 12 distinct raw graph
  handles and 12 distinct non-default stream IDs.
- Every graph capture contains exactly one DeepGEMM kernel node and no
  host/memcpy/memset/allocation/free/adapter node.
- Every graph capture passed post-capture input mutation, output poisoning,
  deterministic double replay, approved tolerance, and stable input/output
  pointer checks.
- Every timed graph sample is bound to its expected reference or candidate
  round-robin capture ID.
- Exact top-level and per-phase accounting closed: eager rows record 47
  reference calls and 47 candidate hits; graph rows record 94 reference calls
  and 88 candidate hits. All rows record zero fallback.

## Raw evidence and integrity

Raw JSON, command logs, standalone audit JSON, environment/GPU snapshots, and
both manifests are in
`gpu_smoke_c1c48c3_20260728T162905Z/`.

Portable-manifest verification:

```text
$ cd serving_native/evidence/00_serving_native_v2_contract/gpu_smoke_c1c48c3_20260728T162905Z
$ sha256sum -c SHA256SUMS.relative
campaign_environment.txt: OK
generated_task_projection.log: OK
gpu_after.csv: OK
gpu_before.csv: OK
linear_attn_o_decode_m16_cuda_graph.audit.json: OK
linear_attn_o_decode_m16_cuda_graph.json: OK
linear_attn_o_decode_m16_cuda_graph.log: OK
linear_attn_o_decode_m16_eager.audit.json: OK
linear_attn_o_decode_m16_eager.json: OK
linear_attn_o_decode_m16_eager.log: OK
linear_attn_o_decode_m32_cuda_graph.audit.json: OK
linear_attn_o_decode_m32_cuda_graph.json: OK
linear_attn_o_decode_m32_cuda_graph.log: OK
linear_attn_o_decode_m32_eager.audit.json: OK
linear_attn_o_decode_m32_eager.json: OK
linear_attn_o_decode_m32_eager.log: OK
linear_attn_o_prefill_m4096_eager.audit.json: OK
linear_attn_o_prefill_m4096_eager.json: OK
linear_attn_o_prefill_m4096_eager.log: OK
[exit 0]
```

Independent standalone re-audit after copying:

```text
VALID VALID_NON_WIN: linear_attn_o_decode_m16 mode=cuda_graph
VALID VALID_NON_WIN: linear_attn_o_decode_m16 mode=eager
VALID VALID_NON_WIN: linear_attn_o_decode_m32 mode=cuda_graph
VALID VALID_NON_WIN: linear_attn_o_decode_m32 mode=eager
VALID VALID_NON_WIN: linear_attn_o_prefill_m4096 mode=eager
```
