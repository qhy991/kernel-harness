# Task 06 reachability and contract audit

## Repository and model identity

The work started from, and all final raw evidence records:

- Kernel-Harness base
  `a648060c502f2ebcdb2126af7ed6f33e49a46cc3`;
- SGLang base `0a723222cf653758dcf5ad677453b226f1981444`;
- branch `goal/glm52-v2-06-dense-gate-up-decode` in both worktrees.

The locally cached configuration is the metadata-only snapshot
`models--nvidia--GLM-5.2-NVFP4/aec724e8c7b8ee9db3b48c01c320f63f9cdaf8aa`
with config SHA256
`d3783a603e5aa9cb58eff7a5d8ac9c42d83156b229efe185c72e9e2dc8444923`.
It records:

| Field | Value |
|---|---|
| architecture | `GlmMoeDsaForCausalLM` |
| hidden size | 6144 |
| MoE intermediate size | 2048 |
| shared experts | 1 |
| early-dense intermediate size | 12288 |
| first dense layers | 3 |
| activation | `silu` |
| `swiglu_limit` | null |
| `gemm1_alpha` | null |

Only `config.json` and `generation_config.json` are cached; no checkpoint
weight shard or index exists. The config proves architecture and semantic
values, not a checkpoint-backed FP8 server execution.

## Exact shared-expert reachability

The current SGLang source distinguishes the target from same-K linear paths:

1. `Glm4MoeDecoderLayer._is_layer_sparse` selects sparse MLPs only at
   `layer_id >= first_k_dense_replace`. Layers 0--2 therefore use the dense
   MLP with intermediate 12288 and merged gate-up `N=24576`; this is not the
   Task 06 shape.
2. Sparse layers construct the MoE path. `_forward_shared_experts` calls
   `self.shared_experts(hidden_states)` only when
   `num_fused_shared_experts == 0`.
3. One shared expert at MoE intermediate 2048 gives merged gate/up
   `K=6144,N=4096`, with output halves gate then up.
4. Under DeepEP, `determine_num_fused_shared_experts` disables GLM shared
   expert fusion on this NVIDIA path, making the standalone shared expert a
   source-reachable route. Waterfill is a distinct topology: it rewrites
   `num_fused_shared_experts` during top-k setup and was explicitly excluded.
5. In normal capture mode, the MoE implementation can use its dual-stream
   route only when an alternate stream exists and shared experts are
   standalone. It preserves `alt_stream.wait_stream`, the current-stream wait,
   shared-output add, and all-reduce behavior.
6. The production FP8 linear helper quantizes BF16 caller input with the
   existing per-token/group-128 quantizer and dispatches packed-int32 UE8M0
   scales to DeepGEMM. Task 06 candidates consume those tensors; they do not
   replace the quantizer.

The reached source chain is therefore:

```text
sparse GLM decoder layer
  -> standalone shared expert (fusion count zero)
  -> merged gate_up_proj
  -> production BF16-to-FP8 group-128 quantizer
  -> packed UE8M0 DeepGEMM gate-up
  -> BF16 [M,4096]
  -> exact SiLU-and-multiply
  -> BF16 [M,2048]
```

Checkpoint-backed runtime selection, concrete server arguments, and a real
TP8/DP8/EP8 SBO critical path cannot be asserted on this host. They remain an
external gate, and the synthetic alternate-stream test is not relabeled as
production reachability.

## Frozen ABI

| Tensor | Shape | Dtype/layout |
|---|---|---|
| caller input | `[M,6144]` | BF16 contiguous |
| quantized activation | `[M,6144]` | FP8 E4M3 contiguous |
| activation scale | `[M,12]` | int32 packed UE8M0, stride `[1,M]` |
| merged gate/up weight | `[4096,6144]` | FP8 E4M3 contiguous |
| weight scale | `[4096,12]` | int32 packed UE8M0, stride `[1,4096]` |
| B1 output | `[M,4096]` | caller-owned BF16 contiguous |
| B2 output | `[M,2048]` | caller-owned BF16 contiguous |

`M` is independently 16 or 32. K has 48 K128 scale groups and each packed
int32 holds four exponent bytes. Gate is rows `[0,2048)` and up is rows
`[2048,4096)`. There is no bias, LoRA, clamp, alpha, repack, physical
transpose, scale tensor materialization, output adapter, or workspace.

The exact fused semantic is:

```text
gate = gate_up[:, :2048]
up   = gate_up[:, 2048:]
out  = (gate / (1 + exp(-gate))) * up
```

The epilogue evaluates this in FP32 and converts the final value once to BF16.

## Topology, stream, and graph proof

The final correctness record independently captures eager and graph execution
on non-default streams:

- B1 candidate: one kernel, block `[256,1,1]`, grid `[32,1,1]`;
- B2 candidate: one kernel, block `[256,1,1]`, grid `[16,1,1]`;
- stock B2 boundary: two kernels, DeepGEMM followed by FlashInfer
  `act_and_mul`;
- candidate output pointers remain caller-owned and stable;
- poisoned output is refreshed, changed inputs/scales change output, and
  graph replay is deterministic;
- no activation helper or other forbidden candidate node appears.

Both candidates use cluster `1x1x1`, one-SM TMEM allocation, and caller-current
stream launches. They add no stream, event, synchronization, or default-stream
detour. Synthetic producer/consumer alternate-stream event ordering passes for
M16 and M32, but is diagnostic only.

The explicit candidate APIs reject wrong shape, M, N, K, dtype, stride,
scale layout, output ownership, weight identity, semantic mode, layer identity,
fused-shared mode, and other unsupported topology before launch. The final
matrix exercises 23 fail-closed host/ABI probes. Since no model dispatch was
integrated, early dense N24576, routed grouped W13, fused shared/Waterfill,
prefill, and every unsupported route remain stock by construction.

## Environment and availability

| Item | Audited value |
|---|---|
| GPUs | four NVIDIA B200, SM100, 148 SM each |
| driver | 610.43.02 |
| CUDA toolkit | 13.2.78 |
| PyTorch | 2.11.0+cu130 |
| NCU / Nsys | 2026.1.1 / 2025.6.3 |
| installed `sgl-deep-gemm` | 0.1.4 |
| installed `_C.so` SHA256 | `0901459aa5687df50b030f1516d1de38afb24ed920d060583d932fb465f70a07` |
| staged Task 06 `_C.so` SHA256 | `ff0c4707948ba260826499514e505634eb0f081de89b8fd280139687667ee6a5` |
| CUTLASS | 4.2.1, pinned `f3fde58372d33e9a5650ba7b80fc48b3b49d40c8` |
| root free space at closure | 42,445,312,000 bytes |
| Task 06 cache | 5.6 MiB |
| immutable checkpoint weights | unavailable |
| TP8/DP8/EP8 lane | unavailable on four-GPU host |

The CUTLASS pin comes from
`third_party/DeepGEMM-GLM52/provenance/bootstrap.json`; its vendored README
identifies version 4.2.1. This avoids incorrectly treating the vendored
CUTLASS directory as an independent Git worktree.

