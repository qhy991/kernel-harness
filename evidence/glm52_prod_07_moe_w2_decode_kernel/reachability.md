# Production W2 reachability

Date: 2026-07-22

## Current SGLang call chain

GLM-5.2 inherits the DeepSeek-v2 MoE implementation in
`python/sglang/srt/models/glm4_moe.py`. With DeepEP enabled, the model selects
`DeepEPMoE`, dispatches tokens through the DeepEP low-latency path, and resolves
the FP8 runner to `DeepGemmMoeRunner`. The runner performs, in order:

1. fused W13 masked grouped GEMM;
2. fused SwiGLU plus production FP8/UE8M0 quantization;
3. W2 masked grouped GEMM;
4. DeepEP combine.

The exact W2 call is
`python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:551` into
`python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py:35`, which reaches
`deep_gemm.fp8_m_grouped_gemm_nt_masked`. No mathematically similar frozen task
is used as production evidence.

## Fixed rank-local ABI

| Field | M16 bucket | M32 bucket |
|---|---:|---:|
| decode tokens per rank | 16 | 32 |
| local experts | 32 | 32 |
| expert slab | 1024 | 1024 |
| plan-catalogue `expected_m` | 4 | 8 |
| current-source `expected_m` | 5 | 9 |
| activation | FP8 E4M3 `[32,1024,2048]` | same |
| activation scale | packed int32 UE8M0 `[32,1024,4]` | same |
| W2 weight | FP8 E4M3 `[32,6144,2048]` | same |
| weight scale | packed int32 UE8M0 `[32,6144,4]` | same |
| output | BF16 `[32,1024,6144]` | same |
| valid assignments | 128 | 256 |

The deterministic production-ABI microbenchmark masks are:

- M16: `[2,3,6,3,1,5,3,7,5,6,8,5,4,3,2,1,2,4,7,5,5,1,3,9,5,5,4,2,2,4,4,2]`
- M32: `[4,5,9,7,5,9,11,9,8,11,14,6,9,5,8,5,6,9,13,7,7,5,8,14,11,7,8,7,7,9,8,5]`

They sum to `M * topk` (128 and 256) and are passed as actual per-expert kernel
arguments; `expected_m` is only a scheduling hint. They are deterministic
production-ABI workload data, not a runtime-observed EP8 router trace. Capturing
the live EP8 `packed_recv_count` remains part of the external eight-rank gate.

DeepEP computes `expected_m` from rank-local traffic at
`token_dispatcher/deepep.py:675`. Current source adds `self.num_experts` rather
than `self.num_experts - 1` before division, so exactly divisible traffic gets
one unit of headroom: 5/9 rather than the plan catalogue's 4/8. The fixed 4/8
workloads remain unchanged and separately named 5/9 probes capture the current
caller. Its B200 dispatch asks for rounded packed UE8M0 scales at
`deepep.py:731`. The slab of 1024 corresponds to
`SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024`; the repository default is
128 and therefore must be overridden by the target launch.

## Recipe, overlap, stream, and return contracts

Ordinary GLM-5.2 block FP8 reaches W2 with `recipe_a=None` and `recipe_b=None`.
On B200, routed W2 combine/down-GEMM two-stream overlap is disabled by
`single_batch_overlap.py:28`; consequently the current W2 call has
`overlap_args=None`, uses DeepGEMM's process-global SM allocation, and has no
overlap tuple to feed combine. Shared-expert communication may still reserve
SMs in a different enclosing region and is not evidence that routed W2 does.

The wrapper contract remains important: whenever overlap is enabled on a
supported topology, it temporarily scopes `deep_gemm.get_num_sms()` to
`overlap_args.num_sms`, forwards `enable_overlap`, `max_block_n`, and `signal`,
and returns DeepGEMM's `(block_m, threshold)` tuple to the combine path. Recipes
and overlap both bypass the GLM52 replacement. The CPU regression test in the
isolated SGLang worktree covers the bypass, argument identity, SM scope,
return-value preservation, replacement success, and fail-closed stock path.

The exact microbenchmark records the current CUDA stream and capture state.
Graph replay uses fixed production pointers and a separately persisted repeated
replay check; it is not relabeled as a complete serving graph.

## Dispatch and graph caveat

`glm52_opt.dispatch` needs the real forward M because the tensor's physical M is
the slab (1024). Normal eager forward installs that context in
`model_runner.py:3153`, but decode graph capture directly calls `model.forward`
in `decode_cuda_graph_runner.py:928` and bypasses the setter. A future
GLM52-dispatch integration must repair and test that capture context. It does not
affect the stock DeepGEMM heuristic experiment, which receives `expected_m`
directly.

## Package and cache identity caveat

The repository declares `sgl-deep-gemm==0.1.4.post1`, while the shared harness
venv contains distribution `0.1.4`. Goal measurements therefore prepend an
isolated PyPI `0.1.4.post1` overlay under the isolated SGLang worktree; the venv
is not modified. The peeled upstream tag is
`edcf77b276965de8f03cdc47c23f01b08bf7c7ab`, and the target SM100 1D1D device
source has the same SHA256 in the 0.1.4 and 0.1.4.post1 wheels. Full wheel,
extension, source, and submodule provenance is in
`stock_deep_gemm_provenance.json`.

The pinned post1 package still lacks overlap keywords in its Python
grouped-masked signature. That is latent for current B200 routed W2 because
overlap is disabled, but it prevents this host from certifying an
overlap-enabled production lane.

Every GPU artifact records the resolved `deep_gemm` Python file, extension path
and SHA256, JIT cache path, selected config log, generated kernel artifacts, and
both repository states. The source-only prediction is BM128/BN128/BK128,
cluster 1x2, 148 caller SMs, 1536 tasks, 11 waves, and a 56-task last wave; it is
not treated as runtime evidence until the locked config trace confirms it.

## Topology boundary

The fixed ABI represents EP8 rank-local geometry. Single-GPU invocation proves
only the exact leaf ABI. Four-rank DeepEP runs are labeled TP4/DP4/EP4
diagnostics. Only an eight-rank dispatch -> W13 -> SwiGLU+quant -> W2 -> combine
run can satisfy the production region gate.
