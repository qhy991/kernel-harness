# Task 02 pre-GPU and production-route audit

Date: 2026-07-29 UTC

## Decision

The only promotional bucket was frozen before candidate work as local prefill
`M=4096, N=2624, K=6144`, with SGLang's stock packed-int32 UE8M0 ABI. The old
FP32-scale archive, its packing kernel and allocations, and its process-global
PDL mutation were excluded from the denominator and were never reached.

The exact starting revisions were verified as ancestors:

- Kernel-Harness:
  `e6ddb0f27a9206b705e70d9029b2a9d10fe457c2`;
- SGLang: `57ea0e8dd98b90d9cf33098b11316ba7f5628bdf`;
- branch in both repositories:
  `goal/glm52-v2-02-attn-fused-qkv-a-prefill`.

The implementation revisions used by the final clean measurements were
Kernel-Harness `099e403d91d47fe8379b1ace31d7e46925cdb8f4` and SGLang
`811ed57af0929bebc48a1655e7e666bac8cd75cd`. Both repositories were clean in
the recorded result provenance.

## Environment and resource gate

The launch audit recorded four NVIDIA B200 GPUs (`sm_100`, 148 SMs and
183359 MiB each), driver 610.43.02, CUDA toolkit 13.2.78, PyTorch
2.11.0+cu130, Triton 3.6.0, Nsight Compute 2026.1.1, and CUTLASS 4.2.1 at
`f3fde58372d3`. The installed production `sgl-deep-gemm` is 0.1.4:

- distribution: 872 files, 29,479,319 bytes, tree SHA256
  `8d29fc1c1a74e41d03464617a58ce50f63c6570430e1b8815abae84e7d815ed4`;
- loaded `_C.so` SHA256
  `0901459aa5687df50b030f1516d1de38afb24ed920d060583d932fb465f70a07`.

The campaign audit had more than the mandatory 8 GiB root-volume reserve.
The terminal recheck reported 45 GiB free. Every CUDA, build, disassembly, and
NCU command ran through
`/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh`, with caches under
`/home/qinhaiyan/glm52-v2-goal-runs/cache/02-attn_fused_qkv_a_prefill`.

No exact `zai-org/GLM-5.2-FP8` checkpoint shards or eight-B200 topology are
present. A cached NVFP4 configuration is not a substitute.

## Reached production route

Source tracing and runtime profiler/graph evidence froze this path:

```text
LayerCommunicator pre-attention path
  -> AttentionInputs.fetch_qkv_latent
  -> DeepseekV2AttentionMLA.prepare_qkv_latent
  -> ReplicatedLinear(fused_qkv_a_proj_with_mqa)
  -> Fp8LinearMethod.apply
  -> BF16 per-token/group-128 activation quantization
  -> packed-int32 UE8M0 DeepGEMM
  -> BF16 [4096,2624]
  -> split [2048,512,64]
  -> RMSNorm(q-latent) and RMSNorm(k-nope)
```

The local route is `ForwardMode.EXTEND`, eager prefill. PCG is disabled and
BCG is incompatible with the reached normal-prefill route. Synthetic CUDA
Graph timing is therefore diagnostic, but independent graph capture and
semantic liveness remain required. Attention projection topology is replicated
attention TP1 with no input scatter and no collective at this boundary, so a
TP4 collective diagnostic is not applicable.

The stock and candidate arms used the same physical B200
`GPU-30b619de-87f2-1862-0d07-a595da8fe417`, P0, 1965 MHz SM and 3996 MHz
memory clocks, stream ownership, tensors, allocations, quantizer, output work,
split views, and RMSNorm kernels. PDL remained false, `num_sms=148`, and tensor
core utilization target remained 100.

## Frozen ABI

| Tensor | Shape | Dtype | Layout |
|---|---:|---|---|
| hidden input | `[4096,6144]` | BF16 | contiguous row-major |
| quantized activation | `[4096,6144]` | FP8 E4M3 | contiguous row-major |
| activation scale | `[4096,12]` | int32 packed UE8M0 | stride `[1,4096]` |
| weight | `[2624,6144]` | FP8 E4M3 | contiguous row-major |
| weight scale | `[2624,12]` | int32 packed UE8M0 | stride `[1,2624]` |
| output | `[4096,2624]` | BF16 | contiguous row-major |

There are 48 K128 scale groups and four exponent bytes in each logical int32
word. Bias, timed unpack/repack/transpose, scale conversion, workspace,
adapter kernels, and output copies are absent.

## Stock identity and denominator

The reached stock DeepGEMM symbol has dynamic compiled dimensions
`M/N/K=(0,0,0)`, tile configuration `128x224x128`, six pipeline stages,
148-SM scheduling, grid `[148,1,1]`, block `[256,1,1]`, cluster `[2,1,1]`,
and 210,732 bytes dynamic shared memory. It uses 54 registers and has no
local-memory spill.

Stock PTX contains 90 `tcgen05.mma.cta_group::2` instructions and stock SASS
contains 90 `UTCQMMA.2CTA` instructions. The live launch has actual two-CTA
cluster geometry. Thus both the stock denominator and retained A1 candidate
are genuine two-SM kernels; no schedule label was treated as proof.

Six A0 stock-versus-stock controls covered leaf, apply, and containing region
in eager and independent CUDA Graph modes. Every control was valid and
force-classified non-win. Eager pooled ratios were 0.999806x, 1.004101x, and
0.998566x respectively; graph pooled ratios were 0.998691x, 1.007555x, and
1.001313x.

The source-tuning control later pinned one DeepGEMM tree SHA256
`95d6fd49729ced1cf3589a9888ccc51703991e23720433b551a6901022ab1457`.
Stock and private modules coexisted in one process, the private module could
change its own SM setting without changing stock state, and both retained
PDL=false. That isolation result is authenticated in `RAW_SHA256SUMS`.
