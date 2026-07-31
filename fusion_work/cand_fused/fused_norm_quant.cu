// Identity 1: fused_add_rmsnorm + per_token_group_quant_fp8(ue8m0, column-major
// TMA-aligned packed scales) in ONE kernel.
//
// Replaces two graph nodes with one.  Measured floors that motivate it
// (B200, CUDA-graph replay, CUPTI span median, evidence/01_stage_floors.json):
//     do-nothing kernel        1.408 us   <- the launch floor
//     fused_add_rmsnorm        3.904 us
//     per_token_group_quant    2.304 us
// so 6.208 us of a 20.4 us production region is spent on ~0.7 MB of traffic.
// Both kernels are pure latency; one kernel that keeps the normed row in
// registers should land near the floor.
//
// NUMERICS: this is written to be BIT-EXACT against the two stock kernels, not
// merely within tolerance, because the fp8 path is unforgiving — the harness
// allows calc_diff 5e-6, which (see evidence/) is only ~0.3% of activation
// elements allowed to differ by one fp8 ulp.  Every step below mirrors the
// stock source:
//   * flashinfer norm.cuh FusedAddRMSNormKernel — x is accumulated in fp32,
//     residual is the bf16 round of x, sum_sq is reduced with a butterfly
//     shfl_xor over 32 lanes and then a second butterfly over the warp sums,
//     rms_rcp uses PTX rsqrt.approx.ftz.f32, and the normed value is written as
//     bf16 from the fp32 x (NOT from the rounded residual).
//   * sglang per_token_group_quant_8bit_v2.cuh — amax over the 128-element
//     group in fp32, exp = fast_log2_ceil(amax * (1/448)), quantize with the
//     ROUNDED power-of-two scale, __nv_cvt_float2_to_fp8x2 SATFINITE E4M3, and
//     the scale byte is bits(2^exp) >> 23 written into the packed int32
//     MN-major layout.
//
// The one deliberate divergence is that x lives in registers instead of the
// stock kernel's 24 KiB of shared memory; that is a storage choice and does not
// touch the arithmetic.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <torch/all.h>

#include <ATen/cuda/CUDAContext.h>

namespace {

constexpr int kVec = 8;            // 8 bf16 = 16 B = one uint4
constexpr int kGroup = 128;        // quant group; 128/8 = 16 lanes per group
constexpr int kLanesPerGroup = kGroup / kVec;
constexpr float kFp8Max = 448.0f;
constexpr float kFp8MaxInv = 1.0f / 448.0f;

__device__ __forceinline__ float rsqrt_approx_ftz(float x) {
  float y;
  asm volatile("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// Copied from sglang per_token_group_quant_8bit_v2.cuh (itself from DeepEP).
__device__ __forceinline__ float fast_pow2(int x) {
  return __uint_as_float(static_cast<uint32_t>(x + 127) << 23);
}
__device__ __forceinline__ int fast_log2_ceil(float x) {
  uint32_t bits = __float_as_uint(x);
  uint32_t exp = (bits >> 23) & 0xffu;
  uint32_t man = bits & ((1u << 23) - 1u);
  return static_cast<int>(exp) - 127 + (man != 0u ? 1 : 0);
}

// kMode exists to measure this kernel's own floor with the access pattern,
// launch geometry and vector width held fixed, so `full - mem` is exactly the
// cost of the norm+quant machinery and nothing else.  Modes 1-3 are
// numerically WRONG by construction and are never reachable from run().
//   0 FULL : the real kernel
//   3 NORM : + row reduction + norm weight + normed bf16, no quantization
//   2 RED  : + row reduction only
//   1 MEM  : the mandatory traffic alone — read hidden+residual, write residual
enum { kModeFull = 0, kModeMem = 1, kModeRed = 2, kModeNorm = 3 };

// One block per token row.  blockDim.x == 32, blockDim.y == K / (kVec * 32),
// i.e. exactly one 8-element vector per thread and exactly one pass over the
// row, which is what the stock norm kernel also picks for K=6144 (768 threads).
template <int kNumWarps, int kMode = kModeFull>
__global__ __launch_bounds__(kNumWarps * 32) void fused_add_rmsnorm_quant_ue8m0_kernel(
    __nv_bfloat16* __restrict__ hidden,       // [M, K]  in+out (normed)
    __nv_bfloat16* __restrict__ residual,     // [M, K]  in+out (x)
    const __nv_bfloat16* __restrict__ weight, // [K]
    __nv_fp8_storage_t* __restrict__ out_q,   // [M, K]
    uint32_t* __restrict__ out_s,             // packed int32, MN-major
    const int K, const int aligned_mn, const float eps, const bool write_hidden) {
  const int row = blockIdx.x;
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int tid = tx + ty * 32;
  const int base = row * K + tid * kVec;

  __shared__ float smem_warp[kNumWarps];

#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;");
#endif

  // ── pass 1: x = hidden + residual (fp32), store residual, accumulate sum_sq
  //
  // All three global loads are issued up front, before the block reduction.
  // The norm weight is only *used* after the two __syncthreads(), but issuing
  // it here overlaps its DRAM latency with the reduction instead of paying a
  // second serial round trip afterwards.  At M=16 this kernel is pure latency
  // (0.7 MB of traffic against a 1.408 us launch floor), so the number of
  // dependent DRAM round trips is the whole cost model.
  const uint4 hv = *reinterpret_cast<const uint4*>(hidden + base);
  const uint4 rv = *reinterpret_cast<const uint4*>(residual + base);
  uint4 wv{};
  if constexpr (kMode == kModeFull || kMode == kModeNorm)
    wv = __ldg(reinterpret_cast<const uint4*>(weight + tid * kVec));
  const __nv_bfloat16* hb = reinterpret_cast<const __nv_bfloat16*>(&hv);
  const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&rv);

  float x[kVec];
  uint4 outv;
  __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&outv);
  float sum_sq = 0.f;
#pragma unroll
  for (int j = 0; j < kVec; ++j) {
    float v = __bfloat162float(hb[j]);
    v += __bfloat162float(rb[j]);
    sum_sq += v * v;          // same per-thread accumulation order as stock
    ob[j] = __float2bfloat16(v);
    x[j] = v;
  }
  *reinterpret_cast<uint4*>(residual + base) = outv;

  if constexpr (kMode == kModeMem) {
#if (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;");
#endif
    return;
  }

  // Butterfly over the warp, then over the warp sums — the stock order.
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
  smem_warp[ty] = sum_sq;
  __syncthreads();
  if (ty == 0) {
    float s = (tx < kNumWarps) ? smem_warp[tx] : 0.f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    smem_warp[0] = s;
  }
  __syncthreads();
  const float rms_rcp = rsqrt_approx_ftz(smem_warp[0] / static_cast<float>(K) + eps);

  if constexpr (kMode == kModeRed) {
    // Keep the reduction result live so it cannot be dead-code eliminated.
    if (rms_rcp == 12345.678f) out_s[0] = 1u;
#if (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;");
#endif
    return;
  }

  // ── pass 2: normed value, rounded to bf16 exactly as the stock kernel does
  const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
  __nv_bfloat16 nb[kVec];
  float nf[kVec];
  float amax = 0.f;
#pragma unroll
  for (int j = 0; j < kVec; ++j) {
    nb[j] = __float2bfloat16(x[j] * rms_rcp * __bfloat162float(wb[j]));
    nf[j] = __bfloat162float(nb[j]);
    amax = fmaxf(amax, fabsf(nf[j]));
  }
  if (write_hidden || kMode == kModeNorm) {
    uint4 nv;
    __nv_bfloat16* nbp = reinterpret_cast<__nv_bfloat16*>(&nv);
#pragma unroll
    for (int j = 0; j < kVec; ++j) nbp[j] = nb[j];
    *reinterpret_cast<uint4*>(hidden + base) = nv;
  }
  if constexpr (kMode == kModeNorm) {
    if (amax == 12345.678f) out_s[0] = 1u;
#if (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;");
#endif
    return;
  }

  // ── quant: amax over the 16 lanes that share a 128-element group
#pragma unroll
  for (int off = kLanesPerGroup / 2; off > 0; off >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));

  const int exp_scale_inv = fast_log2_ceil(amax * kFp8MaxInv);
  const float y_scale = fast_pow2(-exp_scale_inv);

  const int g = tid / kLanesPerGroup;          // hidden-dim group index
  if ((tid % kLanesPerGroup) == 0) {
    // Packed UE8M0: byte (g % 4) of int32 element ((g / 4) * aligned_mn + row).
    uint8_t* sp = reinterpret_cast<uint8_t*>(out_s);
    sp[((g >> 2) * aligned_mn + row) * 4 + (g & 3)] =
        static_cast<uint8_t>(__float_as_uint(fast_pow2(exp_scale_inv)) >> 23);
  }

  uint2 qbuf;
  __nv_fp8x2_storage_t* qp = reinterpret_cast<__nv_fp8x2_storage_t*>(&qbuf);
#pragma unroll
  for (int j = 0; j < kVec; j += 2) {
    float2 in2 = make_float2(nf[j], nf[j + 1]);
    float2 o2 = __fmul2_rn(in2, make_float2(y_scale, y_scale));
    o2.x = fminf(fmaxf(o2.x, -kFp8Max), kFp8Max);
    o2.y = fminf(fmaxf(o2.y, -kFp8Max), kFp8Max);
    qp[j / 2] = __nv_cvt_float2_to_fp8x2(o2, __NV_SATFINITE, __NV_E4M3);
  }
  *reinterpret_cast<uint2*>(out_q + base) = qbuf;

#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

}  // namespace

// out_q / out_s are allocated by the caller (mirroring the stock wrapper, which
// allocates them per call) so nothing is cached across calls.
void fused_add_rmsnorm_quant_ue8m0_mode(at::Tensor hidden, at::Tensor residual,
                                        at::Tensor weight, at::Tensor out_q,
                                        at::Tensor out_s, double eps,
                                        int64_t aligned_mn, bool enable_pdl,
                                        bool write_hidden, int64_t mode) {
  TORCH_CHECK(hidden.is_cuda() && hidden.dim() == 2 && hidden.is_contiguous());
  TORCH_CHECK(hidden.scalar_type() == at::kBFloat16);
  const int M = hidden.size(0), K = hidden.size(1);
  TORCH_CHECK(K % (kVec * 32) == 0, "K must be a multiple of 256");
  TORCH_CHECK(K % kGroup == 0);
  const int num_warps = K / (kVec * 32);
  TORCH_CHECK(num_warps == 24, "this build is specialised for K=6144 (24 warps)");

  auto stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(M);
  cfg.blockDim = dim3(32, num_warps);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = enable_pdl;
  cfg.numAttrs = 1;
  cfg.attrs = attrs;

#define LAUNCH(MODE)                                                            \
  C10_CUDA_CHECK(cudaLaunchKernelEx(                                            \
      &cfg, fused_add_rmsnorm_quant_ue8m0_kernel<24, MODE>,                     \
      reinterpret_cast<__nv_bfloat16*>(hidden.data_ptr()),                      \
      reinterpret_cast<__nv_bfloat16*>(residual.data_ptr()),                    \
      reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),                \
      reinterpret_cast<__nv_fp8_storage_t*>(out_q.data_ptr()),                  \
      reinterpret_cast<uint32_t*>(out_s.data_ptr()), K,                         \
      static_cast<int>(aligned_mn), static_cast<float>(eps), write_hidden))

  switch (mode) {
    case kModeMem:  LAUNCH(kModeMem);  break;
    case kModeRed:  LAUNCH(kModeRed);  break;
    case kModeNorm: LAUNCH(kModeNorm); break;
    default:        LAUNCH(kModeFull); break;
  }
#undef LAUNCH
}

void fused_add_rmsnorm_quant_ue8m0(at::Tensor hidden, at::Tensor residual,
                                   at::Tensor weight, at::Tensor out_q,
                                   at::Tensor out_s, double eps,
                                   int64_t aligned_mn, bool enable_pdl,
                                   bool write_hidden) {
  fused_add_rmsnorm_quant_ue8m0_mode(hidden, residual, weight, out_q, out_s, eps,
                                     aligned_mn, enable_pdl, write_hidden,
                                     kModeFull);
}

TORCH_LIBRARY_FRAGMENT(glm52_fusion, m) {
  m.def(
      "fused_add_rmsnorm_quant_ue8m0(Tensor(a!) hidden, Tensor(b!) residual, "
      "Tensor weight, Tensor(c!) out_q, Tensor(d!) out_s, float eps, "
      "int aligned_mn, bool enable_pdl, bool write_hidden) -> ()");
  m.def(
      "fused_add_rmsnorm_quant_ue8m0_mode(Tensor(a!) hidden, Tensor(b!) residual, "
      "Tensor weight, Tensor(c!) out_q, Tensor(d!) out_s, float eps, "
      "int aligned_mn, bool enable_pdl, bool write_hidden, int mode) -> ()");
}
TORCH_LIBRARY_IMPL(glm52_fusion, CUDA, m) {
  m.impl("fused_add_rmsnorm_quant_ue8m0", &fused_add_rmsnorm_quant_ue8m0);
  m.impl("fused_add_rmsnorm_quant_ue8m0_mode", &fused_add_rmsnorm_quant_ue8m0_mode);
}
