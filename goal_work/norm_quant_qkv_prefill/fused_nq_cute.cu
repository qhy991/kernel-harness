// Identity 1, take 2: fused add_rmsnorm + per-token-group ue8m0 fp8 quant that
// clones the reduction ACTUALLY EXECUTED by sgl_kernel.fused_add_rmsnorm.
//
// The decoy that cost the first attempt: `flashinfer/norm.cuh`'s
// FusedAddRMSNormKernel is present, JIT-buildable, and reads like the reference —
// but it is NOT what runs. flashinfer/norm/__init__.py:271 branches on
// `_USE_CUDA_NORM = os.environ.get("FLASHINFER_USE_CUDA_NORM","0")=="1"`, which is
// FALSE by default, so the live path is `fused_add_rmsnorm_cute`, the CuTe-DSL
// kernel in flashinfer/norm/kernels/fused_add_rmsnorm.py. The two differ in
// thread/value layout AND in butterfly direction, so matching norm.cuh exactly
// still leaves ~1 row in 15 wrong. Byte-identity is mandatory here: one flipped
// fp8 byte perturbs its whole N-wide output row and costs ~49 harness elementwise
// failures, while calc_diff stays at 1e-8 against a 5e-6 tolerance and cannot see
// it at all.
//
// Spec being reproduced, for H=6144 / bf16 / sm100:
//   cluster_n=1, threads_per_row=64, num_threads=128, rows_per_block=2,
//   vec_size=8, num_vec_blocks=12, grid=(ceil(M/2),1,1)
//   thread tid owns row tid/64 and columns (tid%64)*8 + j + 512*b
//   per-thread sum: sequential over the FLAT order v = j + 8*b (b outer, j inner),
//     contracted to one FMA per value
//   warp butterfly with ASCENDING offsets 1,2,4,8,16   (norm.cuh descends — a
//     different sum)
//   lane0-per-warp -> smem[row][warp%2] -> a second 32-wide butterfly over
//     [a,b,0,...], which yields exactly a+b
//   mean = sum_sq / float(H) (IEEE div.rn); rstd = rsqrt.approx.ftz.f32(mean+eps)
//   y = (h * rstd) * (weight_bias + w), rounded to bf16 from the UNROUNDED fp32 h
//
// Quant half, from sglang per_token_group_quant_8bit_v2.cuh: amax over the group
// with a 1e-10 floor, e = ceil_log2(amax/448) on the raw exponent bits,
// scale = 2^-e, stored byte = e+127, q = cvt_fp8(clamp(v*scale,-448,448)).
// A 128-wide quant group is exactly 16 consecutive lanes of one vec-block, and
// MAX is exact and order-independent, so that reduction needs no direction match.
//
// The fusion: the normalised activation never reaches HBM. It lives in the
// NVB*VEC fp32 registers already holding x, so the [M,K] bf16 store and its
// reload disappear (0.637x the norm+quant traffic, one fewer graph node).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace {

constexpr int VEC = 8;             // vec_size
constexpr int TPR = 64;            // threads_per_row
constexpr int RPB = 2;             // rows_per_block  (num_threads / TPR)
constexpr int GROUP = 128;         // quant group
constexpr float FP8_MAX = 448.0f;
constexpr float LOCAL_ABSMAX_ABS = 1e-10f;

__device__ __forceinline__ float rsqrt_approx_ftz(float x) {
  float y;
  asm volatile("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float fast_pow2(int x) {
  return __uint_as_float(static_cast<uint32_t>((x + 127) << 23));
}
__device__ __forceinline__ int fast_log2_ceil(float x) {
  auto b = __float_as_uint(x);
  return static_cast<int>((b >> 23) & 0xff) - 127 + ((b & ((1 << 23) - 1)) != 0);
}

struct __align__(16) bf16x8 { __nv_bfloat16 v[VEC]; };

template <int NVB>                 // num_vec_blocks; VEC*TPR*NVB == H
__global__ __launch_bounds__(TPR* RPB) void fused_nq_cute_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    __nv_fp8_storage_t* __restrict__ q_out,
    uint8_t* __restrict__ s_out,
    __nv_bfloat16* __restrict__ yb_out,        // debug tap, may be null
    const int n_rows, const int H, const int s_pack_stride, const float eps) {
  const int tid = threadIdx.x;
  const int row_in_blk = tid / TPR;
  const int lane = tid % TPR;                  // 0..63, position within the row
  const int row = blockIdx.x * RPB + row_in_blk;
  const int warp_in_row = lane / 32;           // == (tid/32) % 2

  __shared__ float red[RPB][2];

  const bool active = row < n_rows;
  const size_t rbase = static_cast<size_t>(row) * H;

  // ── pass 1: x = h + r in fp32, store the bf16 residual, accumulate sum_sq ──
  float xs[NVB * VEC];
  float sum_sq = 0.f;
#pragma unroll
  for (int b = 0; b < NVB; ++b) {
    const int col = lane * VEC + b * (VEC * TPR);
    bf16x8 hv, rv;
    if (active) {
      hv = *reinterpret_cast<const bf16x8*>(hidden + rbase + col);
      rv = *reinterpret_cast<const bf16x8*>(residual + rbase + col);
    } else {
#pragma unroll
      for (int j = 0; j < VEC; ++j) {
        hv.v[j] = __float2bfloat16(0.f);
        rv.v[j] = __float2bfloat16(0.f);
      }
    }
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      float x = __bfloat162float(hv.v[j]);
      x += __bfloat162float(rv.v[j]);
      rv.v[j] = __float2bfloat16(x);
      xs[b * VEC + j] = x;
    }
    if (active)
      *reinterpret_cast<bf16x8*>(residual + rbase + col) = rv;
  }

  // The FMA chain is a 96-deep serial dependency (the flat order v = j + VEC*b
  // is pinned by the reference, so it cannot be re-associated). Keeping it in
  // the load loop makes ptxas interleave the two and hide the 12 vector loads
  // BEHIND the chain, which at ~8 warps/SM there is nothing to cover. Hoisting
  // every load into the loop above and running the chain separately lets all 12
  // load pairs issue up front; the summation order is unchanged.
#pragma unroll
  for (int v = 0; v < NVB * VEC; ++v) sum_sq = __fmaf_rn(xs[v], xs[v], sum_sq);

  // ── ASCENDING butterfly, then one value per warp, then a+b ──
#pragma unroll
  for (int off = 1; off < 32; off *= 2)
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
  if ((lane % 32) == 0) red[row_in_blk][warp_in_row] = sum_sq;
  __syncthreads();
  {
    const int l = tid % 32;
    float v = (l < (TPR / 32)) ? red[row_in_blk][l] : 0.f;
#pragma unroll
    for (int off = 1; off < 32; off *= 2)
      v += __shfl_xor_sync(0xffffffffu, v, off);
    sum_sq = v;                                  // exactly a + b
  }

  // MUST be IEEE div.rn. This file is built with -use_fast_math, under which a
  // plain `/` becomes div.approx and lands 1-2 fp8 bytes away from the reference.
  const float mean = __fdiv_rn(sum_sq, static_cast<float>(H));
  const float rstd = rsqrt_approx_ftz(mean + eps);

  if (!active) return;

  // ── pass 2: normalise from the UNROUNDED fp32 x, bf16-round, ue8m0 quantise ──
#pragma unroll
  for (int b = 0; b < NVB; ++b) {
    const int col = lane * VEC + b * (VEC * TPR);
    const bf16x8 wv = *reinterpret_cast<const bf16x8*>(weight + col);

    float yb[VEC];
    float amax = LOCAL_ABSMAX_ABS;
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      const float y = (xs[b * VEC + j] * rstd) * (0.f + __bfloat162float(wv.v[j]));
      yb[j] = __bfloat162float(__float2bfloat16(y));
      amax = fmaxf(amax, fabsf(yb[j]));
    }
    // a 128-column group is 16 consecutive lanes; MAX is order-independent
    constexpr int kLanesPerGroup = GROUP / VEC;             // 16
#pragma unroll
    for (int off = kLanesPerGroup / 2; off > 0; off /= 2)
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));

    const int e = fast_log2_ceil(amax * (1.0f / FP8_MAX));
    const float scale = fast_pow2(-e);

    __nv_fp8_storage_t qv[VEC];
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      float v = fminf(fmaxf(yb[j] * scale, -FP8_MAX), FP8_MAX);
      qv[j] = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    }
    *reinterpret_cast<uint2*>(q_out + rbase + col) = *reinterpret_cast<uint2*>(qv);

    if ((lane % kLanesPerGroup) == 0) {
      const int g = b * (TPR / kLanesPerGroup) + lane / kLanesPerGroup;
      s_out[(g / 4) * (static_cast<size_t>(s_pack_stride) * 4) +
            static_cast<size_t>(row) * 4 + (g % 4)] =
          static_cast<uint8_t>(__float_as_uint(fast_pow2(e)) >> 23);
    }
    if (yb_out != nullptr) {
      bf16x8 yv;
#pragma unroll
      for (int j = 0; j < VEC; ++j) yv.v[j] = __float2bfloat16(yb[j]);
      *reinterpret_cast<bf16x8*>(yb_out + rbase + col) = yv;
    }
  }
}

}  // namespace

void fused_nq_cute(torch::Tensor hidden, torch::Tensor residual,
                   torch::Tensor weight, torch::Tensor q_out, torch::Tensor s_out,
                   int64_t s_pack_stride, double eps,
                   c10::optional<torch::Tensor> yb_out) {
  TORCH_CHECK(hidden.is_cuda() && hidden.is_contiguous(), "hidden must be contiguous cuda");
  TORCH_CHECK(hidden.scalar_type() == torch::kBFloat16, "hidden must be bf16");
  TORCH_CHECK(s_out.scalar_type() == torch::kUInt8, "s_out must be the uint8 view");
  const int M = hidden.size(0), H = hidden.size(1);
  TORCH_CHECK(H % GROUP == 0, "H must be divisible by the quant group");
  const int nvb = H / (VEC * TPR);                 // derived from H, not restated
  TORCH_CHECK(nvb * VEC * TPR == H, "H must equal VEC*TPR*num_vec_blocks");

  __nv_bfloat16* ybp = yb_out.has_value()
      ? reinterpret_cast<__nv_bfloat16*>(yb_out->data_ptr()) : nullptr;
  auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid((M + RPB - 1) / RPB), block(TPR * RPB);

#define LAUNCH(N)                                                              \
  fused_nq_cute_kernel<N><<<grid, block, 0, stream>>>(                         \
      reinterpret_cast<const __nv_bfloat16*>(hidden.data_ptr()),               \
      reinterpret_cast<__nv_bfloat16*>(residual.data_ptr()),                   \
      reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),               \
      reinterpret_cast<__nv_fp8_storage_t*>(q_out.data_ptr()),                 \
      reinterpret_cast<uint8_t*>(s_out.data_ptr()), ybp,                       \
      M, H, static_cast<int>(s_pack_stride), static_cast<float>(eps))
  switch (nvb) {
    case 12: LAUNCH(12); break;
    case 8:  LAUNCH(8);  break;
    case 16: LAUNCH(16); break;
    default: TORCH_CHECK(false, "unsupported num_vec_blocks ", nvb);
  }
#undef LAUNCH
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_nq_cute", &fused_nq_cute, "fused add_rmsnorm + ue8m0 fp8 quant");
}
