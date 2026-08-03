// B300 cooperative post-attention norm -> router -> top-k mechanism probe.
//
// Phase 1 reproduces FlashInfer CuTe-DSL fused_add_rmsnorm's reduction tree for
// H=6144. Phase 2 reproduces dsv3_router_gemm's 128-thread BF16 dot-product tree.
// Phase 3 reproduces moe_fused_gate's small-token sigmoid+bias top-8 semantics.
// Grid barriers are legal only when all 256 expert CTAs are resident, so the host
// launcher proves that condition with the occupancy API before the first launch.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <cooperative_groups.h>
#include <cuda_bf16.h>

#include <cfloat>
#include <cstdint>

namespace cg = cooperative_groups;

namespace {

constexpr int kHidden = 6144;
constexpr int kExperts = 256;
constexpr int kTopK = 8;
constexpr int kThreads = 256;
constexpr int kRouterThreads = 128;
constexpr int kThreadsPerNormRow = 64;
constexpr int kNormRowsPerBlock = 2;
constexpr int kVec = 8;
constexpr int kNormVecBlocks = 12;
constexpr int kNormColStride = 512;
constexpr int kRouterKIters = 6;
constexpr int kRouterWarps = 4;
constexpr int kSharedFloats = 544;

__device__ __forceinline__ float bfly(float x, int mask) {
  float y;
  asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;"
               : "=f"(y)
               : "f"(x), "r"(mask));
  return y;
}

__device__ __forceinline__ float rsqrt_approx_ftz(float x) {
  float y;
  asm volatile("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

template <int M>
__device__ __forceinline__ void phase_norm(
    __nv_bfloat16* hidden,
    __nv_bfloat16* residual,
    const __nv_bfloat16* weight,
    float eps,
    float* smem) {
  const int tid = threadIdx.x;
  const bool norm_thread = tid < kRouterThreads;
  const int row_in_block = tid / kThreadsPerNormRow;
  const int t0 = tid % kThreadsPerNormRow;
  const int row = static_cast<int>(blockIdx.x) * kNormRowsPerBlock + row_in_block;
  const bool live = norm_thread && row < M;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int64_t base = static_cast<int64_t>(row) * kHidden + t0 * kVec;

  float acc = 0.0f;
  float hreg[kNormVecBlocks * kVec];
  if (live) {
#pragma unroll
    for (int b = 0; b < kNormVecBlocks; ++b) {
      const int offset = b * kNormColStride;
      const int4 hv = *reinterpret_cast<const int4*>(hidden + base + offset);
      const int4 rv = *reinterpret_cast<const int4*>(residual + base + offset);
      const __nv_bfloat16* hb = reinterpret_cast<const __nv_bfloat16*>(&hv);
      const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&rv);
      __nv_bfloat16 out[kVec];
#pragma unroll
      for (int j = 0; j < kVec; ++j) {
        const float value = __bfloat162float(hb[j]) + __bfloat162float(rb[j]);
        hreg[b * kVec + j] = value;
        out[j] = __float2bfloat16(value);
        acc = __fmaf_rn(value, value, acc);
      }
      *reinterpret_cast<int4*>(residual + base + offset) =
          *reinterpret_cast<const int4*>(out);
    }
  }

  if (norm_thread) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) acc = acc + bfly(acc, off);
    if (lane == 0) {
      smem[row_in_block * 2 + (warp & 1)] = acc;
    }
  }
  __syncthreads();

  if (live) {
    float reduced = lane < 2 ? smem[row_in_block * 2 + lane] : 0.0f;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      reduced = reduced + bfly(reduced, off);
    }
    const float rstd = rsqrt_approx_ftz(reduced / 6144.0f + eps);
#pragma unroll
    for (int b = 0; b < kNormVecBlocks; ++b) {
      const int offset = b * kNormColStride;
      const int4 wv = *reinterpret_cast<const int4*>(weight + t0 * kVec + offset);
      const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
      __nv_bfloat16 out[kVec];
#pragma unroll
      for (int j = 0; j < kVec; ++j) {
        out[j] = __float2bfloat16(
            (hreg[b * kVec + j] * rstd) * __bfloat162float(wb[j]));
      }
      *reinterpret_cast<int4*>(hidden + base + offset) =
          *reinterpret_cast<const int4*>(out);
    }
  }
  __syncthreads();
}

template <int M>
__device__ __forceinline__ void phase_router(
    const __nv_bfloat16* hidden,
    const __nv_bfloat16* router_weight,
    float* logits,
    float* smem) {
  const int tid = threadIdx.x;
  const int expert = blockIdx.x;
  if (tid < kRouterThreads) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float acc[M] = {};
    int k_base = tid * kVec;
#pragma unroll
    for (int ki = 0; ki < kRouterKIters; ++ki, k_base += 1024) {
      const int4 wv = *reinterpret_cast<const int4*>(
          router_weight + static_cast<int64_t>(expert) * kHidden + k_base);
      const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const int4 av = *reinterpret_cast<const int4*>(
            hidden + static_cast<int64_t>(m) * kHidden + k_base);
        const __nv_bfloat16* ab = reinterpret_cast<const __nv_bfloat16*>(&av);
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
          acc[m] = __fmaf_rn(
              __bfloat162float(ab[j]), __bfloat162float(wb[j]), acc[m]);
        }
      }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        acc[m] = acc[m] + bfly(acc[m], mask);
      }
      if (lane == 0) smem[m * kRouterWarps + warp] = acc[m];
    }
  }
  __syncthreads();

  if (tid < M) {
    float total = 0.0f;
#pragma unroll
    for (int warp = 0; warp < kRouterWarps; ++warp) {
      total += smem[tid * kRouterWarps + warp];
    }
    logits[static_cast<int64_t>(tid) * kExperts + expert] = total;
  }
  __syncthreads();
}

template <int M>
__device__ __forceinline__ void phase_topk(
    const float* logits,
    const float* correction_bias,
    float* topk_weights,
    int32_t* topk_ids,
    float* smem) {
  if (blockIdx.x >= M) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  float* biased_scores = smem;
  float* original_scores = smem + kExperts;
  float* warp_maxs = smem + 2 * kExperts;
  int* warp_experts = reinterpret_cast<int*>(smem + 2 * kExperts + 8);
  int* selected = reinterpret_cast<int*>(smem + 2 * kExperts + 16);

  const float input = logits[static_cast<int64_t>(blockIdx.x) * kExperts + tid];
  const float score = 1.0f / (1.0f + expf(-input));
  biased_scores[tid] = score + correction_bias[tid];
  original_scores[tid] = score;
  __syncthreads();

#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    float max_value = biased_scores[tid];
    int max_expert = tid;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float other_value = __shfl_down_sync(0xffffffffu, max_value, offset);
      const int other_expert = __shfl_down_sync(0xffffffffu, max_expert, offset);
      if (other_value > max_value) {
        max_value = other_value;
        max_expert = other_expert;
      }
    }
    if (lane == 0) {
      warp_maxs[warp] = max_value;
      warp_experts[warp] = max_expert;
    }
    __syncthreads();

    if (warp == 0) {
      max_value = lane < 8 ? warp_maxs[lane] : -FLT_MAX;
      max_expert = lane < 8 ? warp_experts[lane] : -1;
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_value = __shfl_down_sync(0xffffffffu, max_value, offset);
        const int other_expert = __shfl_down_sync(0xffffffffu, max_expert, offset);
        if (other_value > max_value) {
          max_value = other_value;
          max_expert = other_expert;
        }
      }
      if (lane == 0) selected[k] = max_expert;
    }
    __syncthreads();
    if (tid == 0) biased_scores[selected[k]] = -FLT_MAX;
    __syncthreads();
  }

  if (warp == 0) {
    float routed_weight = lane < kTopK ? original_scores[selected[lane]] : 0.0f;
#pragma unroll
    for (int mask = 8; mask > 0; mask >>= 1) {
      routed_weight += __shfl_xor_sync(0xffffffffu, routed_weight, mask, 32);
    }
    const float routed_sum = __shfl_sync(0xffffffffu, routed_weight, 0);
    if (lane < kTopK) {
      const int64_t out = static_cast<int64_t>(blockIdx.x) * kTopK + lane;
      topk_weights[out] = original_scores[selected[lane]] / routed_sum;
      topk_ids[out] = selected[lane];
    }
  }
}

template <int M>
__global__ __launch_bounds__(kThreads, 2) void post_attn_router_coop_kernel(
    __nv_bfloat16* hidden,
    __nv_bfloat16* residual,
    const __nv_bfloat16* norm_weight,
    const __nv_bfloat16* router_weight,
    const float* correction_bias,
    float* logits,
    float* topk_weights,
    int32_t* topk_ids,
    float eps) {
  __shared__ float smem[kSharedFloats];
  cg::grid_group grid = cg::this_grid();

  phase_norm<M>(hidden, residual, norm_weight, eps, smem);
  grid.sync();
  phase_router<M>(hidden, router_weight, logits, smem);
  grid.sync();
  phase_topk<M>(logits, correction_bias, topk_weights, topk_ids, smem);
}

template <int M>
void launch(
    at::Tensor hidden,
    at::Tensor residual,
    at::Tensor norm_weight,
    at::Tensor router_weight,
    at::Tensor correction_bias,
    at::Tensor logits,
    at::Tensor topk_weights,
    at::Tensor topk_ids,
    float eps) {
  auto kernel = post_attn_router_coop_kernel<M>;
  const int device = hidden.get_device();
  static bool occupancy_checked[64] = {};
  if (!occupancy_checked[device]) {
    int active_blocks = 0;
    int sm_count = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active_blocks, kernel, kThreads, 0));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(
        &sm_count, cudaDevAttrMultiProcessorCount, device));
    TORCH_CHECK(
        active_blocks * sm_count >= kExperts,
        "cooperative grid is not all-resident: active_blocks_per_sm=",
        active_blocks,
        " sm_count=",
        sm_count,
        " grid=",
        kExperts);
    occupancy_checked[device] = true;
  }

  auto* hidden_ptr = reinterpret_cast<__nv_bfloat16*>(hidden.data_ptr());
  auto* residual_ptr = reinterpret_cast<__nv_bfloat16*>(residual.data_ptr());
  auto* norm_ptr = reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr());
  auto* router_ptr = reinterpret_cast<const __nv_bfloat16*>(router_weight.data_ptr());
  auto* bias_ptr = correction_bias.data_ptr<float>();
  auto* logits_ptr = logits.data_ptr<float>();
  auto* weights_ptr = topk_weights.data_ptr<float>();
  auto* ids_ptr = topk_ids.data_ptr<int32_t>();
  void* args[] = {
      &hidden_ptr,
      &residual_ptr,
      &norm_ptr,
      &router_ptr,
      &bias_ptr,
      &logits_ptr,
      &weights_ptr,
      &ids_ptr,
      &eps,
  };
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
      reinterpret_cast<const void*>(kernel),
      dim3(kExperts),
      dim3(kThreads),
      args,
      0,
      stream));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void run(
    at::Tensor hidden,
    at::Tensor residual,
    at::Tensor norm_weight,
    at::Tensor router_weight,
    at::Tensor correction_bias,
    at::Tensor logits,
    at::Tensor topk_weights,
    at::Tensor topk_ids,
    double eps) {
  TORCH_CHECK(hidden.is_cuda() && hidden.is_contiguous(), "hidden must be contiguous CUDA");
  TORCH_CHECK(hidden.scalar_type() == at::kBFloat16, "hidden must be BF16");
  TORCH_CHECK(hidden.dim() == 2 && hidden.size(1) == kHidden, "hidden must be [M,6144]");
  TORCH_CHECK(residual.sizes() == hidden.sizes() && residual.is_contiguous(), "bad residual");
  TORCH_CHECK(residual.scalar_type() == at::kBFloat16, "residual must be BF16");
  TORCH_CHECK(norm_weight.numel() == kHidden && norm_weight.scalar_type() == at::kBFloat16, "bad norm weight");
  TORCH_CHECK(router_weight.sizes() == at::IntArrayRef({kExperts, kHidden}), "bad router weight shape");
  TORCH_CHECK(router_weight.scalar_type() == at::kBFloat16 && router_weight.is_contiguous(), "bad router weight");
  TORCH_CHECK(correction_bias.numel() == kExperts && correction_bias.scalar_type() == at::kFloat, "bad bias");
  TORCH_CHECK(logits.sizes() == at::IntArrayRef({hidden.size(0), kExperts}) && logits.scalar_type() == at::kFloat, "bad logits scratch");
  TORCH_CHECK(topk_weights.sizes() == at::IntArrayRef({hidden.size(0), kTopK}) && topk_weights.scalar_type() == at::kFloat, "bad topk weights");
  TORCH_CHECK(topk_ids.sizes() == at::IntArrayRef({hidden.size(0), kTopK}) && topk_ids.scalar_type() == at::kInt, "bad topk ids");

  switch (hidden.size(0)) {
    case 1: launch<1>(hidden, residual, norm_weight, router_weight, correction_bias, logits, topk_weights, topk_ids, static_cast<float>(eps)); break;
    case 2: launch<2>(hidden, residual, norm_weight, router_weight, correction_bias, logits, topk_weights, topk_ids, static_cast<float>(eps)); break;
    case 4: launch<4>(hidden, residual, norm_weight, router_weight, correction_bias, logits, topk_weights, topk_ids, static_cast<float>(eps)); break;
    case 8: launch<8>(hidden, residual, norm_weight, router_weight, correction_bias, logits, topk_weights, topk_ids, static_cast<float>(eps)); break;
    case 12: launch<12>(hidden, residual, norm_weight, router_weight, correction_bias, logits, topk_weights, topk_ids, static_cast<float>(eps)); break;
    case 16: launch<16>(hidden, residual, norm_weight, router_weight, correction_bias, logits, topk_weights, topk_ids, static_cast<float>(eps)); break;
    default: TORCH_CHECK(false, "unsupported M");
  }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("run", &run, "cooperative post-attention norm/router/top-k");
}
