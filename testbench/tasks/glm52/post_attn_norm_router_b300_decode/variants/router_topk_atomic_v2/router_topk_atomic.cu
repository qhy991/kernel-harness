// M=1 dsv3 router GEMM + sigmoid/correction/top-8 fusion.
//
// Each of 256 expert CTAs publishes one FP32 logit, executes __threadfence(),
// then increments a persistent completion counter. Because every launch adds
// exactly 256, the counter's low byte starts at zero for every launch. The CTA
// observing low-byte 255 is the last producer and consumes all logits. The
// 256-thread block retains stock top-k parallelism while only its first 128
// threads execute the exact dsv3 dot-product tree.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <cuda_bf16.h>

#include <cfloat>
#include <cstdint>

namespace {

constexpr int kHidden = 6144;
constexpr int kExperts = 256;
constexpr int kTopK = 8;
constexpr int kThreads = 256;
constexpr int kRouterThreads = 128;
constexpr int kVec = 8;
constexpr int kKIters = 6;
constexpr int kRouterWarps = 4;
constexpr int kGateWarps = 8;

__device__ __forceinline__ float bfly(float x, int mask) {
  float y;
  asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;"
               : "=f"(y)
               : "f"(x), "r"(mask));
  return y;
}

__global__ __launch_bounds__(kThreads) void router_topk_atomic_kernel(
    const __nv_bfloat16* hidden,
    const __nv_bfloat16* router_weight,
    const float* correction_bias,
    float* logits,
    float* topk_weights,
    int32_t* topk_ids,
    uint32_t* completion_counter) {
  asm volatile("griddepcontrol.wait;" ::: "memory");

  const int tid = threadIdx.x;
  const int expert = blockIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  __shared__ float scratch[512];
  __shared__ float warp_maxs[kGateWarps];
  __shared__ int warp_experts[kGateWarps];
  __shared__ int selected[kTopK];
  __shared__ int is_last;

  if (tid < kRouterThreads) {
    float acc = 0.0f;
    int k_base = tid * kVec;
#pragma unroll
    for (int ki = 0; ki < kKIters; ++ki, k_base += 1024) {
      const int4 av = *reinterpret_cast<const int4*>(hidden + k_base);
      const int4 wv = *reinterpret_cast<const int4*>(
          router_weight + static_cast<int64_t>(expert) * kHidden + k_base);
      const __nv_bfloat16* ab = reinterpret_cast<const __nv_bfloat16*>(&av);
      const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
#pragma unroll
      for (int j = 0; j < kVec; ++j) {
        acc = __fmaf_rn(__bfloat162float(ab[j]), __bfloat162float(wb[j]), acc);
      }
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) acc = acc + bfly(acc, mask);
    if (lane == 0) scratch[warp] = acc;
  }
  __syncthreads();
  if (tid == 0) {
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < kRouterWarps; ++w) total += scratch[w];
    logits[expert] = total;
    __threadfence();
    const uint32_t previous = atomicAdd(completion_counter, 1u);
    is_last = ((previous & 0xffu) == 0xffu);
  }
  __syncthreads();
  if (!is_last) return;

  __threadfence();
  float* biased_scores = scratch;
  float* original_scores = scratch + kExperts;
  // Triton tl.sigmoid lowers to an approximate exponential. __expf is both
  // closer to that path and much cheaper than libdevice expf on this tiny tail.
  const float score = 1.0f / (1.0f + __expf(-logits[tid]));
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
      if (other_value > max_value ||
          (other_value == max_value && other_expert < max_expert)) {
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
      max_value = lane < kGateWarps ? warp_maxs[lane] : -FLT_MAX;
      max_expert = lane < kGateWarps ? warp_experts[lane] : -1;
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_value = __shfl_down_sync(0xffffffffu, max_value, offset);
        const int other_expert = __shfl_down_sync(0xffffffffu, max_expert, offset);
        if (other_value > max_value ||
            (other_value == max_value && other_expert < max_expert)) {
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
      topk_weights[lane] = original_scores[selected[lane]] / routed_sum;
      topk_ids[lane] = selected[lane];
    }
  }
}

void run(
    at::Tensor hidden,
    at::Tensor router_weight,
    at::Tensor correction_bias,
    at::Tensor logits,
    at::Tensor topk_weights,
    at::Tensor topk_ids,
    at::Tensor completion_counter) {
  TORCH_CHECK(hidden.is_cuda() && hidden.is_contiguous(), "hidden must be contiguous CUDA");
  TORCH_CHECK(hidden.sizes() == at::IntArrayRef({1, kHidden}), "hidden must be [1,6144]");
  TORCH_CHECK(hidden.scalar_type() == at::kBFloat16, "hidden must be BF16");
  TORCH_CHECK(router_weight.sizes() == at::IntArrayRef({kExperts, kHidden}), "bad router weight");
  TORCH_CHECK(router_weight.scalar_type() == at::kBFloat16 && router_weight.is_contiguous(), "router weight must be contiguous BF16");
  TORCH_CHECK(correction_bias.numel() == kExperts && correction_bias.scalar_type() == at::kFloat, "bad correction bias");
  TORCH_CHECK(logits.sizes() == at::IntArrayRef({1, kExperts}) && logits.scalar_type() == at::kFloat, "bad logits");
  TORCH_CHECK(topk_weights.sizes() == at::IntArrayRef({1, kTopK}) && topk_weights.scalar_type() == at::kFloat, "bad topk weights");
  TORCH_CHECK(topk_ids.sizes() == at::IntArrayRef({1, kTopK}) && topk_ids.scalar_type() == at::kInt, "bad topk ids");
  TORCH_CHECK(completion_counter.numel() == 1 && completion_counter.scalar_type() == at::kInt, "bad counter");

  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = true;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(kExperts);
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = 0;
  config.stream = at::cuda::getCurrentCUDAStream();
  config.attrs = &attribute;
  config.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(
      &config,
      router_topk_atomic_kernel,
      reinterpret_cast<const __nv_bfloat16*>(hidden.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(router_weight.data_ptr()),
      correction_bias.data_ptr<float>(),
      logits.data_ptr<float>(),
      topk_weights.data_ptr<float>(),
      topk_ids.data_ptr<int32_t>(),
      reinterpret_cast<uint32_t*>(completion_counter.data_ptr<int32_t>())));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("run", &run, "M=1 router GEMM + top-k with last-CTA completion");
}
