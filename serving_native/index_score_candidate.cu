// GLM-5.2 decode index-score candidate: two bounded identities on the stock
// SM100 paged MQA logits kernel.
//
// The host path below is a faithful reimplementation of DeepGEMM's
// `attention::fp8_fp4_paged_mqa_logits` + `sm100_paged_mqa_logits` restricted
// to the frozen decode ABI (FP8, next_n = 1, 32 heads, head_dim 128, page 64,
// context 8192, FP32 weights and logits).  Same fused-KV reinterpretation, same
// TMA descriptors, same logits allocation, same launch geometry and PDL.
//
// Identity 1 -- kFixedStrides
//     `logits_stride` (8192) and `block_table_stride` (128) become compile-time
//     constants instead of kernel arguments.  This is the direct analogue of
//     the `compiled_dims="nk"` compile-spec that cleared o_proj / fused_qkv_a /
//     index_q_upproj: identical math, different generated addressing code.
//
// Identity 2 -- kFusedTmemLoad
//     One 32x TMEM load and one fence replace two 16x loads and two fences in
//     the epilogue (see index_score_fork_kernel.py for the exact diff).
//
// Both are bit-exact by construction; the contract verifies that, it does not
// assume it.  `kFixedStrides == false and kFusedTmemLoad == false` reproduces
// stock device code through this host path and exists as a control that
// separates "the identity did something" from "my host path differs".

#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include "infini_kernel_glm52_index_score_kernel.cuh"

namespace {

// ---------------------------------------------------------------- frozen ABI
constexpr uint32_t kNumHeads = 32;
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kPageKV = 64;
constexpr uint32_t kTokensPerRequest = 1;  // decode next_n
constexpr uint32_t kSplitKV = 256;
constexpr uint32_t kSplitsPerChunk = 16;
constexpr uint32_t kNumQStages = 3;
constexpr uint32_t kNumKVStages = 5;  // FP8 pipeline depth
constexpr uint32_t kBlockQ = 128 / kNumHeads;  // 4
constexpr uint32_t kNumSpecializedThreads = 128;
constexpr uint32_t kNumMathThreads = 256;
constexpr uint32_t kNumThreads = kNumSpecializedThreads + kNumMathThreads;
constexpr uint32_t kHeadDimWithSF = kHeadDim + sizeof(float);  // 132
// Compile-time constants asserted against the runtime values on every call.
constexpr uint32_t kLogitsStride = 8192;
constexpr uint32_t kBlockTableStride = 128;

using Scheduler = deep_gemm::sched::SM100PagedMQALogitsScheduler<
    kTokensPerRequest, /*kIsContextLens2D=*/true, /*kIsVarlen=*/false,
    kNumHeads, kSplitKV, kPageKV, kSplitsPerChunk>;

using Storage = deep_gemm::layout::MQALogitsSharedStorage<
    false, kNumHeads, kHeadDim, kBlockQ, kSplitKV, kNumQStages, kNumKVStages, 3,
    float>;

int align_up(int value, int factor) { return (value + factor - 1) / factor * factor; }

// ------------------------------------------------------------------- kernel
template <bool kFixedStrides, bool kFusedTmemLoad>
CUTLASS_GLOBAL __launch_bounds__(kNumThreads, 1) void infini_kernel_glm52_index_score_decode(
    const uint32_t num_q_tokens_total,
    const uint32_t logits_stride, const uint32_t block_table_stride,
    const uint32_t* context_lens, float* logits,
    const uint32_t* block_table, const uint32_t* indices,
    const uint32_t* schedule_meta,
    const __grid_constant__ CUtensorMap tensor_map_q,
    const __grid_constant__ CUtensorMap tensor_map_sf_q,
    const __grid_constant__ CUtensorMap tensor_map_kv,
    const __grid_constant__ CUtensorMap tensor_map_sf_kv,
    const __grid_constant__ CUtensorMap tensor_map_weights) {
  // IDENTITY 1: fold the two layout strides into the generated code.  Both
  // consumers are fully inlined, so a template constant here removes the
  // argument loads and the runtime multiplies from the addressing paths.
  uint32_t effective_logits_stride, effective_block_table_stride;
  if constexpr (kFixedStrides) {
    effective_logits_stride = kLogitsStride;
    effective_block_table_stride = kBlockTableStride;
  } else {
    effective_logits_stride = logits_stride;
    effective_block_table_stride = block_table_stride;
  }

  const auto make_scheduler = [&](const uint32_t& sm_idx, uint32_t*, uint32_t*) {
    return Scheduler(sm_idx, context_lens, schedule_meta, indices, block_table,
                     effective_block_table_stride, num_q_tokens_total);
  };

  // Paged uses `kNumSMs = 0`; the schedule metadata drives the grid stride.
  infini_kernel_glm52::infini_kernel_glm52_index_score_core_impl<
      /*kIsFP4=*/false, kNumHeads, kHeadDim, /*kIsCompressedLogits=*/false,
      kBlockQ, kSplitKV, kNumQStages, kNumKVStages, /*kNumSMs=*/0,
      kNumSpecializedThreads, kNumMathThreads, float, float,
      decltype(make_scheduler), kFusedTmemLoad>(
      effective_logits_stride, logits, tensor_map_q, tensor_map_sf_q,
      tensor_map_kv, tensor_map_sf_kv, tensor_map_weights, make_scheduler);
}

// --------------------------------------------------- vendored TMA descriptors
// Trimmed copies of DeepGEMM csrc/jit_kernels/impls/runtime_utils.hpp restricted
// to the two shapes and the two dtypes this ABI uses.
CUtensorMapDataType map_dtype(const at::ScalarType& dtype) {
  switch (dtype) {
    case torch::kFloat: return CU_TENSOR_MAP_DATA_TYPE_FLOAT32;
    case torch::kFloat8_e4m3fn: return CU_TENSOR_MAP_DATA_TYPE_UINT8;
    default: TORCH_CHECK(false, "unsupported TMA dtype");
  }
}

CUtensorMapSwizzle map_swizzle(int mode) {
  switch (mode) {
    case 0:
    case 16: return CU_TENSOR_MAP_SWIZZLE_NONE;
    case 32: return CU_TENSOR_MAP_SWIZZLE_32B;
    case 64: return CU_TENSOR_MAP_SWIZZLE_64B;
    case 128: return CU_TENSOR_MAP_SWIZZLE_128B;
    default: TORCH_CHECK(false, "unsupported swizzle mode: ", mode);
  }
}

CUtensorMap make_tma_2d_desc(const torch::Tensor& t, int gmem_inner, int gmem_outer,
                             int smem_inner, int smem_outer, int gmem_outer_stride,
                             int swizzle_mode) {
  const auto elem = static_cast<int>(t.element_size());
  if (swizzle_mode != 0) smem_inner = swizzle_mode / elem;
  CUtensorMap map;
  const cuuint64_t gdim[2] = {static_cast<cuuint64_t>(gmem_inner),
                              static_cast<cuuint64_t>(gmem_outer)};
  const cuuint32_t sdim[2] = {static_cast<cuuint32_t>(smem_inner),
                              static_cast<cuuint32_t>(smem_outer)};
  const cuuint64_t gstride[1] = {
      static_cast<cuuint64_t>(static_cast<int64_t>(gmem_outer_stride) * elem)};
  const cuuint32_t estride[2] = {1, 1};
  TORCH_CHECK(cuTensorMapEncodeTiled(
                  &map, map_dtype(t.scalar_type()), 2, t.data_ptr(), gdim,
                  gstride, sdim, estride, CU_TENSOR_MAP_INTERLEAVE_NONE,
                  map_swizzle(swizzle_mode), CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
              "2D cuTensorMapEncodeTiled failed");
  return map;
}

CUtensorMap make_tma_3d_desc(const torch::Tensor& t, int d0, int d1, int d2,
                             int s0, int s1, int s2, int stride0, int stride1,
                             int swizzle_mode) {
  const auto elem = static_cast<int>(t.element_size());
  if (swizzle_mode != 0) s0 = swizzle_mode / elem;
  CUtensorMap map;
  const cuuint64_t gdim[3] = {static_cast<cuuint64_t>(d0),
                              static_cast<cuuint64_t>(d1),
                              static_cast<cuuint64_t>(d2)};
  const cuuint32_t sdim[3] = {static_cast<cuuint32_t>(s0),
                              static_cast<cuuint32_t>(s1),
                              static_cast<cuuint32_t>(s2)};
  const cuuint64_t gstride[2] = {
      static_cast<cuuint64_t>(static_cast<int64_t>(stride0) * elem),
      static_cast<cuuint64_t>(static_cast<int64_t>(stride1) * elem)};
  const cuuint32_t estride[3] = {1, 1, 1};
  TORCH_CHECK(cuTensorMapEncodeTiled(
                  &map, map_dtype(t.scalar_type()), 3, t.data_ptr(), gdim,
                  gstride, sdim, estride, CU_TENSOR_MAP_INTERLEAVE_NONE,
                  map_swizzle(swizzle_mode), CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
              "3D cuTensorMapEncodeTiled failed");
  return map;
}

// --------------------------------------------------------------------- launch
template <bool kFixedStrides, bool kFusedTmemLoad>
void launch_variant(uint32_t num_q_tokens_total, uint32_t logits_stride,
                    uint32_t block_table_stride, const torch::Tensor& context_lens,
                    torch::Tensor& logits, const torch::Tensor& block_table,
                    const torch::Tensor& schedule_meta, const CUtensorMap& map_q,
                    const CUtensorMap& map_sf_q, const CUtensorMap& map_kv,
                    const CUtensorMap& map_sf_kv, const CUtensorMap& map_weights,
                    int num_sms) {
  static bool configured = false;
  auto kernel = &infini_kernel_glm52_index_score_decode<kFixedStrides, kFusedTmemLoad>;
  if (not configured) {
    TORCH_CHECK(
        cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel),
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(sizeof(Storage))) == cudaSuccess,
        "cannot request ", sizeof(Storage), " dynamic smem bytes");
    configured = true;
  }

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t config{};
  config.gridDim = dim3(static_cast<unsigned>(num_sms), 1, 1);
  config.blockDim = dim3(kNumThreads, 1, 1);
  config.dynamicSmemBytes = sizeof(Storage);
  config.stream = at::cuda::getCurrentCUDAStream();
  config.attrs = &attr;
  config.numAttrs = 1;

  const auto status = cudaLaunchKernelEx(
      &config, kernel, num_q_tokens_total, logits_stride, block_table_stride,
      reinterpret_cast<const uint32_t*>(context_lens.data_ptr<int>()),
      logits.data_ptr<float>(),
      reinterpret_cast<const uint32_t*>(block_table.data_ptr<int>()),
      static_cast<const uint32_t*>(nullptr),
      reinterpret_cast<const uint32_t*>(schedule_meta.data_ptr<int>()), map_q,
      map_sf_q, map_kv, map_sf_kv, map_weights);
  TORCH_CHECK(status == cudaSuccess, "candidate launch failed: ",
              cudaGetErrorString(status));
}

// Same signature and semantics as `deep_gemm.fp8_paged_mqa_logits` at the
// frozen decode ABI, with `clean_logits=False` and no varlen indices.
torch::Tensor paged_mqa_logits(const torch::Tensor& q,
                               const torch::Tensor& fused_kv_cache,
                               const torch::Tensor& weights,
                               const torch::Tensor& context_lens,
                               const torch::Tensor& block_table,
                               const torch::Tensor& schedule_meta,
                               int64_t max_context_len, bool fixed_strides,
                               bool fused_tmem_load) {
  // ---- fail closed on every frozen-ABI assumption -------------------------
  TORCH_CHECK(q.dim() == 4 and q.scalar_type() == torch::kFloat8_e4m3fn and
                  q.is_contiguous(),
              "q must be a contiguous FP8 [B, next_n, H, D] tensor");
  const auto batch_size = static_cast<uint32_t>(q.size(0));
  TORCH_CHECK(q.size(1) == kTokensPerRequest, "decode requires next_n == 1");
  TORCH_CHECK(q.size(2) == kNumHeads and q.size(3) == kHeadDim,
              "frozen ABI is 32 heads x head_dim 128");
  TORCH_CHECK(fused_kv_cache.dim() == 4 and
                  fused_kv_cache.scalar_type() == torch::kByte,
              "fused KV cache must be uint8 [pages, page_kv, 1, 132]");
  TORCH_CHECK(fused_kv_cache.size(1) == kPageKV and fused_kv_cache.size(2) == 1 and
                  fused_kv_cache.size(3) == kHeadDimWithSF,
              "frozen ABI is page 64 with 132-byte fused tokens");
  TORCH_CHECK(fused_kv_cache.stride(1) == kHeadDimWithSF and
                  fused_kv_cache.stride(3) == 1,
              "unexpected fused KV cache strides");
  TORCH_CHECK(weights.dim() == 2 and weights.scalar_type() == torch::kFloat and
                  weights.is_contiguous() and
                  weights.size(0) == static_cast<int64_t>(batch_size) and
                  weights.size(1) == kNumHeads,
              "weights must be contiguous FP32 [B, 32]");
  TORCH_CHECK(context_lens.dim() == 2 and context_lens.is_contiguous() and
                  context_lens.scalar_type() == torch::kInt and
                  context_lens.size(0) == static_cast<int64_t>(batch_size) and
                  context_lens.size(1) == kTokensPerRequest,
              "context_lens must be int32 [B, 1]");
  TORCH_CHECK(block_table.dim() == 2 and block_table.stride(1) == 1 and
                  block_table.scalar_type() == torch::kInt and
                  block_table.size(0) == static_cast<int64_t>(batch_size),
              "block_table must be int32 [B, pages]");
  TORCH_CHECK(schedule_meta.dim() == 2 and schedule_meta.size(1) == 2 and
                  schedule_meta.is_contiguous() and
                  schedule_meta.scalar_type() == torch::kInt,
              "schedule_meta must be a contiguous int32 [num_sms + 1, 2]");

  int num_sms = 0;
  cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount,
                         q.device().index());
  TORCH_CHECK(schedule_meta.size(0) == num_sms + 1,
              "schedule_meta must be sized for this device's SM count");

  const auto num_kv_blocks = static_cast<int>(fused_kv_cache.size(0));
  const auto kv_stride_bytes = static_cast<int>(fused_kv_cache.stride(0));
  TORCH_CHECK(kv_stride_bytes % static_cast<int>(sizeof(float)) == 0,
              "fused KV page stride must be 4-byte aligned");

  // Values plane then FP32 scale plane, exactly as DeepGEMM reinterprets them.
  auto kv_cache = torch::from_blob(
      fused_kv_cache.data_ptr(), {num_kv_blocks, (int)kPageKV, (int)kHeadDim},
      {kv_stride_bytes, (int)kHeadDim, 1},
      torch::TensorOptions().dtype(torch::kFloat8_e4m3fn).device(q.device()));
  auto kv_cache_sf = torch::from_blob(
      fused_kv_cache.data_ptr<uint8_t>() + kPageKV * kHeadDim,
      {num_kv_blocks, (int)kPageKV},
      {kv_stride_bytes / (int)sizeof(float), 1},
      torch::TensorOptions().dtype(torch::kFloat).device(q.device()));

  // Output allocation, byte-for-byte the DeepGEMM policy.
  const int stride_logits_alignment = 1024 / static_cast<int>(sizeof(float));
  const int aligned_max_context_len = align_up(
      align_up(static_cast<int>(max_context_len), kSplitKV), stride_logits_alignment);
  auto logits = torch::empty(
      {static_cast<int64_t>(batch_size) * kTokensPerRequest,
       aligned_max_context_len},
      q.options().dtype(torch::kFloat));
  auto logits_view = logits.slice(-1, 0, max_context_len);

  const auto block_table_stride = static_cast<uint32_t>(block_table.stride(0));
  if (fixed_strides) {
    TORCH_CHECK(aligned_max_context_len == static_cast<int>(kLogitsStride) and
                    block_table_stride == kBlockTableStride,
                "fixed-stride identity requires logits_stride == ", kLogitsStride,
                " and block_table_stride == ", kBlockTableStride, ", got ",
                aligned_max_context_len, " and ", block_table_stride);
  }

  const auto num_q_tokens = static_cast<int>(batch_size * kTokensPerRequest);
  const auto map_q = make_tma_2d_desc(
      q, kHeadDim, num_q_tokens * kNumHeads, kHeadDim, kBlockQ * kNumHeads,
      static_cast<int>(q.stride(2)), kHeadDim);
  const auto map_kv = make_tma_3d_desc(
      kv_cache, kHeadDim, kPageKV, num_kv_blocks, kHeadDim, kPageKV, 1,
      static_cast<int>(kv_cache.stride(1)), static_cast<int>(kv_cache.stride(0)),
      kHeadDim);
  const auto map_sf_kv = make_tma_2d_desc(
      kv_cache_sf, kPageKV, num_kv_blocks, kPageKV, 1,
      static_cast<int>(kv_cache_sf.stride(0)), 0);
  const auto map_weights = make_tma_2d_desc(
      weights, kNumHeads, num_q_tokens, kNumHeads, kBlockQ,
      static_cast<int>(weights.stride(0)), 0);
  const auto& map_sf_q = map_sf_kv;  // unused by FP8, mirrors stock

  const auto dispatch = [&](auto fixed, auto fused) {
    launch_variant<decltype(fixed)::value, decltype(fused)::value>(
        static_cast<uint32_t>(num_q_tokens),
        static_cast<uint32_t>(aligned_max_context_len), block_table_stride,
        context_lens, logits, block_table, schedule_meta, map_q, map_sf_q,
        map_kv, map_sf_kv, map_weights, num_sms);
  };
  if (fixed_strides and fused_tmem_load) {
    dispatch(std::true_type{}, std::true_type{});
  } else if (fixed_strides) {
    dispatch(std::true_type{}, std::false_type{});
  } else if (fused_tmem_load) {
    dispatch(std::false_type{}, std::true_type{});
  } else {
    dispatch(std::false_type{}, std::false_type{});
  }
  return logits_view;
}

int64_t smem_bytes() { return static_cast<int64_t>(sizeof(Storage)); }

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("paged_mqa_logits", &paged_mqa_logits,
        "GLM-5.2 decode index-score candidate (frozen ABI)");
  m.def("smem_bytes", &smem_bytes, "candidate shared-storage bytes");
}
