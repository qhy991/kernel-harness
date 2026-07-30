// Launch-floor + prologue attribution for the SM100 paged MQA logits decode leaf.
//
// The context sweep attributes ~3.7 us of the ~5.4 us (M16) stock leaf to a
// floor that survives when the pipeline body streams almost no KV.  These
// kernels reproduce the stock launch geometry exactly -- 148 CTAs x 384
// threads, __launch_bounds__(384, 1), PDL enabled, the stock 215.5 KiB dynamic
// shared-memory request -- and then add back one prologue element at a time:
//
//   level 0 : launch + CTA setup only          (smem size is a free parameter)
//   level 1 : + cudaGridDependencySynchronize()   (DeepGEMM launches PDL-on)
//   level 2 : + the 22 mbarrier inits and the init fence
//   level 3 : + TMEM allocate / deallocate around __syncthreads()
//   level 4 : + the five TMA descriptor prefetches
//
// Level 4 is the stock prologue with the whole pipeline body deleted, so
// (stock_leaf - level4) bounds what any identity inside the body could win and
// (level4 - level0) is prologue no bounded identity can remove.
//
// Level 0 additionally sweeps `dynamicSmemBytes`: at ~215 KiB only one CTA fits
// per SM, so if the launch floor were smem-driven, dropping KV pipeline stages
// (33 KB each) would be a bounded bit-exact lever.  A flat curve kills it.
//
// Diagnostics only.  Nothing here produces logits and nothing here is a
// candidate.

#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cutlass/arch/barrier.h>

#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>

namespace {

constexpr int kNumThreads = 384;
constexpr int kNumSpecializedThreads = 128;
constexpr int kNumMathThreads = 256;
constexpr int kNumMathWarpGroups = kNumMathThreads / 128;
constexpr int kSpecWarpStart = kNumMathWarpGroups * 4;
constexpr int kNumQStages = 3, kNumKVStages = 5, kNumTmemStages = 3;
// get_num_aligned_tmem_cols<BLOCK_Q * kNumHeads * kNumTmemStages>()
//   = get_num_aligned_tmem_cols<4 * 32 * 3 = 384>() = 512
constexpr int kNumTmemCols = 512;
// Stock MQALogitsSharedStorage<false, 32, 128, 4, 256, 3, 5, 3, float>.
constexpr int kStockSmemBytes = 220672;

using Barrier = cutlass::arch::ClusterTransactionBarrier;

// The stock layout puts its 22 barriers and the TMEM pointer slot at the end of
// the shared block; mirror that so the inits touch the same banks.
struct ProbeTail {
  Barrier full_q[kNumQStages];
  Barrier empty_q[kNumQStages];
  Barrier full_kv[kNumKVStages];
  Barrier empty_kv[kNumKVStages];
  Barrier full_tmem[kNumTmemStages];
  Barrier empty_tmem[kNumTmemStages];
  uint32_t tmem_ptr;
};

__device__ int g_sink;

template <int kLevel, int kTmemCols = kNumTmemCols>
__global__ __launch_bounds__(kNumThreads, 1) void infini_kernel_glm52_index_score_floor(
    const __grid_constant__ CUtensorMap map_q,
    const __grid_constant__ CUtensorMap map_sf_q,
    const __grid_constant__ CUtensorMap map_kv,
    const __grid_constant__ CUtensorMap map_sf_kv,
    const __grid_constant__ CUtensorMap map_weights) {
  extern __shared__ __align__(512) uint8_t smem[];
  auto& tail = *reinterpret_cast<ProbeTail*>(smem + kStockSmemBytes -
                                             sizeof(ProbeTail));
  const auto warp_idx = cutlass::canonical_warp_idx_sync();

  if constexpr (kLevel >= 4) {
    if (warp_idx == kSpecWarpStart) {
      cute::prefetch_tma_descriptor(&map_q);
      cute::prefetch_tma_descriptor(&map_sf_q);
      cute::prefetch_tma_descriptor(&map_weights);
      cute::prefetch_tma_descriptor(&map_kv);
      cute::prefetch_tma_descriptor(&map_sf_kv);
    }
  }

  if constexpr (kLevel >= 2) {
    if (warp_idx == kSpecWarpStart + 1 and cute::elect_one_sync()) {
#pragma unroll
      for (int i = 0; i < kNumQStages; ++i) {
        tail.full_q[i].init(1);
        tail.empty_q[i].init(kNumMathThreads + 32);
      }
#pragma unroll
      for (int i = 0; i < kNumKVStages; ++i) {
        tail.full_kv[i].init(1);
        tail.empty_kv[i].init(kNumMathThreads);
      }
#pragma unroll
      for (int i = 0; i < kNumTmemStages; ++i) {
        tail.full_tmem[i].init(1);
        tail.empty_tmem[i].init(128);
      }
      cutlass::arch::fence_barrier_init();
    }
    __syncwarp();
  }

  if constexpr (kLevel >= 3) {
    if (warp_idx == kSpecWarpStart + 2)
      cute::TMEM::Allocator1Sm().allocate(kTmemCols, &tail.tmem_ptr);
    __syncthreads();
  }

  if constexpr (kLevel >= 1) {
    cudaGridDependencySynchronize();
  }

  if constexpr (kLevel >= 3) {
    // Stock teardown, and only on the math warps: the stock kernel reaches
    // this NamedBarrier from the `warp_idx < kSpecWarpStart` branch, so it is
    // sized for exactly kNumMathThreads arrivals.  Letting all 384 threads
    // arrive at a 256-thread named barrier deadlocks.
    if (warp_idx < kSpecWarpStart) {
      cutlass::arch::NamedBarrier(kNumMathThreads, 0).sync();
      if (warp_idx == 0) cute::TMEM::Allocator1Sm().free(0, kTmemCols);
    }
  }

  if (blockIdx.x == 0xffffffffu) g_sink = smem[threadIdx.x];
}

CUtensorMap make_map(const torch::Tensor& t) {
  CUtensorMap map{};
  const auto rows = static_cast<uint64_t>(t.numel() / 128);
  uint64_t gmem_dim[2] = {128, rows};
  uint64_t gmem_stride[1] = {128};
  uint32_t smem_dim[2] = {128, 1};
  uint32_t smem_stride[2] = {1, 1};
  TORCH_CHECK(cuTensorMapEncodeTiled(
                  &map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, t.data_ptr(),
                  gmem_dim, gmem_stride, smem_dim, smem_stride,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                  CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
              "cuTensorMapEncodeTiled failed");
  return map;
}

template <int kLevel, int kTmemCols = kNumTmemCols>
void launch_level(const torch::Tensor& scratch, int64_t smem_bytes,
                  int64_t num_sms) {
  static int configured = -1;
  auto kernel = &infini_kernel_glm52_index_score_floor<kLevel, kTmemCols>;
  if (configured < smem_bytes) {
    TORCH_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel),
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(smem_bytes)) == cudaSuccess,
                "cannot request ", smem_bytes, " dynamic smem bytes");
    configured = static_cast<int>(smem_bytes);
  }
  const auto map = make_map(scratch);

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t config{};
  config.gridDim = dim3(static_cast<unsigned>(num_sms), 1, 1);
  config.blockDim = dim3(kNumThreads, 1, 1);
  config.dynamicSmemBytes = static_cast<size_t>(smem_bytes);
  config.stream = at::cuda::getCurrentCUDAStream();
  config.attrs = &attr;
  config.numAttrs = 1;

  const auto status =
      cudaLaunchKernelEx(&config, kernel, map, map, map, map, map);
  TORCH_CHECK(status == cudaSuccess, "launch failed: ",
              cudaGetErrorString(status));
}

void launch(int64_t level, const torch::Tensor& scratch, int64_t smem_bytes,
            int64_t num_sms) {
  switch (level) {
    case 0: return launch_level<0>(scratch, smem_bytes, num_sms);
    case 1: return launch_level<1>(scratch, smem_bytes, num_sms);
    case 2: return launch_level<2>(scratch, smem_bytes, num_sms);
    case 3: return launch_level<3>(scratch, smem_bytes, num_sms);
    case 4: return launch_level<4>(scratch, smem_bytes, num_sms);
    default: TORCH_CHECK(false, "unknown attribution level: ", level);
  }
}

// Does the +0.52 us TMEM allocate/deallocate cost scale with the number of
// columns?  The stock spec asks for 512 (BLOCK_Q * kNumHeads * kNumTmemStages
// = 384, rounded up); dropping to kNumTmemStages = 2 would ask for 256.  If the
// cost is flat, no TMEM-shrinking compile-spec identity can pay.
void launch_tmem(int64_t tmem_cols, const torch::Tensor& scratch,
                 int64_t num_sms) {
  switch (tmem_cols) {
    case 32:  return launch_level<3, 32>(scratch, kStockSmemBytes, num_sms);
    case 64:  return launch_level<3, 64>(scratch, kStockSmemBytes, num_sms);
    case 128: return launch_level<3, 128>(scratch, kStockSmemBytes, num_sms);
    case 256: return launch_level<3, 256>(scratch, kStockSmemBytes, num_sms);
    case 512: return launch_level<3, 512>(scratch, kStockSmemBytes, num_sms);
    default: TORCH_CHECK(false, "unsupported TMEM column count: ", tmem_cols);
  }
}

int max_dynamic_smem() {
  int value = 0;
  cudaDeviceGetAttribute(&value, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
  return value;
}

int stock_smem_bytes() { return kStockSmemBytes; }

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("launch", &launch, "launch one attribution level");
  m.def("max_dynamic_smem", &max_dynamic_smem, "opt-in smem cap");
  m.def("stock_smem_bytes", &stock_smem_bytes, "stock shared-storage bytes");
  m.def("launch_tmem", &launch_tmem, "level 3 with a chosen TMEM column count");
}
