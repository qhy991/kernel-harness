#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cuda_runtime_api.h>

#include <cstdint>
#include <type_traits>
#include <vector>

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

#ifndef TASK13_WEIGHT_FIRST
#error "TASK13_WEIGHT_FIRST must be defined"
#endif
#ifndef TASK13_TILE_M
#error "TASK13_TILE_M must be defined"
#endif
#ifndef TASK13_TILE_N
#error "TASK13_TILE_N must be defined"
#endif

namespace {

using namespace cute;

constexpr int kCallerM = 4096;
constexpr int kCallerN = 160;
constexpr int kK = 6144;
constexpr bool kWeightFirst = TASK13_WEIGHT_FIRST != 0;

// Two immutable layouts are intentionally supported by this one source:
//
//   weight-first:     D^T = W @ X^T, logical [160, 4096, 6144]
//   activation-first: D   = X @ W^T, logical [4096, 160, 6144]
//
// In both layouts the caller's original contiguous BF16 allocations are used
// directly.  The B operand's column-major view is the transpose implied by the
// caller's row-major [rows, K] storage; no timed transform or copy is hidden.
constexpr int kProblemM = kWeightFirst ? kCallerN : kCallerM;
constexpr int kProblemN = kWeightFirst ? kCallerM : kCallerN;

using ElementA = cutlass::bfloat16_t;
using ElementB = cutlass::bfloat16_t;
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
constexpr int AlignmentA = 8;
constexpr int AlignmentB = 8;

using ElementAccumulator = float;
using ElementCompute = float;
using ElementC = void;
using ElementD = cutlass::bfloat16_t;
using LayoutD = std::conditional_t<
    kWeightFirst,
    cutlass::layout::ColumnMajor,
    cutlass::layout::RowMajor>;
constexpr int AlignmentC = 0;
constexpr int AlignmentD = 8;

using MmaTileShape_MNK =
    Shape<Int<TASK13_TILE_M>, Int<TASK13_TILE_N>, _128>;
using ClusterShape_MNK = Shape<_1, _1, _1>;

using CollectiveEpilogue =
    typename cutlass::epilogue::collective::CollectiveBuilder<
        cutlass::arch::Sm100,
        cutlass::arch::OpClassTensorOp,
        MmaTileShape_MNK,
        ClusterShape_MNK,
        cutlass::epilogue::collective::EpilogueTileAuto,
        ElementAccumulator,
        ElementCompute,
        ElementC,
        LayoutD,
        AlignmentC,
        ElementD,
        LayoutD,
        AlignmentD,
        cutlass::epilogue::TmaWarpSpecialized1Sm>::CollectiveOp;

using CollectiveMainloop =
    typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm100,
        cutlass::arch::OpClassTensorOp,
        ElementA,
        LayoutA,
        AlignmentA,
        ElementB,
        LayoutB,
        AlignmentB,
        ElementAccumulator,
        MmaTileShape_MNK,
        ClusterShape_MNK,
        cutlass::gemm::collective::StageCountAutoCarveout<
            static_cast<int>(
                sizeof(typename CollectiveEpilogue::SharedStorage))>,
        cutlass::gemm::KernelTmaWarpSpecialized1SmSm100>::CollectiveOp;

// On SM100, the default scheduler resolves to
// PersistentTileSchedulerSm100, whose dynamic CLC response pipeline assigns
// successive work tiles to resident CTAs.  The compiled binary, not this
// source label, remains the topology authority.
using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    Shape<int, int, int, int>,
    CollectiveMainloop,
    CollectiveEpilogue,
    cutlass::gemm::PersistentScheduler>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

using StrideA = typename GemmKernel::StrideA;
using StrideB = typename GemmKernel::StrideB;
using StrideC = typename GemmKernel::StrideC;
using StrideD = typename GemmKernel::StrideD;

static_assert(size(typename CollectiveMainloop::AtomThrShapeMNK{}) == 1);
static_assert(size<0>(ClusterShape_MNK{}) == 1);
static_assert(size<1>(ClusterShape_MNK{}) == 1);
static_assert(size<2>(ClusterShape_MNK{}) == 1);
static_assert(GemmKernel::IsSchedDynamicPersistent);
static_assert(
    size<0>(typename CollectiveMainloop::CtaShape_MNK{}) ==
    TASK13_TILE_M);
static_assert(
    size<1>(typename CollectiveMainloop::CtaShape_MNK{}) ==
    TASK13_TILE_N);
static_assert(
    size<2>(typename CollectiveMainloop::CtaShape_MNK{}) == 128);

void check_tensor_contract(
    at::Tensor const& activation,
    at::Tensor const& weight,
    at::Tensor const& out) {
  TORCH_CHECK(
      activation.is_cuda() && weight.is_cuda() && out.is_cuda(),
      "Task-13 CUTLASS tensors must all be CUDA tensors");
  TORCH_CHECK(
      activation.get_device() == weight.get_device() &&
          activation.get_device() == out.get_device(),
      "Task-13 CUTLASS tensors must share one device");
  TORCH_CHECK(
      activation.scalar_type() == at::ScalarType::BFloat16 &&
          weight.scalar_type() == at::ScalarType::BFloat16 &&
          out.scalar_type() == at::ScalarType::BFloat16,
      "Task-13 CUTLASS operands and output must be BF16");
  TORCH_CHECK(
      activation.dim() == 2 && activation.size(0) == kCallerM &&
          activation.size(1) == kK && activation.stride(0) == kK &&
          activation.stride(1) == 1,
      "Task-13 CUTLASS activation shape or stride mismatch");
  TORCH_CHECK(
      weight.dim() == 2 && weight.size(0) == kCallerN &&
          weight.size(1) == kK && weight.stride(0) == kK &&
          weight.stride(1) == 1,
      "Task-13 CUTLASS weight shape or stride mismatch");
  TORCH_CHECK(
      out.dim() == 2 && out.size(0) == kCallerM &&
          out.size(1) == kCallerN && out.stride(0) == kCallerN &&
          out.stride(1) == 1,
      "Task-13 CUTLASS caller-owned output shape or stride mismatch");
}

typename Gemm::Arguments make_arguments(
    at::Tensor const& activation,
    at::Tensor const& weight,
    at::Tensor const& out) {
  StrideA stride_a = cutlass::make_cute_packed_stride(
      StrideA{}, make_shape(kProblemM, kK, 1));
  StrideB stride_b = cutlass::make_cute_packed_stride(
      StrideB{}, make_shape(kProblemN, kK, 1));
  StrideC stride_c = cutlass::make_cute_packed_stride(
      StrideC{}, make_shape(kProblemM, kProblemN, 1));
  StrideD stride_d = cutlass::make_cute_packed_stride(
      StrideD{}, make_shape(kProblemM, kProblemN, 1));

  auto const* ptr_a = reinterpret_cast<ElementA const*>(
      (kWeightFirst ? weight : activation)
          .const_data_ptr<at::BFloat16>());
  auto const* ptr_b = reinterpret_cast<ElementB const*>(
      (kWeightFirst ? activation : weight)
          .const_data_ptr<at::BFloat16>());
  auto* ptr_d =
      reinterpret_cast<ElementD*>(out.mutable_data_ptr<at::BFloat16>());

  typename Gemm::Arguments arguments{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {kProblemM, kProblemN, kK, 1},
      {
          ptr_a,
          stride_a,
          ptr_b,
          stride_b,
      },
      {
          {},
          nullptr,
          stride_c,
          ptr_d,
          stride_d,
      }};
  arguments.epilogue.thread.alpha = 1.0f;
  arguments.epilogue.thread.beta = 0.0f;
  return arguments;
}

void check_status(cutlass::Status status, char const* operation) {
  TORCH_CHECK(
      status == cutlass::Status::kSuccess,
      "Task-13 CUTLASS ",
      operation,
      " failed with status ",
      static_cast<int>(status));
}

}  // namespace

void task13_cutlass_run(
    at::Tensor activation,
    at::Tensor weight,
    at::Tensor out) {
  check_tensor_contract(activation, weight, out);
  c10::cuda::CUDAGuard guard(activation.device());
  cudaStream_t stream =
      c10::cuda::getCurrentCUDAStream(activation.get_device()).stream();
  auto arguments = make_arguments(activation, weight, out);
  TORCH_CHECK(
      Gemm::get_workspace_size(arguments) == 0,
      "Task-13 persistent CUTLASS kernel unexpectedly requires workspace");
  check_status(Gemm::can_implement(arguments), "can_implement");
  Gemm gemm;
  check_status(gemm.initialize(arguments, nullptr, stream), "initialize");
  check_status(gemm.run(stream, nullptr, true), "launch");
}

std::vector<int64_t> task13_cutlass_inspect(
    at::Tensor activation,
    at::Tensor weight,
    at::Tensor out) {
  check_tensor_contract(activation, weight, out);
  c10::cuda::CUDAGuard guard(activation.device());
  auto arguments = make_arguments(activation, weight, out);
  check_status(Gemm::can_implement(arguments), "can_implement");
  dim3 const grid = Gemm::get_grid_shape(arguments);
  dim3 const block = GemmKernel::get_block_shape();
  int const occupancy = Gemm::maximum_active_blocks();
  return {
      kCallerM,
      kCallerN,
      kK,
      static_cast<int64_t>(kWeightFirst),
      kProblemM,
      kProblemN,
      TASK13_TILE_M,
      TASK13_TILE_N,
      128,
      1,
      1,
      1,
      static_cast<int64_t>(grid.x),
      static_cast<int64_t>(grid.y),
      static_cast<int64_t>(grid.z),
      static_cast<int64_t>(block.x),
      static_cast<int64_t>(block.y),
      static_cast<int64_t>(block.z),
      static_cast<int64_t>(GemmKernel::SharedStorageSize),
      static_cast<int64_t>(CollectiveMainloop::DispatchPolicy::Stages),
      static_cast<int64_t>(Gemm::get_workspace_size(arguments)),
      static_cast<int64_t>(occupancy),
      static_cast<int64_t>(
          size(typename CollectiveMainloop::AtomThrShapeMNK{})),
      static_cast<int64_t>(GemmKernel::IsSchedDynamicPersistent),
  };
}
