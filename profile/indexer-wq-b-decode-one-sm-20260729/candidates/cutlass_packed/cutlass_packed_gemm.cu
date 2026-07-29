#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cuda_runtime_api.h>

#include <cstdint>
#include <vector>

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/detail/blockwise_scale_layout.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

#ifndef TASK10_BUCKET_M
#error "TASK10_BUCKET_M must be defined"
#endif
#ifndef TASK10_TILE_M
#error "TASK10_TILE_M must be defined"
#endif
#ifndef TASK10_TILE_N
#error "TASK10_TILE_N must be defined"
#endif

namespace {

using namespace cute;

constexpr int kCallerM = TASK10_BUCKET_M;
constexpr int kCallerN = 4096;
constexpr int kK = 2048;
// D^T = W @ X^T.  CUTLASS sees [4096, M, 2048], while its
// column-major D aliases the caller's row-major BF16 [M, 4096] storage.
constexpr int kProblemM = kCallerN;
constexpr int kProblemN = kCallerM;

using ElementA = cutlass::float_e4m3_t;
using ElementB = cutlass::float_e4m3_t;
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
constexpr int AlignmentA = 16;
constexpr int AlignmentB = 16;

using ElementAccumulator = float;
using ElementCompute = float;
using ElementC = void;
using ElementD = cutlass::bfloat16_t;
using LayoutD = cutlass::layout::ColumnMajor;
constexpr int AlignmentC = 16;
constexpr int AlignmentD = 8;

using MmaTileShape_MNK =
    Shape<Int<TASK10_TILE_M>, Int<TASK10_TILE_N>, _128>;
using ClusterShape_MNK = Shape<_1, _1, _1>;

// SGLang expands the N128 weight scale to every output row.  Both packed
// scale tensors therefore have a real row for every logical M/N coordinate,
// with four int32 words covering sixteen K128 groups.  The candidate-local
// collective patch extracts one exponent byte per K tile inside this CTA.
using ScaleConfig =
    cutlass::detail::Sm100BlockwiseScaleConfig<1, 1, 128>;
using LayoutSFA = decltype(ScaleConfig::deduce_layoutSFA());
using LayoutSFB = decltype(ScaleConfig::deduce_layoutSFB());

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
        cute::tuple<LayoutA, LayoutSFA>,
        AlignmentA,
        ElementB,
        cute::tuple<LayoutB, LayoutSFB>,
        AlignmentB,
        ElementAccumulator,
        MmaTileShape_MNK,
        ClusterShape_MNK,
        cutlass::gemm::collective::StageCountAutoCarveout<
            static_cast<int>(
                sizeof(typename CollectiveEpilogue::SharedStorage))>,
        cutlass::gemm::
            KernelTmaWarpSpecializedBlockwise1SmSm100>::CollectiveOp;

using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    Shape<int, int, int, int>,
    CollectiveMainloop,
    CollectiveEpilogue>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

using StrideA = typename GemmKernel::StrideA;
using StrideB = typename GemmKernel::StrideB;
using StrideC = typename GemmKernel::StrideC;
using StrideD = typename GemmKernel::StrideD;

static_assert(size(typename CollectiveMainloop::AtomThrShapeMNK{}) == 1);
static_assert(size<0>(ClusterShape_MNK{}) == 1);
static_assert(size<1>(ClusterShape_MNK{}) == 1);
static_assert(size<2>(ClusterShape_MNK{}) == 1);
static_assert(size<0>(typename CollectiveMainloop::CtaShape_MNK{}) ==
              TASK10_TILE_M);
static_assert(size<1>(typename CollectiveMainloop::CtaShape_MNK{}) ==
              TASK10_TILE_N);
static_assert(size<2>(typename CollectiveMainloop::CtaShape_MNK{}) == 128);

void check_tensor_contract(
    at::Tensor const& weight,
    at::Tensor const& weight_scale,
    at::Tensor const& activation,
    at::Tensor const& activation_scale,
    at::Tensor const& out) {
  TORCH_CHECK(
      weight.is_cuda() && weight_scale.is_cuda() &&
          activation.is_cuda() && activation_scale.is_cuda() &&
          out.is_cuda(),
      "Task-10 CUTLASS tensors must all be CUDA tensors");
  TORCH_CHECK(
      weight.get_device() == weight_scale.get_device() &&
          weight.get_device() == activation.get_device() &&
          weight.get_device() == activation_scale.get_device() &&
          weight.get_device() == out.get_device(),
      "Task-10 CUTLASS tensors must share one device");
  TORCH_CHECK(
      weight.scalar_type() == at::ScalarType::Float8_e4m3fn &&
          activation.scalar_type() == at::ScalarType::Float8_e4m3fn,
      "Task-10 CUTLASS operands must be FP8 E4M3FN");
  TORCH_CHECK(
      weight_scale.scalar_type() == at::ScalarType::Int &&
          activation_scale.scalar_type() == at::ScalarType::Int,
      "Task-10 CUTLASS scales must be packed int32 UE8M0");
  TORCH_CHECK(
      out.scalar_type() == at::ScalarType::BFloat16,
      "Task-10 CUTLASS output must be BF16");

  TORCH_CHECK(
      weight.dim() == 2 && weight.size(0) == kCallerN &&
          weight.size(1) == kK && weight.stride(0) == kK &&
          weight.stride(1) == 1,
      "Task-10 CUTLASS weight shape or stride mismatch");
  TORCH_CHECK(
      activation.dim() == 2 && activation.size(0) == kCallerM &&
          activation.size(1) == kK && activation.stride(0) == kK &&
          activation.stride(1) == 1,
      "Task-10 CUTLASS activation shape or stride mismatch");
  TORCH_CHECK(
      weight_scale.dim() == 2 &&
          weight_scale.size(0) == kCallerN &&
          weight_scale.size(1) == kK / 512 &&
          weight_scale.stride(0) == 1 &&
          weight_scale.stride(1) == kCallerN,
      "Task-10 CUTLASS weight-scale shape or stride mismatch");
  TORCH_CHECK(
      activation_scale.dim() == 2 &&
          activation_scale.size(0) == kCallerM &&
          activation_scale.size(1) == kK / 512 &&
          activation_scale.stride(0) == 1 &&
          activation_scale.stride(1) == kCallerM,
      "Task-10 CUTLASS activation-scale shape or stride mismatch");
  TORCH_CHECK(
      out.dim() == 2 && out.size(0) == kCallerM &&
          out.size(1) == kCallerN && out.stride(0) == kCallerN &&
          out.stride(1) == 1,
      "Task-10 CUTLASS caller-owned output shape or stride mismatch");
}

typename Gemm::Arguments make_arguments(
    at::Tensor const& weight,
    at::Tensor const& weight_scale,
    at::Tensor const& activation,
    at::Tensor const& activation_scale,
    at::Tensor const& out) {
  StrideA stride_a = cutlass::make_cute_packed_stride(
      StrideA{}, make_shape(kProblemM, kK, 1));
  StrideB stride_b = cutlass::make_cute_packed_stride(
      StrideB{}, make_shape(kProblemN, kK, 1));
  StrideC stride_c = cutlass::make_cute_packed_stride(
      StrideC{}, make_shape(kProblemM, kProblemN, 1));
  StrideD stride_d = cutlass::make_cute_packed_stride(
      StrideD{}, make_shape(kProblemM, kProblemN, 1));
  LayoutSFA layout_sfa = ScaleConfig::tile_atom_to_shape_SFA(
      make_shape(kProblemM, kProblemN, kK, 1));
  LayoutSFB layout_sfb = ScaleConfig::tile_atom_to_shape_SFB(
      make_shape(kProblemM, kProblemN, kK, 1));

  auto const* ptr_a =
      reinterpret_cast<ElementA const*>(weight.const_data_ptr());
  auto const* ptr_b =
      reinterpret_cast<ElementB const*>(activation.const_data_ptr());
  auto const* ptr_sfa = reinterpret_cast<uint32_t const*>(
      weight_scale.const_data_ptr<int32_t>());
  auto const* ptr_sfb = reinterpret_cast<uint32_t const*>(
      activation_scale.const_data_ptr<int32_t>());
  auto* ptr_d = reinterpret_cast<ElementD*>(out.mutable_data_ptr());

  typename Gemm::Arguments arguments{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {kProblemM, kProblemN, kK, 1},
      {
          ptr_a,
          stride_a,
          ptr_b,
          stride_b,
          ptr_sfa,
          layout_sfa,
          ptr_sfb,
          layout_sfb,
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
      "Task-10 CUTLASS ",
      operation,
      " failed with status ",
      static_cast<int>(status));
}

}  // namespace

void task10_cutlass_run(
    at::Tensor weight,
    at::Tensor weight_scale,
    at::Tensor activation,
    at::Tensor activation_scale,
    at::Tensor out) {
  check_tensor_contract(
      weight, weight_scale, activation, activation_scale, out);
  c10::cuda::CUDAGuard guard(weight.device());
  cudaStream_t stream =
      c10::cuda::getCurrentCUDAStream(weight.get_device()).stream();
  auto arguments = make_arguments(
      weight, weight_scale, activation, activation_scale, out);
  TORCH_CHECK(
      Gemm::get_workspace_size(arguments) == 0,
      "Task-10 one-SM CUTLASS kernel unexpectedly requires workspace");
  check_status(Gemm::can_implement(arguments), "can_implement");
  Gemm gemm;
  check_status(gemm.initialize(arguments, nullptr, stream), "initialize");
  check_status(gemm.run(stream, nullptr, true), "launch");
}

std::vector<int64_t> task10_cutlass_inspect(
    at::Tensor weight,
    at::Tensor weight_scale,
    at::Tensor activation,
    at::Tensor activation_scale,
    at::Tensor out) {
  check_tensor_contract(
      weight, weight_scale, activation, activation_scale, out);
  c10::cuda::CUDAGuard guard(weight.device());
  auto arguments = make_arguments(
      weight, weight_scale, activation, activation_scale, out);
  check_status(Gemm::can_implement(arguments), "can_implement");
  dim3 const grid = Gemm::get_grid_shape(arguments);
  dim3 const block = GemmKernel::get_block_shape();
  int const occupancy = Gemm::maximum_active_blocks();
  return {
      kCallerM,
      TASK10_TILE_M,
      TASK10_TILE_N,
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
      static_cast<int64_t>(
          size<0>(typename CollectiveMainloop::CtaShape_MNK{})),
      static_cast<int64_t>(
          size<1>(typename CollectiveMainloop::CtaShape_MNK{})),
      static_cast<int64_t>(
          size<2>(typename CollectiveMainloop::CtaShape_MNK{})),
      kProblemM,
      kProblemN,
      kK,
  };
}
