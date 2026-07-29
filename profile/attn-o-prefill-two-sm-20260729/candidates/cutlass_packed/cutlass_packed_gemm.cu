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

#ifndef TASK05_TILE_M
#error "TASK05_TILE_M must be defined"
#endif
#ifndef TASK05_TILE_N
#error "TASK05_TILE_N must be defined"
#endif
#ifndef TASK05_TRANSPOSE_EQUIVALENT
#error "TASK05_TRANSPOSE_EQUIVALENT must be defined"
#endif

namespace {

using namespace cute;

constexpr int kOriginalM = 4096;
constexpr int kOriginalN = 6144;
constexpr int kK = 16384;
constexpr bool kTransposeEquivalent = TASK05_TRANSPOSE_EQUIVALENT != 0;
constexpr int kProblemM = kTransposeEquivalent ? kOriginalN : kOriginalM;
constexpr int kProblemN = kTransposeEquivalent ? kOriginalM : kOriginalN;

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
using LayoutD = cute::conditional_t<
    kTransposeEquivalent,
    cutlass::layout::ColumnMajor,
    cutlass::layout::RowMajor>;
constexpr int AlignmentC = 16;
constexpr int AlignmentD = 8;

using MmaTileShape_MNK =
    Shape<Int<TASK05_TILE_M>, Int<TASK05_TILE_N>, _128>;
using ClusterShape_MNK = Shape<_2, _1, _1>;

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
        cutlass::epilogue::TmaWarpSpecialized2Sm>::CollectiveOp;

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
            static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
        cutlass::gemm::
            KernelTmaWarpSpecializedBlockwise2SmSm100>::CollectiveOp;

using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    Shape<int, int, int, int>,
    CollectiveMainloop,
    CollectiveEpilogue>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

using StrideA = typename GemmKernel::StrideA;
using StrideB = typename GemmKernel::StrideB;
using StrideC = typename GemmKernel::StrideC;
using StrideD = typename GemmKernel::StrideD;

static_assert(size(typename CollectiveMainloop::AtomThrShapeMNK{}) == 2);
static_assert(size<0>(ClusterShape_MNK{}) == 2);
static_assert(size<1>(ClusterShape_MNK{}) == 1);
static_assert(size<2>(ClusterShape_MNK{}) == 1);

void check_tensor_contract(
    at::Tensor const& a,
    at::Tensor const& a_scale,
    at::Tensor const& b,
    at::Tensor const& b_scale,
    at::Tensor const& out) {
  TORCH_CHECK(
      a.is_cuda() && a_scale.is_cuda() && b.is_cuda() &&
          b_scale.is_cuda() && out.is_cuda(),
      "Task-05 CUTLASS tensors must all be CUDA tensors");
  TORCH_CHECK(
      a.get_device() == a_scale.get_device() &&
          a.get_device() == b.get_device() &&
          a.get_device() == b_scale.get_device() &&
          a.get_device() == out.get_device(),
      "Task-05 CUTLASS tensors must share one device");
  TORCH_CHECK(
      a.scalar_type() == at::ScalarType::Float8_e4m3fn &&
          b.scalar_type() == at::ScalarType::Float8_e4m3fn,
      "Task-05 CUTLASS inputs must be FP8 E4M3FN");
  TORCH_CHECK(
      a_scale.scalar_type() == at::ScalarType::Int &&
          b_scale.scalar_type() == at::ScalarType::Int,
      "Task-05 CUTLASS scales must be packed int32");
  TORCH_CHECK(
      out.scalar_type() == at::ScalarType::BFloat16,
      "Task-05 CUTLASS output must be BF16");

  int64_t const a_rows = kTransposeEquivalent ? kOriginalN : kOriginalM;
  int64_t const b_rows = kTransposeEquivalent ? kOriginalM : kOriginalN;
  TORCH_CHECK(
      a.dim() == 2 && a.size(0) == a_rows && a.size(1) == kK &&
          a.stride(0) == kK && a.stride(1) == 1,
      "Task-05 CUTLASS A shape/stride mismatch");
  TORCH_CHECK(
      b.dim() == 2 && b.size(0) == b_rows && b.size(1) == kK &&
          b.stride(0) == kK && b.stride(1) == 1,
      "Task-05 CUTLASS B shape/stride mismatch");
  TORCH_CHECK(
      a_scale.dim() == 2 && a_scale.size(0) == a_rows &&
          a_scale.size(1) == kK / 512 && a_scale.stride(0) == 1 &&
          a_scale.stride(1) == a_rows,
      "Task-05 CUTLASS A-scale shape/stride mismatch");
  TORCH_CHECK(
      b_scale.dim() == 2 && b_scale.size(0) == b_rows &&
          b_scale.size(1) == kK / 512 && b_scale.stride(0) == 1 &&
          b_scale.stride(1) == b_rows,
      "Task-05 CUTLASS B-scale shape/stride mismatch");
  TORCH_CHECK(
      out.dim() == 2 && out.size(0) == kOriginalM &&
          out.size(1) == kOriginalN && out.stride(0) == kOriginalN &&
          out.stride(1) == 1,
      "Task-05 CUTLASS output shape/stride mismatch");
}

typename Gemm::Arguments make_arguments(
    at::Tensor const& a,
    at::Tensor const& a_scale,
    at::Tensor const& b,
    at::Tensor const& b_scale,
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
      reinterpret_cast<ElementA const*>(a.const_data_ptr());
  auto const* ptr_b =
      reinterpret_cast<ElementB const*>(b.const_data_ptr());
  auto const* ptr_sfa =
      reinterpret_cast<uint32_t const*>(a_scale.const_data_ptr<int32_t>());
  auto const* ptr_sfb =
      reinterpret_cast<uint32_t const*>(b_scale.const_data_ptr<int32_t>());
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
      "Task-05 CUTLASS ",
      operation,
      " failed with status ",
      static_cast<int>(status));
}

}  // namespace

void task05_cutlass_run(
    at::Tensor a,
    at::Tensor a_scale,
    at::Tensor b,
    at::Tensor b_scale,
    at::Tensor out) {
  check_tensor_contract(a, a_scale, b, b_scale, out);
  c10::cuda::CUDAGuard guard(a.device());
  cudaStream_t stream =
      c10::cuda::getCurrentCUDAStream(a.get_device()).stream();
  auto arguments = make_arguments(a, a_scale, b, b_scale, out);
  TORCH_CHECK(
      Gemm::get_workspace_size(arguments) == 0,
      "Task-05 CUTLASS CLC kernel unexpectedly requires workspace");
  check_status(Gemm::can_implement(arguments), "can_implement");
  Gemm gemm;
  check_status(gemm.initialize(arguments, nullptr, stream), "initialize");
  // Production reaches this bucket with PDL enabled; preserve that launch
  // dependency while remaining on the caller's current non-default stream.
  check_status(gemm.run(stream, nullptr, true), "launch");
}

std::vector<int64_t> task05_cutlass_inspect(
    at::Tensor a,
    at::Tensor a_scale,
    at::Tensor b,
    at::Tensor b_scale,
    at::Tensor out) {
  check_tensor_contract(a, a_scale, b, b_scale, out);
  c10::cuda::CUDAGuard guard(a.device());
  auto arguments = make_arguments(a, a_scale, b, b_scale, out);
  check_status(Gemm::can_implement(arguments), "can_implement");
  dim3 const grid = Gemm::get_grid_shape(arguments);
  dim3 const block = GemmKernel::get_block_shape();
  int const occupancy = Gemm::maximum_active_blocks();
  return {
      TASK05_TILE_M,
      TASK05_TILE_N,
      128,
      2,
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
      static_cast<int64_t>(size(typename CollectiveMainloop::AtomThrShapeMNK{})),
      static_cast<int64_t>(size<0>(typename CollectiveMainloop::CtaShape_MNK{})),
      static_cast<int64_t>(size<1>(typename CollectiveMainloop::CtaShape_MNK{})),
      static_cast<int64_t>(size<2>(typename CollectiveMainloop::CtaShape_MNK{})),
      kTransposeEquivalent ? 1 : 0,
  };
}
