// Task 04 B1: CUTLASS 4.2.1 SM100 two-SM block-scaled GEMM consuming the
// production packed-int32 UE8M0 K128 scale ABI directly.
//
// Physical production problem:
//   C[4096,16384] = X[4096,2048] * W[16384,2048]^T
//
// Retained bounded portfolio:
//   direct:    per-CTA 128x128x128, cluster 2x1x1
//   direct:    per-CTA 128x256x128, cluster 2x1x1
//   transpose: per-CTA 128x128x128, cluster 2x1x1
//
// The transpose-equivalent launch computes C^T = W * X^T and represents its
// column-major logical output directly in the row-major physical C storage.
// No input/output transpose, scale expansion, helper kernel, workspace, or
// output copy is used. The native CUTLASS collective retains CLC/persistent
// scheduling, two-SM TMA A/B loads, TMEM, UTCCP, and 2CTA tcgen05 MMA. Only
// the scale producer is replaced: one packed K128 exponent byte is repeated
// into the four native K32 shared-scale slots by the mainloop load warp.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "cute/tensor.hpp"
#include "cutlass/bfloat16.h"
#include "cutlass/cutlass.h"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/layout/matrix.h"
#include "cutlass/numeric_types.h"
#include "cutlass/util/packed_stride.hpp"
#include "cutlass/version.h"

namespace task04 {

using namespace cute;

constexpr int kPhysicalM = 4096;
constexpr int kPhysicalN = 16384;
constexpr int kPhysicalK = 2048;
constexpr int kPackedWordsK = kPhysicalK / 128 / 4;
constexpr uint8_t kNeutralUe8m0 = 0x7f;

static_assert(CUTLASS_MAJOR == 4 && CUTLASS_MINOR == 2 && CUTLASS_PATCH == 1);
static_assert(kPackedWordsK == 4);

template <
    class NativeCollective,
    int LogicalM,
    int LogicalN,
    int LogicalK>
struct PackedK128Collective : NativeCollective {
  using Base = NativeCollective;
  using BaseArguments = typename Base::Arguments;
  using BaseParams = typename Base::Params;
  using ClusterShape = typename Base::DispatchPolicy::ClusterShape;
  using MainloopPipeline = typename Base::MainloopPipeline;
  using MainloopPipelineState = typename Base::MainloopPipelineState;
  using TensorStorage = typename Base::TensorStorage;
  using TiledMma = typename Base::TiledMma;

  static constexpr int kPeerCtas =
      cute::size(typename TiledMma::AtomThrID{});
  static constexpr int kCtaM =
      cute::size<0>(typename Base::CtaShape_MNK{});
  static constexpr int kTileM = kPeerCtas * kCtaM;
  static constexpr int kTileN =
      cute::size<1>(typename Base::CtaShape_MNK{});
  static constexpr int kK32PerTile =
      cute::size<2>(typename Base::TileShape{}) / 32;
  static constexpr int kSfaStageBytes =
      cute::cosize(cute::take<0, 3>(typename Base::SmemLayoutSFA{}));
  static constexpr int kSfbStageBytes =
      cute::cosize(cute::take<0, 3>(typename Base::SmemLayoutSFB{}));

  static_assert(kPeerCtas == 2);
  static_assert(kCtaM == 128);
  static_assert(kTileM == 256);
  static_assert(kTileN == 128 || kTileN == 256);
  static_assert(kK32PerTile == 4);
  static_assert(kSfaStageBytes == 512);
  static_assert(kSfbStageBytes == kTileN * 4);
  static_assert(LogicalK == kPhysicalK);
  static_assert(LogicalM % kTileM == 0);
  static_assert(LogicalN % kTileN == 0);

  // Scale bytes are produced by the load warp, so only A/B TMA bytes
  // participate in the native pipeline barrier transaction accounting.
  static constexpr uint32_t TmaTransactionBytes =
      Base::ABTmaTransactionBytes;

  struct Arguments : BaseArguments {
    int64_t packed_sfa_ld{0};
    int64_t packed_sfb_ld{0};

    Arguments() = default;
    Arguments(
        BaseArguments const& native,
        int64_t packed_sfa_ld_,
        int64_t packed_sfb_ld_)
        : BaseArguments(native),
          packed_sfa_ld(packed_sfa_ld_),
          packed_sfb_ld(packed_sfb_ld_) {}
  };

  struct Params : BaseParams {
    uint32_t const* packed_sfa{nullptr};
    uint32_t const* packed_sfb{nullptr};
    int64_t packed_sfa_ld{0};
    int64_t packed_sfb_ld{0};

    Params() = default;
    Params(
        BaseParams const& native,
        uint32_t const* packed_sfa_,
        uint32_t const* packed_sfb_,
        int64_t packed_sfa_ld_,
        int64_t packed_sfb_ld_)
        : BaseParams(native),
          packed_sfa(packed_sfa_),
          packed_sfb(packed_sfb_),
          packed_sfa_ld(packed_sfa_ld_),
          packed_sfb_ld(packed_sfb_ld_) {}
  };

  CUTLASS_DEVICE
  PackedK128Collective(
      Params const& params,
      ClusterShape cluster_shape,
      uint32_t block_rank_in_cluster)
      : Base(
            static_cast<BaseParams const&>(params),
            cluster_shape,
            block_rank_in_cluster),
        packed_sfa_(params.packed_sfa),
        packed_sfb_(params.packed_sfb),
        packed_sfa_ld_(params.packed_sfa_ld),
        packed_sfb_ld_(params.packed_sfb_ld) {}

  template <class ProblemShape>
  static Params to_underlying_arguments(
      ProblemShape const& problem_shape,
      Arguments const& args,
      void* workspace,
      cutlass::KernelHardwareInfo const& hw_info =
          cutlass::KernelHardwareInfo{}) {
    auto native = Base::to_underlying_arguments(
        problem_shape,
        static_cast<BaseArguments const&>(args),
        workspace,
        hw_info);
    return Params{
        native,
        reinterpret_cast<uint32_t const*>(args.ptr_SFA),
        reinterpret_cast<uint32_t const*>(args.ptr_SFB),
        args.packed_sfa_ld,
        args.packed_sfb_ld};
  }

  template <class ProblemShape>
  static bool can_implement(
      ProblemShape const& problem_shape,
      Arguments const& args) {
    auto shape = cute::append<4>(problem_shape, 1);
    auto [m, n, k, l] = shape;
    return int(m) == LogicalM && int(n) == LogicalN &&
           int(k) == LogicalK && int(l) == 1 &&
           args.packed_sfa_ld == LogicalM &&
           args.packed_sfb_ld == LogicalN &&
           Base::can_implement(
               problem_shape,
               static_cast<BaseArguments const&>(args));
  }

  CUTLASS_DEVICE void prefetch_tma_descriptors() {
    cute::prefetch_tma_descriptor(
        this->observed_tma_load_a_->get_tma_descriptor());
    cute::prefetch_tma_descriptor(
        this->observed_tma_load_b_->get_tma_descriptor());
  }

  template <class NativeLoadParams>
  struct PackedLoadParams {
    using KTiles =
        decltype(std::declval<NativeLoadParams const&>().k_tiles);
    NativeLoadParams native;
    KTiles k_tiles;
    uint8_t* smem_sfa;
    uint8_t* smem_sfb;
  };

  template <class ProblemShapeMNKL>
  CUTLASS_DEVICE auto load_init(
      ProblemShapeMNKL const& problem_shape_mnkl,
      TensorStorage& shared_tensors) const {
    auto native = Base::load_init(problem_shape_mnkl, shared_tensors);
    using NativeLoadParams = decltype(native);
    return PackedLoadParams<NativeLoadParams>{
        native,
        native.k_tiles,
        reinterpret_cast<uint8_t*>(shared_tensors.smem_SFA.begin()),
        reinterpret_cast<uint8_t*>(shared_tensors.smem_SFB.begin())};
  }

  template <class LoadParams, class TileCoordMNKL, class KTileIterator>
  CUTLASS_DEVICE auto load(
      MainloopPipeline mainloop_pipeline,
      MainloopPipelineState mainloop_pipe_producer_state,
      LoadParams const& packed_inputs,
      TileCoordMNKL const& cta_coord_mnkl,
      KTileIterator k_tile_iter,
      int k_tile_count) {
    auto const& load_inputs = packed_inputs.native;
    auto [
        unused_k_tiles,
        tAgA_mkl,
        tBgB_nkl,
        unused_tAsA,
        unused_tBsB,
        unused_tAgSFA_mkl,
        unused_tBgSFB_nkl,
        tAsSFA,
        tBsSFB,
        mcast_mask_a,
        mcast_mask_b,
        unused_mcast_mask_sfa,
        unused_mcast_mask_sfb] = load_inputs;

    auto tAgA = tAgA_mkl(
        _,
        get<0>(cta_coord_mnkl) /
            size(typename TiledMma::AtomThrID{}),
        _,
        get<3>(cta_coord_mnkl));
    auto tBgB = tBgB_nkl(
        _,
        get<1>(cta_coord_mnkl),
        _,
        get<3>(cta_coord_mnkl));
    auto tAsA = unused_tAsA;
    auto tBsB = unused_tBsB;
    auto barrier_token =
        mainloop_pipeline.producer_try_acquire(
            mainloop_pipe_producer_state);

    CUTLASS_PRAGMA_NO_UNROLL
    while (k_tile_count > 0) {
      mainloop_pipeline.producer_acquire(
          mainloop_pipe_producer_state,
          barrier_token);
      using BarrierType =
          typename MainloopPipeline::ProducerBarrierType;
      BarrierType* tma_barrier =
          mainloop_pipeline.producer_get_barrier(
              mainloop_pipe_producer_state);

      int write_stage = mainloop_pipe_producer_state.index();
      ++mainloop_pipe_producer_state;
      barrier_token =
          mainloop_pipeline.producer_try_acquire(
              mainloop_pipe_producer_state);

      int const k_tile = int(*k_tile_iter);
      fill_scale_stage(
          packed_inputs.smem_sfa,
          packed_inputs.smem_sfb,
          write_stage,
          k_tile,
          cta_coord_mnkl);

      if (cute::elect_one_sync()) {
        copy(
            this->observed_tma_load_a_->with(
                *tma_barrier,
                mcast_mask_a),
            tAgA(_, *k_tile_iter),
            tAsA(_, write_stage));
        copy(
            this->observed_tma_load_b_->with(
                *tma_barrier,
                mcast_mask_b),
            tBgB(_, *k_tile_iter),
            tBsB(_, write_stage));
      }

      --k_tile_count;
      ++k_tile_iter;
    }
    return cute::make_tuple(
        mainloop_pipe_producer_state,
        k_tile_iter);
  }

 private:
  template <class TileCoordMNKL>
  CUTLASS_DEVICE void fill_scale_stage(
      uint8_t* smem_sfa,
      uint8_t* smem_sfb,
      int write_stage,
      int k_tile,
      TileCoordMNKL const& cta_coord_mnkl) const {
    int const lane = int(threadIdx.x) & 31;
    int const peer = int(this->block_rank_in_cluster_) & 1;
    int const tile_m =
        int(get<0>(cta_coord_mnkl)) / kPeerCtas;
    int const tile_n = int(get<1>(cta_coord_mnkl));
    int const packed_word = k_tile >> 2;
    int const packed_shift = (k_tile & 3) * 8;

    uint8_t* sfa_stage =
        smem_sfa + write_stage * kSfaStageBytes;
    uint8_t* sfb_stage =
        smem_sfb + write_stage * kSfbStageBytes;

    for (int row = lane; row < kCtaM; row += 32) {
      int const global_row =
          tile_m * kTileM + peer * kCtaM + row;
      uint8_t exponent = kNeutralUe8m0;
      if (global_row < LogicalM) {
        uint32_t word =
            packed_sfa_[packed_word * packed_sfa_ld_ + global_row];
        exponent = uint8_t(word >> packed_shift);
      }
      int const offset =
          16 * (row & 31) + 4 * ((row >> 5) & 3);
#pragma unroll
      for (int q = 0; q < kK32PerTile; ++q) {
        sfa_stage[offset + q] = exponent;
      }
    }

    for (int row = lane; row < kTileN; row += 32) {
      int const global_row = tile_n * kTileN + row;
      uint8_t exponent = kNeutralUe8m0;
      if (global_row < LogicalN) {
        uint32_t word =
            packed_sfb_[packed_word * packed_sfb_ld_ + global_row];
        exponent = uint8_t(word >> packed_shift);
      }
      int const block = row >> 7;
      int const in_block = row & 127;
      int const offset =
          block * 512 +
          16 * (in_block & 31) +
          4 * ((in_block >> 5) & 3);
#pragma unroll
      for (int q = 0; q < kK32PerTile; ++q) {
        sfb_stage[offset + q] = exponent;
      }
    }

    __syncwarp();
    cutlass::arch::fence_view_async_shared();
  }

  uint32_t const* packed_sfa_{nullptr};
  uint32_t const* packed_sfb_{nullptr};
  int64_t packed_sfa_ld_{0};
  int64_t packed_sfb_ld_{0};
};

template <int TileN, bool TransposeEquivalent>
struct KernelConfig {
  static_assert(TileN == 128 || (!TransposeEquivalent && TileN == 256));

  static constexpr int LogicalM =
      TransposeEquivalent ? kPhysicalN : kPhysicalM;
  static constexpr int LogicalN =
      TransposeEquivalent ? kPhysicalM : kPhysicalN;
  static constexpr int LogicalK = kPhysicalK;

  using ArchTag = cutlass::arch::Sm100;
  using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;
  using ElementA =
      cutlass::mx_float8_t<cutlass::float_e4m3_t>;
  using ElementB =
      cutlass::mx_float8_t<cutlass::float_e4m3_t>;
  using ElementAccumulator = float;
  using ElementCompute = float;
  using ElementC = void;
  using ElementD = cutlass::bfloat16_t;
  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::ColumnMajor;
  using LayoutD = std::conditional_t<
      TransposeEquivalent,
      cutlass::layout::ColumnMajor,
      cutlass::layout::RowMajor>;
  using LayoutC = LayoutD;
  static constexpr int AlignmentA = 16;
  static constexpr int AlignmentB = 16;
  static constexpr int AlignmentC = 16;
  static constexpr int AlignmentD = 16;

  using TileShape = cute::Shape<
      cute::_256,
      cute::Int<TileN>,
      cute::_128>;
  using ClusterShape = cute::Shape<
      cute::_2,
      cute::_1,
      cute::_1>;

  using CollectiveEpilogue =
      typename cutlass::epilogue::collective::CollectiveBuilder<
          ArchTag,
          OperatorClass,
          TileShape,
          ClusterShape,
          cutlass::epilogue::collective::EpilogueTileAuto,
          ElementAccumulator,
          ElementCompute,
          ElementC,
          LayoutC,
          AlignmentC,
          ElementD,
          LayoutD,
          AlignmentD,
          cutlass::epilogue::TmaWarpSpecialized2Sm>::CollectiveOp;

  using NativeMainloop =
      typename cutlass::gemm::collective::CollectiveBuilder<
          ArchTag,
          OperatorClass,
          ElementA,
          LayoutA,
          AlignmentA,
          ElementB,
          LayoutB,
          AlignmentB,
          ElementAccumulator,
          TileShape,
          ClusterShape,
          cutlass::gemm::collective::StageCountAutoCarveout<
              static_cast<int>(
                  sizeof(typename CollectiveEpilogue::SharedStorage))>,
          cutlass::gemm::KernelTmaWarpSpecialized2SmMxf8f6f4Sm100>::
          CollectiveOp;

  using CollectiveMainloop = PackedK128Collective<
      NativeMainloop,
      LogicalM,
      LogicalN,
      LogicalK>;
  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
      cute::Shape<int, int, int, int>,
      CollectiveMainloop,
      CollectiveEpilogue,
      void>;
  using Gemm =
      cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

inline void check_cuda(
    cudaError_t error,
    char const* operation) {
  TORCH_CHECK(
      error == cudaSuccess,
      operation,
      ": ",
      cudaGetErrorString(error));
}

inline void check_status(
    cutlass::Status status,
    char const* operation) {
  TORCH_CHECK(
      status == cutlass::Status::kSuccess,
      operation,
      ": CUTLASS status ",
      int(status));
}

inline void validate_tensor_abi(
    torch::Tensor const& x,
    torch::Tensor const& weight,
    torch::Tensor const& x_scale,
    torch::Tensor const& weight_scale,
    torch::Tensor const& out) {
  TORCH_CHECK(x.is_cuda() && weight.is_cuda() && out.is_cuda());
  TORCH_CHECK(x_scale.is_cuda() && weight_scale.is_cuda());
  TORCH_CHECK(x.device() == weight.device() && x.device() == out.device());
  TORCH_CHECK(
      x.device() == x_scale.device() &&
      x.device() == weight_scale.device());
  TORCH_CHECK(
      x.scalar_type() == at::ScalarType::Float8_e4m3fn,
      "x must be torch.float8_e4m3fn");
  TORCH_CHECK(
      weight.scalar_type() == at::ScalarType::Float8_e4m3fn,
      "weight must be torch.float8_e4m3fn");
  TORCH_CHECK(
      x_scale.scalar_type() == at::ScalarType::Int &&
      weight_scale.scalar_type() == at::ScalarType::Int,
      "scales must be packed torch.int32 UE8M0");
  TORCH_CHECK(out.scalar_type() == at::ScalarType::BFloat16);
  TORCH_CHECK(
      x.sizes() == at::IntArrayRef({kPhysicalM, kPhysicalK}) &&
      x.is_contiguous());
  TORCH_CHECK(
      weight.sizes() ==
          at::IntArrayRef({kPhysicalN, kPhysicalK}) &&
      weight.is_contiguous());
  TORCH_CHECK(
      x_scale.sizes() ==
          at::IntArrayRef({kPhysicalM, kPackedWordsK}) &&
      x_scale.stride(0) == 1 &&
      x_scale.stride(1) == kPhysicalM);
  TORCH_CHECK(
      weight_scale.sizes() ==
          at::IntArrayRef({kPhysicalN, kPackedWordsK}) &&
      weight_scale.stride(0) == 1 &&
      weight_scale.stride(1) == kPhysicalN);
  TORCH_CHECK(
      out.sizes() ==
          at::IntArrayRef({kPhysicalM, kPhysicalN}) &&
      out.is_contiguous());
}

template <int TileN, bool TransposeEquivalent>
void run_impl(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor x_scale,
    torch::Tensor weight_scale,
    torch::Tensor out) {
  validate_tensor_abi(x, weight, x_scale, weight_scale, out);
  c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(x.get_device()).stream();

  using Config = KernelConfig<TileN, TransposeEquivalent>;
  using Gemm = typename Config::Gemm;
  using Mainloop = typename Config::CollectiveMainloop;
  using NativeMainloop = typename Config::NativeMainloop;
  using GemmKernel = typename Config::GemmKernel;
  using StrideA = typename GemmKernel::StrideA;
  using StrideB = typename GemmKernel::StrideB;
  using StrideC = typename GemmKernel::StrideC;
  using StrideD = typename GemmKernel::StrideD;
  using Sm1xxBlkScaledConfig =
      typename NativeMainloop::Sm1xxBlkScaledConfig;

  constexpr int logical_m = Config::LogicalM;
  constexpr int logical_n = Config::LogicalN;
  constexpr int logical_k = Config::LogicalK;
  auto problem_shape =
      cute::make_shape(logical_m, logical_n, logical_k, 1);
  auto stride_a = cutlass::make_cute_packed_stride(
      StrideA{},
      {logical_m, logical_k, 1});
  auto stride_b = cutlass::make_cute_packed_stride(
      StrideB{},
      {logical_n, logical_k, 1});
  auto stride_c = cutlass::make_cute_packed_stride(
      StrideC{},
      {logical_m, logical_n, 1});
  auto stride_d = cutlass::make_cute_packed_stride(
      StrideD{},
      {logical_m, logical_n, 1});
  auto layout_sfa =
      Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(problem_shape);
  auto layout_sfb =
      Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(problem_shape);

  torch::Tensor const& a =
      TransposeEquivalent ? weight : x;
  torch::Tensor const& b =
      TransposeEquivalent ? x : weight;
  torch::Tensor const& sfa =
      TransposeEquivalent ? weight_scale : x_scale;
  torch::Tensor const& sfb =
      TransposeEquivalent ? x_scale : weight_scale;

  typename NativeMainloop::Arguments native_mainloop{
      reinterpret_cast<
          typename NativeMainloop::ArrayElementA const*>(
          a.data_ptr()),
      stride_a,
      reinterpret_cast<
          typename NativeMainloop::ArrayElementB const*>(
          b.data_ptr()),
      stride_b,
      reinterpret_cast<
          typename NativeMainloop::ElementSF const*>(
          sfa.data_ptr()),
      layout_sfa,
      reinterpret_cast<
          typename NativeMainloop::ElementSF const*>(
          sfb.data_ptr()),
      layout_sfb};
  typename Mainloop::Arguments mainloop{
      native_mainloop,
      logical_m,
      logical_n};

  typename Gemm::Arguments arguments{
      cutlass::gemm::GemmUniversalMode::kGemm,
      problem_shape,
      mainloop,
      {
          {1.0f, 0.0f},
          nullptr,
          stride_c,
          reinterpret_cast<typename Config::ElementD*>(
              out.data_ptr()),
          stride_d,
      }};

  Gemm gemm;
  check_status(gemm.can_implement(arguments), "can_implement");
  size_t const workspace_size =
      Gemm::get_workspace_size(arguments);
  TORCH_CHECK(
      workspace_size == 0,
      "Task 04 B1 forbids an external workspace; requested ",
      workspace_size,
      " bytes");
  check_status(
      gemm.initialize(arguments, nullptr, stream),
      "initialize");
  check_status(gemm.run(stream), "run");
  check_cuda(cudaGetLastError(), "Task 04 B1 launch");
}

void run_direct_128(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor x_scale,
    torch::Tensor weight_scale,
    torch::Tensor out) {
  run_impl<128, false>(
      x, weight, x_scale, weight_scale, out);
}

void run_direct_256(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor x_scale,
    torch::Tensor weight_scale,
    torch::Tensor out) {
  run_impl<256, false>(
      x, weight, x_scale, weight_scale, out);
}

void run_transpose_128(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor x_scale,
    torch::Tensor weight_scale,
    torch::Tensor out) {
  run_impl<128, true>(
      x, weight, x_scale, weight_scale, out);
}

}  // namespace task04

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("run_direct_128", &task04::run_direct_128);
  module.def("run_direct_256", &task04::run_direct_256);
  module.def("run_transpose_128", &task04::run_transpose_128);
  module.attr("cutlass_version") = "4.2.1";
  module.attr("cluster_shape") = "2x1x1";
  module.attr("scale_abi") = "packed_int32_ue8m0_k128";
  module.attr("portfolio") =
      "direct_128x128,direct_128x256,transpose_128x128";
  module.attr("workspace") = "none";
  module.attr("physical_transpose") = false;
}
