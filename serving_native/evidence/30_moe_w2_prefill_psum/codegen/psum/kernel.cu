// Includes' hash value: 01c43b2a66a56d00d7a09324dad3dab6

#include <deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_fp8_fp4_gemm_1d1d_impl<
        cute::UMMA::Major::K, cute::UMMA::Major::K, 128,
        128, 128,
        0, 6144, 2048,
        128, 128, 128,
        32,
        128, 128, 128,
        8,
        128, 128,
        2, true,
        148,
        1,
        false,
        GemmType::MGroupedContiguousWithPsumLayout, false,
        cutlass::float_e4m3_t, cutlass::float_e4m3_t, cutlass::bfloat16_t,
        epilogue::transform::EpilogueIdentity
    >);
};
