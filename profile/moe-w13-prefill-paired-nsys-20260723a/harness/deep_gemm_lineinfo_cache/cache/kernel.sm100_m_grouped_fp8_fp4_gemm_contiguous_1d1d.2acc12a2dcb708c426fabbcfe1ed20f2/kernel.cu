// Includes' hash value: 980b09c58ffef0ce0c1ce1ff668b209d

#include <deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_fp8_fp4_gemm_1d1d_impl<
        cute::UMMA::Major::K, cute::UMMA::Major::K, 128,
        128, 128,
        0, 4096, 6144,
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
