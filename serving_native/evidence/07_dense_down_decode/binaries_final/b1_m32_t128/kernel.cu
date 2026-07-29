// Includes' hash value: 980b09c58ffef0ce0c1ce1ff668b209d

#include <deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_fp8_fp4_gemm_1d1d_impl<
        cute::UMMA::Major::K, cute::UMMA::Major::K, 128,
        128, 128,
        32, 6144, 2048,
        32, 128, 128,
        1,
        128, 128, 128,
        10,
        128, 128,
        1, false,
        48,
        1,
        true,
        GemmType::Normal, false, false, false, false, true,
        cutlass::float_e4m3_t, cutlass::float_e4m3_t, cutlass::bfloat16_t,
        epilogue::transform::EpilogueIdentity
    >);
};
