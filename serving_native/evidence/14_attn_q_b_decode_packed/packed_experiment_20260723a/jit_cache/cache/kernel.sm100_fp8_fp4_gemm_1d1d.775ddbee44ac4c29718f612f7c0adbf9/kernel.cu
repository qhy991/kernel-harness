// Includes' hash value: 980b09c58ffef0ce0c1ce1ff668b209d

#include <deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_fp8_fp4_gemm_1d1d_impl<
        cute::UMMA::Major::K, cute::UMMA::Major::K, 128,
        128, 128,
        0, 16384, 2048,
        16, 128, 128,
        1,
        128, 128, 128,
        12,
        128, 128,
        2, true,
        128,
        1,
        true,
        GemmType::Normal, false, false, true, false,
        cutlass::float_e4m3_t, cutlass::float_e4m3_t, cutlass::bfloat16_t,
        epilogue::transform::EpilogueIdentity
    >);
};
