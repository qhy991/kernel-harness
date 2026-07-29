// Includes' hash value: 0f1d79882741be29e7449da0208da652

#include <deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_fp8_fp4_gemm_1d1d_impl<
        cute::UMMA::Major::K, cute::UMMA::Major::K, 128,
        128, 128,
        4096, 2048, 6144,
        128, 128, 128,
        1,
        128, 128, 128,
        5,
        128, 128,
        2, true,
        148,
        1,
        true,
        GemmType::Normal, false, false, false, false, true,
        cutlass::float_e4m3_t, cutlass::float_e4m3_t, cutlass::bfloat16_t,
        epilogue::transform::EpilogueIdentity
    >);
};
