// Isolated syntax check for the one instruction the l2ep identity introduces.
#include <cstdint>
__device__ __forceinline__ void tma_store_2d_with_hint(
    const void* desc_ptr, const void* smem_ptr,
    const int32_t& crd0, const int32_t& crd1, const uint64_t& cache_hint) {
    const auto gmem_int_desc = reinterpret_cast<uint64_t>(desc_ptr);
    uint32_t smem_int_ptr;
    asm("{ .reg .u64 u; cvta.to.shared.u64 u, %1; cvt.u32.u64 %0, u; }"
        : "=r"(smem_int_ptr) : "l"(smem_ptr));
    asm volatile(
        "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group.L2::cache_hint"
        " [%0, {%2, %3}], [%1], %4;\n"
        :: "l"(gmem_int_desc), "r"(smem_int_ptr), "r"(crd0), "r"(crd1),
           "l"(cache_hint)
        : "memory");
}
extern __shared__ char smem[];
__global__ void probe(const void* desc, int32_t a, int32_t b, uint64_t hint) {
    tma_store_2d_with_hint(desc, smem, a, b, hint);
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}
