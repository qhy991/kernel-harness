// Native exact ue8m0 scale-pack for GLM-5.2 moe_down_proj_decode (masked FP8 grouped GEMM).
//
// Replaces the seed's fused Triton pack. Produces, per call, the int32 mn-major
// TMA-aligned ue8m0 scale-factor tensors that DeepGEMM's Blackwell masked grouped
// GEMM consumes natively (disable_ue8m0_cast=True). The frozen block-scales are already
// ue8m0 (power-of-two), so packing is a bit-exact reinterpretation:
//   packed_int32 = OR_j  ((float_bits(scale[4*k4 + j]) >> 23) & 0xFF) << (8*j)
// Output is byte-identical to deep_gemm.get_mn_major_tma_aligned_packed_ue8m0_tensor.
//
// One fused launch packs BOTH scales (BL-20260718-fused-repack-single-launch):
//   - weight scale ws (E, N, K4) int32: each (e, nb, k4) N-block's packed int32 is
//     broadcast across its 128 contiguous N-rows, written as int4 (128-bit) coalesced
//     stores. A 128-row run may be split into `split` sub-runs (128/split rows each) so
//     more warps are resident, to fight the single-partial-wave latency floor.
//   - activation scale xs (E, XM, K4) int32: one packed int32 per (e, m, k4).
// Grid split by block index: [0, wblocks) do weight sub-runs (grid-stride), the rest do
// activation (grid-stride). Block size (`tpb`) and `split` are launch-time tunables.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ uint32_t pack4_exp(const float* base, long stride) {
    uint32_t v = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t bits = __float_as_uint(base[(long)j * stride]);
        v |= ((bits >> 23) & 0xFFu) << (8 * j);
    }
    return v;
}

__global__ void pack_ue8m0_fused(
    const float* __restrict__ x_scale, const float* __restrict__ w_scale,
    int32_t* __restrict__ xs, int32_t* __restrict__ ws,
    int E, int XM, int NB, int K4, int N,
    long sx_e, long sx_m, long sx_k,
    long sw_e, long sw_b, long sw_k,
    long ox_e, long ox_m, long ox_k,
    long ow_e, long ow_n, long ow_k,
    int wblocks, int total_subruns, int total_act, int split, int chunk)
{
    const int warps_per_block = blockDim.x >> 5;
    const int lane = threadIdx.x & 31;
    const int int4_per_sub = chunk >> 2;  // int4 stores per sub-run (chunk/4)

    if (blockIdx.x < wblocks) {
        // ---- weight broadcast (grid-stride over sub-runs) ----
        const int gwarp0 = blockIdx.x * warps_per_block + (threadIdx.x >> 5);
        const int gstride = wblocks * warps_per_block;
        for (int sub = gwarp0; sub < total_subruns; sub += gstride) {
            const int run = sub / split;
            const int c = sub - run * split;          // sub-run within the 128-row run
            const int k4 = run % K4;
            const int t = run / K4;
            const int nb = t % NB;
            const int e = t / NB;
            const uint32_t p = pack4_exp(
                w_scale + (long)e * sw_e + (long)nb * sw_b + (long)(4 * k4) * sw_k, sw_k);
            const int pv = static_cast<int>(p);
            const int4 v4 = make_int4(pv, pv, pv, pv);
            // rows [nb*128 + c*chunk .. +chunk); ow_n==1 -> contiguous int32; int4 per lane
            const long base = (long)e * ow_e + (long)(nb * 128 + c * chunk) * ow_n
                              + (long)k4 * ow_k;
            for (int q = lane; q < int4_per_sub; q += 32) {
                reinterpret_cast<int4*>(ws + base + (long)(4 * q) * ow_n)[0] = v4;
            }
        }
    } else {
        // ---- activation pack (grid-stride) ----
        const int ablocks = gridDim.x - wblocks;
        const int abase = (blockIdx.x - wblocks) * blockDim.x + threadIdx.x;
        for (int idx = abase; idx < total_act; idx += ablocks * blockDim.x) {
            const int k4 = idx % K4;
            const int t = idx / K4;
            const int m = t % XM;
            const int e = t / XM;
            const uint32_t p = pack4_exp(
                x_scale + (long)e * sx_e + (long)m * sx_m + (long)(4 * k4) * sx_k, sx_k);
            xs[(long)e * ox_e + (long)m * ox_m + (long)k4 * ox_k] = static_cast<int>(p);
        }
    }
}

// tpb: threads/block (multiple of 32). split: 1|2|4 sub-runs per 128-row run.
// wgrid: number of weight blocks (0 -> size to cover all sub-runs exactly).
void pack_scales_cuda(
    at::Tensor x_scale, at::Tensor w_scale, at::Tensor xs, at::Tensor ws,
    int64_t N, int64_t tpb, int64_t split, int64_t wgrid)
{
    const int E = x_scale.size(0);
    const int XM = x_scale.size(1);
    const int NB = w_scale.size(1);
    const int K4 = xs.size(2);
    const int chunk = 128 / (int)split;

    const int warps_per_block = (int)tpb / 32;
    const int total_runs = E * NB * K4;
    const int total_subruns = total_runs * (int)split;
    const int total_act = E * XM * K4;

    int wblocks = (int)wgrid;
    if (wblocks <= 0)
        wblocks = (total_subruns + warps_per_block - 1) / warps_per_block;
    int ablocks = (total_act + (int)tpb - 1) / (int)tpb;
    if (ablocks < 1) ablocks = 1;
    const int grid = wblocks + ablocks;

    auto stream = at::cuda::getCurrentCUDAStream();
    pack_ue8m0_fused<<<grid, (int)tpb, 0, stream>>>(
        x_scale.data_ptr<float>(), w_scale.data_ptr<float>(),
        xs.data_ptr<int32_t>(), ws.data_ptr<int32_t>(),
        E, XM, NB, K4, (int)N,
        x_scale.stride(0), x_scale.stride(1), x_scale.stride(2),
        w_scale.stride(0), w_scale.stride(1), w_scale.stride(2),
        xs.stride(0), xs.stride(1), xs.stride(2),
        ws.stride(0), ws.stride(1), ws.stride(2),
        wblocks, total_subruns, total_act, (int)split, chunk);
}

// DIAGNOSTIC ONLY (not used by run()): pack the compact per-block weight scale
// wc (E, NB, K4) [6 KB] instead of the 786 KB broadcast ws, plus xs. Used to measure
// whether the ~2.6 us pack floor is the broadcast write or fixed launch/read overhead.
__global__ void pack_compact_kernel(
    const float* __restrict__ x_scale, const float* __restrict__ w_scale,
    int32_t* __restrict__ xs, int32_t* __restrict__ wc,
    int E, int XM, int NB, int K4,
    long sx_e, long sx_m, long sx_k, long sw_e, long sw_b, long sw_k,
    long ox_e, long ox_m, long ox_k, long oc_e, long oc_b, long oc_k,
    int total_w, int total_act, int wblocks)
{
    if (blockIdx.x < wblocks) {
        for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_w;
             idx += wblocks * blockDim.x) {
            const int k4 = idx % K4; const int t = idx / K4;
            const int nb = t % NB; const int e = t / NB;
            const uint32_t p = pack4_exp(
                w_scale + (long)e * sw_e + (long)nb * sw_b + (long)(4 * k4) * sw_k, sw_k);
            wc[(long)e * oc_e + (long)nb * oc_b + (long)k4 * oc_k] = static_cast<int>(p);
        }
    } else {
        const int ablocks = gridDim.x - wblocks;
        for (int idx = (blockIdx.x - wblocks) * blockDim.x + threadIdx.x; idx < total_act;
             idx += ablocks * blockDim.x) {
            const int k4 = idx % K4; const int t = idx / K4;
            const int m = t % XM; const int e = t / XM;
            const uint32_t p = pack4_exp(
                x_scale + (long)e * sx_e + (long)m * sx_m + (long)(4 * k4) * sx_k, sx_k);
            xs[(long)e * ox_e + (long)m * ox_m + (long)k4 * ox_k] = static_cast<int>(p);
        }
    }
}

void pack_compact_cuda(at::Tensor x_scale, at::Tensor w_scale,
                       at::Tensor xs, at::Tensor wc, int64_t tpb) {
    const int E = x_scale.size(0), XM = x_scale.size(1), NB = w_scale.size(1), K4 = xs.size(2);
    const int total_w = E * NB * K4, total_act = E * XM * K4;
    const int wblocks = (total_w + (int)tpb - 1) / (int)tpb;
    const int ablocks = (total_act + (int)tpb - 1) / (int)tpb;
    auto stream = at::cuda::getCurrentCUDAStream();
    pack_compact_kernel<<<wblocks + ablocks, (int)tpb, 0, stream>>>(
        x_scale.data_ptr<float>(), w_scale.data_ptr<float>(),
        xs.data_ptr<int32_t>(), wc.data_ptr<int32_t>(), E, XM, NB, K4,
        x_scale.stride(0), x_scale.stride(1), x_scale.stride(2),
        w_scale.stride(0), w_scale.stride(1), w_scale.stride(2),
        xs.stride(0), xs.stride(1), xs.stride(2),
        wc.stride(0), wc.stride(1), wc.stride(2),
        total_w, total_act, wblocks);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack_scales_cuda", &pack_scales_cuda,
          "fused exact ue8m0 scale pack (CUDA)",
          pybind11::arg("x_scale"), pybind11::arg("w_scale"),
          pybind11::arg("xs"), pybind11::arg("ws"), pybind11::arg("N"),
          pybind11::arg("tpb") = 256, pybind11::arg("split") = 1,
          pybind11::arg("wgrid") = 0);
    m.def("pack_compact_cuda", &pack_compact_cuda,
          "DIAGNOSTIC: compact pack only (no 786KB broadcast) to measure the fixed floor",
          pybind11::arg("x_scale"), pybind11::arg("w_scale"),
          pybind11::arg("xs"), pybind11::arg("wc"), pybind11::arg("tpb") = 256);
}
