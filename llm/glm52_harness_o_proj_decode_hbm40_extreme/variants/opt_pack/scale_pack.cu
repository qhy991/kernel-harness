// Optimized fused UE8M0 scale pack — byte-identical output to the seed's scale_pack.cu, but:
//  * the weight packed value depends only on (row>>7, kp), so only Nblk*KP = 1536 distinct int32
//    exist (each replicated 128x across consecutive rows). Compute each once; broadcast with
//    128-bit uint4 stores (coalesced) instead of the seed's per-row recompute (196608x).
//  * a work-dense grid-stride grid instead of the seed's 1568x128 sub-one-wave scatter.
// Also exposes a trivial noop kernel to measure the true single-kernel device-span floor.
// Stateless: buffer freshly allocated each call and fully overwritten. Not one byte of the
// harness tree is touched.
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <vector>

__global__ void noop_kernel(int* __restrict__ p) {
    if (threadIdx.x == 0 && blockIdx.x == 0) p[0] = 1;
}

__device__ __forceinline__ int pack4(const float* base, long stride_k, int kp) {
    int acc = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float f = base[(long)(4 * kp + j) * stride_k];
        acc |= ((__float_as_int(f) >> 23) & 0xFF) << (8 * j);
    }
    return acc;
}

// One logical tile = one (src,kp) pair -> 128 identical int32 in wbuf[kp*N + src*128 .. +127].
// Grid-stride over the Nblk*KP tiles; block 0 also packs the tiny [M,KP] activation.
__global__ void fused_pack_opt(const float* __restrict__ xs, const float* __restrict__ ws,
                               int* __restrict__ xbuf, int* __restrict__ wbuf,
                               int M, int N, int Nblk, int KP,
                               long xs_sr, long xs_sk, long ws_sr, long ws_sk) {
    const long total = (long)Nblk * KP;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    // Each warp owns one tile; 32 lanes write 32 uint4 = 128 int32.
    for (long idx = (long)blockIdx.x * warps + warp; idx < total; idx += (long)gridDim.x * warps) {
        int src = (int)(idx / KP);
        int kp  = (int)(idx % KP);
        int val = pack4(ws + (long)src * ws_sr, ws_sk, kp);
        uint4 v4 = make_uint4((unsigned)val, (unsigned)val, (unsigned)val, (unsigned)val);
        reinterpret_cast<uint4*>(wbuf + (long)kp * N + (long)src * 128)[lane] = v4;
    }
    if (blockIdx.x == 0 && warp == 0) {
        const int nx = M * KP;
        for (int i = lane; i < nx; i += 32) {
            int kp = i / M, row = i % M;
            xbuf[(long)kp * M + row] = pack4(xs + (long)row * xs_sr, xs_sk, kp);
        }
    }
}

// blocks tunable via env-free arg; default chosen to be ~one wave and cover all tiles.
std::vector<torch::Tensor> pack_scales_cfg(torch::Tensor x_scale, torch::Tensor w_scale,
                                           int blocks, int threads) {
    int M = x_scale.size(0);
    int Nblk = w_scale.size(0);
    int N = Nblk * 128;
    int KP = x_scale.size(1) / 4;
    auto opt = torch::TensorOptions().dtype(torch::kInt32).device(x_scale.device());
    auto buf = torch::empty({(long)KP * (M + N)}, opt);
    int* xbuf = buf.data_ptr<int>();
    int* wbuf = xbuf + (long)KP * M;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (blocks <= 0) blocks = 148;      // one block per SM by default
    if (threads <= 0) threads = 256;    // 8 warps -> 8 tiles per block per stride
    fused_pack_opt<<<blocks, threads, 0, stream>>>(
        x_scale.data_ptr<float>(), w_scale.data_ptr<float>(), xbuf, wbuf,
        M, N, Nblk, KP, x_scale.stride(0), x_scale.stride(1), w_scale.stride(0), w_scale.stride(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto xp = buf.narrow(0, 0, (long)KP * M).view({KP, M}).t();
    auto wp = buf.narrow(0, (long)KP * M, (long)KP * N).view({KP, N}).t();
    return {xp, wp};
}

std::vector<torch::Tensor> pack_scales(torch::Tensor x_scale, torch::Tensor w_scale) {
    return pack_scales_cfg(x_scale, w_scale, 148, 256);
}

void noop_launch(torch::Tensor scratch) {
    auto stream = at::cuda::getCurrentCUDAStream();
    noop_kernel<<<1, 32, 0, stream>>>(scratch.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack_scales", &pack_scales, "optimized fused pack (default cfg)");
    m.def("pack_scales_cfg", &pack_scales_cfg, "optimized fused pack (blocks, threads)");
    m.def("noop_launch", &noop_launch, "trivial single-kernel launch (floor probe)");
}
