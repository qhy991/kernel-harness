// Direction C — custom SM100 weight-streaming FP8 block-scaled GEMM for GLM-5.2 o_proj
// decode. One thread owns one output column n and streams that column of the fp8 weight
// exactly once; the small activation tile is staged in shared memory (converted to float
// once per 128-wide K block) and reused across columns. fp32 accumulation with per-128
// block-scale application matches the reference math. Deliberately a plain CUDA-core
// weight stream (no tcgen05/TMEM) — a concrete custom-kernel attempt, not a tuned kernel.
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#ifndef BLOCK_N
#define BLOCK_N 64
#endif
#define MAX_M 32
#define KB 128  // K block width for block scaling

__device__ __forceinline__ float fp8_to_float(uint8_t b) {
    __nv_fp8_e4m3 v;
    v.__x = b;
    return static_cast<float>(v);
}

__global__ void wstream_gemm_kernel(
    const uint8_t* __restrict__ x, const uint8_t* __restrict__ w,
    const float* __restrict__ xs, const float* __restrict__ ws,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K,
    long sx_m, long sx_k, long sw_n, long sw_k,
    long sxs_m, long sxs_k, long sws_n, long sws_k,
    long so_m, long so_n) {
    const int kblocks = K / KB;
    const int n = blockIdx.x * BLOCK_N + threadIdx.x;

    __shared__ float xsh[MAX_M * KB];  // activation tile for this K block, as float
    __shared__ float xssh[MAX_M];      // per-token scale for this K block

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.f;

    for (int kb = 0; kb < kblocks; ++kb) {
        for (int idx = threadIdx.x; idx < M * KB; idx += blockDim.x) {
            int m = idx / KB, k = idx % KB;
            xsh[idx] = fp8_to_float(x[(long)m * sx_m + (long)(kb * KB + k) * sx_k]);
        }
        for (int m = threadIdx.x; m < M; m += blockDim.x)
            xssh[m] = xs[(long)m * sxs_m + (long)kb * sxs_k];
        __syncthreads();

        if (n < N) {
            const float ws_n = ws[(long)(n / KB) * sws_n + (long)kb * sws_k];
            const uint8_t* wrow = w + (long)n * sw_n + (long)(kb * KB) * sw_k;
            float bsum[MAX_M];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) bsum[m] = 0.f;
            for (int k = 0; k < KB; ++k) {
                float wf = fp8_to_float(wrow[(long)k * sw_k]);
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m)
                    if (m < M) bsum[m] += xsh[m * KB + k] * wf;
            }
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m)
                if (m < M) acc[m] += bsum[m] * xssh[m] * ws_n;
        }
        __syncthreads();
    }

    if (n < N) {
        for (int m = 0; m < M; ++m)
            out[(long)m * so_m + (long)n * so_n] = __float2bfloat16(acc[m]);
    }
}

void wstream_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor xs, torch::Tensor ws,
                  torch::Tensor out) {
    int M = x.size(0), K = x.size(1), N = w.size(0);
    dim3 grid((N + BLOCK_N - 1) / BLOCK_N);
    dim3 block(BLOCK_N);
    auto stream = at::cuda::getCurrentCUDAStream();
    wstream_gemm_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(x.data_ptr()),
        reinterpret_cast<const uint8_t*>(w.data_ptr()),
        xs.data_ptr<float>(), ws.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        M, N, K,
        x.stride(0), x.stride(1), w.stride(0), w.stride(1),
        xs.stride(0), xs.stride(1), ws.stride(0), ws.stride(1),
        out.stride(0), out.stride(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("wstream_gemm", &wstream_gemm, "Weight-streaming fp8 block-scaled GEMM (SM100)");
}
