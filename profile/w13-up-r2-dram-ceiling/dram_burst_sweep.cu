// GLM-5.2 fused W13 decode, round-2 "up" track -- burst-size vs MLP control.
//
// The first probe showed the exact W13 B-tile stream at 128-byte contiguous
// runs reaches 6.443 TB/s (83.98% of the 7.672 TB/s theoretical peak), which
// reproduces the standing BM16 two-SM kernel's measured 83.918% almost exactly,
// while the same tile stream at 256-byte runs reached 6.747 TB/s (87.94%).
//
// That comparison was confounded: with a fixed source-level unroll the 256-byte
// variant also had twice as many loads in flight per thread.  This sweep
// separates the two factors by crossing
//     chunk bytes  in {128, 256, 512}
//     unroll       chosen so "outstanding loads per thread" is matched
// The outstanding count per thread is UNROLL * (kBlockN / (kThreads / (CHUNK/16))),
// i.e. 4*U for 128 B, 8*U for 256 B, 16*U for 512 B.
//
// Rows with the same "outstanding" value are directly comparable: if 256 B still
// beats 128 B at equal outstanding, the DRAM burst granularity is the real
// effect and a larger BLOCK_K is a justified identity.  If the gap collapses,
// the first probe measured memory-level parallelism and the burst hypothesis is
// closed without spending an identity.

#include <cstdio>
#include <cstdint>
#include <algorithm>
#include <vector>
#include <cuda_runtime.h>

#define CHECK(x)                                                               \
  do {                                                                         \
    cudaError_t _e = (x);                                                      \
    if (_e != cudaSuccess) {                                                   \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e),  \
                   __FILE__, __LINE__);                                        \
      return 1;                                                                \
    }                                                                          \
  } while (0)

static constexpr int kNumExperts = 32;
static constexpr int kN = 4096;
static constexpr int kK = 6144;
static constexpr int kBlockN = 128;
static constexpr int kNumSMs = 148;
static constexpr int kThreads = 256;
static constexpr long long kBytes = (long long)kNumExperts * kN * kK;

__device__ __forceinline__ uint4 ldg_nc(const uint4 *p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void accum(uint4 &a, const uint4 &v) {
  a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
}

template <int CHUNK, int UNROLL>
__global__ __launch_bounds__(kThreads, 1) void tiled(const uint4 *__restrict__ src,
                                                     uint4 *__restrict__ sink) {
  constexpr int kVecPerChunk = CHUNK / 16;
  constexpr int kRowsPerPass = kThreads / kVecPerChunk;
  constexpr int kPasses = kBlockN / kRowsPerPass;
  constexpr int kChunksPerRow = kK / CHUNK;
  constexpr int kRowVec = kK / 16;

  const int lane_row = threadIdx.x / kVecPerChunk;
  const int lane_vec = threadIdx.x % kVecPerChunk;
  const int num_tiles = kNumExperts * (kN / kBlockN);

  uint4 acc = make_uint4(0, 0, 0, 0);
  for (int tile = blockIdx.x; tile < num_tiles; tile += kNumSMs) {
    const int expert = tile / (kN / kBlockN);
    const int nblk = tile % (kN / kBlockN);
    const long long base = ((long long)expert * kN + (long long)nblk * kBlockN) * kRowVec;
#pragma unroll UNROLL
    for (int c = 0; c < kChunksPerRow; ++c) {
      const long long coff = (long long)c * kVecPerChunk + lane_vec;
#pragma unroll
      for (int p = 0; p < kPasses; ++p)
        accum(acc, ldg_nc(src + base + (long long)(lane_row + p * kRowsPerPass) * kRowVec + coff));
    }
  }
  if (acc.x == 0xdeadbeefu) sink[blockIdx.x] = acc;
}

template <typename F>
static double time_median_us(F launch, int warmup, int reps) {
  cudaEvent_t a, b;
  cudaEventCreate(&a); cudaEventCreate(&b);
  for (int i = 0; i < warmup; ++i) launch();
  cudaDeviceSynchronize();
  std::vector<double> s; s.reserve(reps);
  for (int i = 0; i < reps; ++i) {
    cudaEventRecord(a); launch(); cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0.f; cudaEventElapsedTime(&ms, a, b);
    s.push_back(ms * 1000.0);
  }
  std::sort(s.begin(), s.end());
  cudaEventDestroy(a); cudaEventDestroy(b);
  return s[s.size() / 2];
}

struct Row { int chunk; int unroll; int outstanding; double us; };

int main() {
  int dev = 0; CHECK(cudaGetDevice(&dev));
  int clk_mem = 0, bus = 0;
  CHECK(cudaDeviceGetAttribute(&clk_mem, cudaDevAttrMemoryClockRate, dev));
  CHECK(cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, dev));
  const double peak_tbs = 2.0 * (double)clk_mem * 1e3 * (double)(bus / 8) / 1e12;

  uint4 *src = nullptr, *sink = nullptr;
  CHECK(cudaMalloc(&src, kBytes));
  CHECK(cudaMalloc(&sink, kNumSMs * sizeof(uint4)));
  CHECK(cudaMemset(src, 0x11, kBytes));
  CHECK(cudaMemset(sink, 0, kNumSMs * sizeof(uint4)));

  std::vector<Row> rows;
#define RUN(C, U)                                                              \
  rows.push_back({C, U, U * (kBlockN / (kThreads / (C / 16))),                 \
                  time_median_us([&] { tiled<C, U><<<kNumSMs, kThreads>>>(src, sink); }, 3, 15)})
  // outstanding 16
  RUN(128, 4); RUN(256, 2); RUN(512, 1);
  // outstanding 32
  RUN(128, 8); RUN(256, 4); RUN(512, 2);
  // outstanding 64
  RUN(128, 16); RUN(256, 8); RUN(512, 4);
  // outstanding 128 (128 B only reaches this with a 32-deep unroll)
  RUN(128, 32); RUN(256, 16); RUN(512, 8);
#undef RUN
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());

  std::printf("{\n  \"theoretical_peak_tb_s\": %.4f,\n  \"bytes_read\": %lld,\n",
              peak_tbs, kBytes);
  std::printf("  \"reference_bm16_2sm_ncu_pct\": 83.918,\n  \"rows\": [\n");
  for (size_t i = 0; i < rows.size(); ++i) {
    const double tbs = (double)kBytes / (rows[i].us * 1e-6) / 1e12;
    std::printf("    {\"chunk_bytes\": %d, \"unroll\": %d, \"outstanding\": %d, "
                "\"us\": %.3f, \"tb_s\": %.4f, \"pct_peak\": %.3f}%s\n",
                rows[i].chunk, rows[i].unroll, rows[i].outstanding, rows[i].us,
                tbs, 100.0 * tbs / peak_tbs, i + 1 == rows.size() ? "" : ",");
  }
  std::printf("  ]\n}\n");
  CHECK(cudaFree(src)); CHECK(cudaFree(sink));
  return 0;
}
