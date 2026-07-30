// GLM-5.2 fused W13 decode, round-2 "up" track -- read/write turnaround control.
//
// Established so far, same host, same lease discipline:
//   * theoretical peak                            7.6723 TB/s
//   * exact W13 B-tile stream, 128 B runs, MLP>=32   88.1% of peak (119.1 us)
//   * standing BM16 two-SM kernel (NCU)              83.9% of peak (126.66 us)
//   * burst granularity 128 -> 256 -> 512 B         <= 1 pt at matched MLP
//
// So the kernel sits ~4.2 points below what its own address stream can sustain.
// Before attributing that to pipeline depth, rule out the one traffic component
// the read-only probes omit: the epilogue.  The real kernel interleaves ~7.0 MB
// of BF16 stores into the 815 MB read stream (per tile: 16 token rows x 128
// BF16 columns = 16 segments of 256 B at 8192 B stride in D[32,1024,4096]).
// HBM read/write turnaround is expensive out of proportion to the byte count,
// so a mandatory 0.86% of write traffic can plausibly cost several percent of
// achieved read bandwidth -- and it would be irreducible.
//
// Each row below reads the full 805.31 MB tile stream; "stores" rows also write
// the epilogue stream.  Comparing equal-MLP rows isolates the turnaround cost.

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
static constexpr int kN = 4096;      // weight rows / expert
static constexpr int kK = 6144;      // bytes per weight row
static constexpr int kBlockN = 128;
static constexpr int kSlab = 1024;   // D rows per expert
static constexpr int kStoreRows = 16;  // BLOCK_M
static constexpr int kNumSMs = 148;
static constexpr int kThreads = 256;
static constexpr long long kBytes = (long long)kNumExperts * kN * kK;
static constexpr long long kDBytes =
    (long long)kNumExperts * kSlab * kN * 2;  // BF16 D slab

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

template <int UNROLL, bool kStore>
__global__ __launch_bounds__(kThreads, 1) void tiled(const uint4 *__restrict__ src,
                                                     uint4 *__restrict__ dst,
                                                     uint4 *__restrict__ sink) {
  constexpr int CHUNK = 128;
  constexpr int kVecPerChunk = CHUNK / 16;               // 8
  constexpr int kRowsPerPass = kThreads / kVecPerChunk;  // 32
  constexpr int kPasses = kBlockN / kRowsPerPass;        // 4
  constexpr int kChunksPerRow = kK / CHUNK;              // 48
  constexpr int kRowVec = kK / 16;                       // 384
  // D geometry, in uint4 units: row stride kN*2/16 = 512, tile column span
  // kBlockN*2/16 = 16 uint4 (= 256 B), kStoreRows rows per tile.
  constexpr int kDRowVec = kN * 2 / 16;
  constexpr int kDTileVec = kBlockN * 2 / 16;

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
    if constexpr (kStore) {
      // Epilogue surface: kStoreRows x kBlockN BF16 at the tile's column band.
      const long long dbase =
          ((long long)expert * kSlab) * kDRowVec + (long long)nblk * kDTileVec;
      const int t = threadIdx.x;
      if (t < kStoreRows * kDTileVec) {
        const int r = t / kDTileVec, v = t % kDTileVec;
        dst[dbase + (long long)r * kDRowVec + v] = acc;
      }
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

struct Row { int unroll; int outstanding; int stores; double us; };

int main() {
  int dev = 0; CHECK(cudaGetDevice(&dev));
  int clk_mem = 0, bus = 0;
  CHECK(cudaDeviceGetAttribute(&clk_mem, cudaDevAttrMemoryClockRate, dev));
  CHECK(cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, dev));
  const double peak_tbs = 2.0 * (double)clk_mem * 1e3 * (double)(bus / 8) / 1e12;

  uint4 *src = nullptr, *dst = nullptr, *sink = nullptr;
  CHECK(cudaMalloc(&src, kBytes));
  CHECK(cudaMalloc(&dst, kDBytes));
  CHECK(cudaMalloc(&sink, kNumSMs * sizeof(uint4)));
  CHECK(cudaMemset(src, 0x11, kBytes));
  CHECK(cudaMemset(dst, 0, kDBytes));
  CHECK(cudaMemset(sink, 0, kNumSMs * sizeof(uint4)));

  std::vector<Row> rows;
#define RUN(U, S)                                                              \
  rows.push_back({U, U * 4, S,                                                 \
                  time_median_us([&] { tiled<U, S><<<kNumSMs, kThreads>>>(src, dst, sink); }, 3, 15)})
  RUN(4, false);  RUN(4, true);
  RUN(8, false);  RUN(8, true);
  RUN(16, false); RUN(16, true);
  RUN(32, false); RUN(32, true);
#undef RUN
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());

  std::printf("{\n  \"theoretical_peak_tb_s\": %.4f,\n", peak_tbs);
  std::printf("  \"read_bytes\": %lld,\n  \"epilogue_write_bytes\": %lld,\n",
              kBytes, (long long)kNumExperts * (kN / kBlockN) * kStoreRows * kBlockN * 2);
  std::printf("  \"reference_bm16_2sm_ncu\": {\"us\": 126.656, \"pct_peak_read\": 83.918},\n");
  std::printf("  \"rows\": [\n");
  for (size_t i = 0; i < rows.size(); ++i) {
    const double tbs = (double)kBytes / (rows[i].us * 1e-6) / 1e12;
    std::printf("    {\"unroll\": %d, \"outstanding\": %d, \"epilogue_stores\": %s, "
                "\"us\": %.3f, \"read_tb_s\": %.4f, \"pct_peak\": %.3f}%s\n",
                rows[i].unroll, rows[i].outstanding, rows[i].stores ? "true" : "false",
                rows[i].us, tbs, 100.0 * tbs / peak_tbs,
                i + 1 == rows.size() ? "" : ",");
  }
  std::printf("  ]\n}\n");
  CHECK(cudaFree(src)); CHECK(cudaFree(dst)); CHECK(cudaFree(sink));
  return 0;
}
