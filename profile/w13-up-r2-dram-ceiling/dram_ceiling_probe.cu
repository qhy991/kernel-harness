// GLM-5.2 fused W13 decode, round-2 "up" track.
//
// Predeclared question (before any DeepGEMM source change):
//   The standing BM16 two-SM candidate reads 815.19 MB and writes 7.00 MB in
//   126.656 us, i.e. 6.436 TB/s = 83.918% of peak sustained DRAM read, while its
//   read traffic is already at the irreducible floor
//   (32*4096*6144 weights + 32*4096*12*4 B-scales + 32*16*6144 activations
//    = 814.77 MB).  The only remaining lever at the leaf is therefore *achieved
//   DRAM bandwidth*, not bytes moved.
//
//   This probe measures, on the same physical B200 and in the same lease, the
//   practical DRAM read ceiling for four address streams that bracket the
//   kernel's own stream:
//
//     A  contig      : pure sequential streaming read of the same 805.31 MB.
//                      Upper bound the machine can sustain at all.
//     B  tile_bk128  : the exact W13 B-tile stream -- 148 persistent CTAs,
//                      tile index = iter*148 + blockIdx.x, each tile a
//                      BLOCK_N=128 row band of one expert, walked in
//                      BLOCK_K=128-byte chunks per row (what TMA emits today).
//     C  tile_bk256  : same tile order, but 256-byte contiguous chunks per row.
//                      Tests whether a larger DRAM burst per row would help at
//                      all -- i.e. whether "BLOCK_K above 128" could ever pay.
//     D  tile_rowmaj : same tiles, but each row read fully contiguously
//                      (6144 B).  Best conceivable locality for this layout;
//                      not implementable under the UMMA/TMA SMEM budget, so it
//                      is a bound, not a candidate.
//
//   If A ~= B, the standing candidate is at the machine limit for this layout
//   and no in-kernel bandwidth identity can exist.  If A >> B and C or D
//   recovers the gap, a locality/burst identity is justified and quantified.
//
// Read-only probe: allocates one buffer, launches read kernels, touches no
// DeepGEMM/SGLang state.  Not a candidate and never a timing denominator.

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

// Exact W13 B geometry.
static constexpr int kNumExperts = 32;
static constexpr int kN = 4096;    // weight rows per expert
static constexpr int kK = 6144;    // bytes per weight row (FP8)
static constexpr int kBlockN = 128;  // rows per tile
static constexpr int kNumSMs = 148;
static constexpr int kThreads = 256;  // same as the real kernel

static constexpr long long kBytes =
    (long long)kNumExperts * kN * kK;  // 805,306,368

__device__ __forceinline__ uint4 ldg_nc(const uint4 *p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ void accum(uint4 &acc, const uint4 &v) {
  acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
}

// ---------------------------------------------------------------- A: contig
__global__ __launch_bounds__(kThreads, 1) void stream_contig(const uint4 *__restrict__ src,
                                                             long long n_vec,
                                                             uint4 *__restrict__ sink) {
  uint4 acc = make_uint4(0, 0, 0, 0);
  const long long stride = (long long)gridDim.x * blockDim.x;
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  // 8-deep unroll so one CTA keeps enough loads in flight to saturate.
  for (; i + 7 * stride < n_vec; i += 8 * stride) {
#pragma unroll
    for (int u = 0; u < 8; ++u) accum(acc, ldg_nc(src + i + u * stride));
  }
  for (; i < n_vec; i += stride) accum(acc, ldg_nc(src + i));
  if (acc.x == 0xdeadbeefu) sink[blockIdx.x] = acc;
}

// ------------------------------------------------- B/C: tiled, CHUNK-byte runs
// One tile = kBlockN rows of one expert.  Rows are walked in CHUNK-byte
// contiguous chunks, chunk index outermost -- exactly the order a TMA
// BLOCK_K=CHUNK tile load produces.
template <int CHUNK>
__global__ __launch_bounds__(kThreads, 1) void stream_tiled(const uint4 *__restrict__ src,
                                                            uint4 *__restrict__ sink) {
  constexpr int kVecPerChunk = CHUNK / 16;              // uint4 per row-chunk
  constexpr int kRowsPerPass = kThreads / kVecPerChunk; // rows served at once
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
    const long long base =
        ((long long)expert * kN + (long long)nblk * kBlockN) * kRowVec;
    // Unroll 4 chunks deep so one CTA keeps ~16 loads in flight per thread,
    // mirroring the real kernel's 12-stage k-block lookahead.  Issue order
    // stays chunk-major, exactly what the TMA tile load emits.
#pragma unroll 4
    for (int c = 0; c < kChunksPerRow; ++c) {
      const long long coff = (long long)c * kVecPerChunk + lane_vec;
#pragma unroll
      for (int p = 0; p < kPasses; ++p) {
        const long long row = lane_row + p * kRowsPerPass;
        accum(acc, ldg_nc(src + base + row * kRowVec + coff));
      }
    }
  }
  if (acc.x == 0xdeadbeefu) sink[blockIdx.x] = acc;
}

// ------------------------------------------------------------ D: row-major
// Same tiles, but every row is consumed in one fully contiguous 6144 B sweep.
__global__ __launch_bounds__(kThreads, 1) void stream_tiled_rowmajor(
    const uint4 *__restrict__ src, uint4 *__restrict__ sink) {
  constexpr int kRowVec = kK / 16;  // 384 uint4 per row
  const int num_tiles = kNumExperts * (kN / kBlockN);
  uint4 acc = make_uint4(0, 0, 0, 0);
  for (int tile = blockIdx.x; tile < num_tiles; tile += kNumSMs) {
    const int expert = tile / (kN / kBlockN);
    const int nblk = tile % (kN / kBlockN);
    const long long base =
        ((long long)expert * kN + (long long)nblk * kBlockN) * kRowVec;
#pragma unroll 4
    for (int r = 0; r < kBlockN; ++r) {
      const long long rbase = base + (long long)r * kRowVec;
#pragma unroll
      for (int v = 0; v < kRowVec; v += kThreads)
        if (v + (int)threadIdx.x < kRowVec)
          accum(acc, ldg_nc(src + rbase + v + threadIdx.x));
    }
  }
  if (acc.x == 0xdeadbeefu) sink[blockIdx.x] = acc;
}

template <typename F>
static double time_median_us(F launch, int warmup, int reps) {
  cudaEvent_t a, b;
  cudaEventCreate(&a);
  cudaEventCreate(&b);
  for (int i = 0; i < warmup; ++i) launch();
  cudaDeviceSynchronize();
  std::vector<double> s;
  s.reserve(reps);
  for (int i = 0; i < reps; ++i) {
    cudaEventRecord(a);
    launch();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, a, b);
    s.push_back(ms * 1000.0);
  }
  std::sort(s.begin(), s.end());
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  return s[s.size() / 2];
}

int main() {
  int dev = 0;
  CHECK(cudaGetDevice(&dev));
  cudaDeviceProp prop{};
  CHECK(cudaGetDeviceProperties(&prop, dev));
  int clk_sm = 0, clk_mem = 0, bus = 0, nsm = 0;
  CHECK(cudaDeviceGetAttribute(&clk_sm, cudaDevAttrClockRate, dev));
  CHECK(cudaDeviceGetAttribute(&clk_mem, cudaDevAttrMemoryClockRate, dev));
  CHECK(cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, dev));
  CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));

  uint4 *src = nullptr, *sink = nullptr;
  CHECK(cudaMalloc(&src, kBytes));
  CHECK(cudaMalloc(&sink, kNumSMs * sizeof(uint4)));
  CHECK(cudaMemset(src, 0x11, kBytes));
  CHECK(cudaMemset(sink, 0, kNumSMs * sizeof(uint4)));
  const long long n_vec = kBytes / 16;

  struct Row { const char *name; double us; };
  std::vector<Row> rows;

  rows.push_back({"A_contig",
                  time_median_us([&] { stream_contig<<<kNumSMs, kThreads>>>(src, n_vec, sink); }, 3, 15)});
  rows.push_back({"B_tile_bk128",
                  time_median_us([&] { stream_tiled<128><<<kNumSMs, kThreads>>>(src, sink); }, 3, 15)});
  rows.push_back({"C_tile_bk256",
                  time_median_us([&] { stream_tiled<256><<<kNumSMs, kThreads>>>(src, sink); }, 3, 15)});
  rows.push_back({"D_tile_rowmajor",
                  time_median_us([&] { stream_tiled_rowmajor<<<kNumSMs, kThreads>>>(src, sink); }, 3, 15)});
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());

  // Theoretical peak from the reported memory clock and bus width (HBM: DDR).
  const double peak_tbs = 2.0 * (double)clk_mem * 1e3 * (double)(bus / 8) / 1e12;

  std::printf("{\n");
  std::printf("  \"device\": \"%s\",\n", prop.name);
  std::printf("  \"sm_count\": %d,\n", nsm);
  std::printf("  \"sm_clock_khz\": %d,\n", clk_sm);
  std::printf("  \"mem_clock_khz\": %d,\n", clk_mem);
  std::printf("  \"bus_width_bits\": %d,\n", bus);
  std::printf("  \"theoretical_peak_tb_s\": %.4f,\n", peak_tbs);
  std::printf("  \"bytes_read\": %lld,\n", kBytes);
  std::printf("  \"reference_bm16_2sm\": {\"us\": 126.656, \"read_bytes\": 815190016, "
              "\"read_tb_s\": 6.436, \"pct_of_ncu_peak_sustained\": 83.918},\n");
  std::printf("  \"streams\": [\n");
  for (size_t i = 0; i < rows.size(); ++i) {
    const double tbs = (double)kBytes / (rows[i].us * 1e-6) / 1e12;
    std::printf("    {\"name\": \"%s\", \"us\": %.3f, \"read_tb_s\": %.4f, "
                "\"pct_of_theoretical_peak\": %.3f}%s\n",
                rows[i].name, rows[i].us, tbs, 100.0 * tbs / peak_tbs,
                i + 1 == rows.size() ? "" : ",");
  }
  std::printf("  ]\n}\n");

  CHECK(cudaFree(src));
  CHECK(cudaFree(sink));
  return 0;
}
