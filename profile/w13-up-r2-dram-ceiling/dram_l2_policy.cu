// GLM-5.2 fused W13 decode, round-2 "up" track -- L2 cache-policy probe.
//
// Chain of measured facts on this host (all four-lane probes, same discipline):
//   theoretical peak                                       7.6723 TB/s
//   W13 B-tile read stream alone, MLP >= 32                 88.15% of peak
//   the same stream + the mandatory 4.19 MB epilogue writes  83.93% of peak
//   standing BM16 two-SM kernel, NCU                         83.92% of peak
//   burst granularity 128 -> 256 -> 512 B                   <= 1 pt (closed)
//
// The read-only ceiling and the read+write number bracket the kernel exactly,
// so the whole residual 4.2 points is HBM read/write turnaround caused by the
// operator's own output.  The write bytes themselves are 0.52% of traffic yet
// cost 5.63 us of 125.06 us (4.7%) -- a ~9x disproportionate penalty.
//
// PREDECLARED HYPOTHESIS U-H2 ("l2sep"):
//   The 805 MB weight read stream has zero reuse and evicts the epilogue's
//   dirty D lines from L2 almost immediately, so 4.19 MB of stores are drained
//   to DRAM finely interleaved with the read stream instead of in bursts.
//   Marking the zero-reuse read stream evict_first / no_allocate (and/or the
//   store stream evict_last) should let D survive in L2 and be written back in
//   larger, less frequent bursts, recovering part of the 5.63 us.
//
//   Both directions are expressible in the real kernel: TMA loads and TMA
//   stores take an .L2::cache_hint policy operand, so a positive result here is
//   directly implementable in the DeepGEMM named W13 entry with no ABI, output,
//   or graph-topology change.
//
//   If no policy recovers meaningful time, the turnaround cost is irreducible
//   and the standing candidate is at the machine limit for this operator.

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
static constexpr int kSlab = 1024;
static constexpr int kStoreRows = 16;
static constexpr int kNumSMs = 148;
static constexpr int kThreads = 256;
static constexpr long long kBytes = (long long)kNumExperts * kN * kK;
static constexpr long long kDBytes = (long long)kNumExperts * kSlab * kN * 2;

enum LdPolicy { LD_NORMAL = 0, LD_EVICT_FIRST = 1, LD_EVICT_LAST = 2 };
enum StPolicy { ST_NORMAL = 0, ST_EVICT_LAST = 1, ST_EVICT_FIRST = 2 };

struct __align__(32) vec32 { unsigned int x[8]; };

template <int P>
__device__ __forceinline__ vec32 ldg(const vec32 *p) {
  vec32 v;
  // ptxas on sm_100 accepts .L2::evict_* only on 32-byte accesses (.v8.b32 /
  // .v4.b64), so every arm below uses the identical .v8.b32 instruction shape
  // and differs only in the eviction-priority modifier.
  if constexpr (P == LD_EVICT_FIRST)
    asm volatile("ld.global.nc.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v.x[0]), "=r"(v.x[1]), "=r"(v.x[2]), "=r"(v.x[3]),
                   "=r"(v.x[4]), "=r"(v.x[5]), "=r"(v.x[6]), "=r"(v.x[7])
                 : "l"(p) : "memory");
  else if constexpr (P == LD_EVICT_LAST)
    asm volatile("ld.global.nc.L2::evict_last.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v.x[0]), "=r"(v.x[1]), "=r"(v.x[2]), "=r"(v.x[3]),
                   "=r"(v.x[4]), "=r"(v.x[5]), "=r"(v.x[6]), "=r"(v.x[7])
                 : "l"(p) : "memory");
  else
    asm volatile("ld.global.nc.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v.x[0]), "=r"(v.x[1]), "=r"(v.x[2]), "=r"(v.x[3]),
                   "=r"(v.x[4]), "=r"(v.x[5]), "=r"(v.x[6]), "=r"(v.x[7])
                 : "l"(p) : "memory");
  return v;
}

template <int P>
__device__ __forceinline__ void stg(vec32 *p, const vec32 &v) {
  if constexpr (P == ST_EVICT_LAST)
    asm volatile("st.global.L2::evict_last.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :: "l"(p), "r"(v.x[0]), "r"(v.x[1]), "r"(v.x[2]), "r"(v.x[3]),
                    "r"(v.x[4]), "r"(v.x[5]), "r"(v.x[6]), "r"(v.x[7]) : "memory");
  else if constexpr (P == ST_EVICT_FIRST)
    asm volatile("st.global.L2::evict_first.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :: "l"(p), "r"(v.x[0]), "r"(v.x[1]), "r"(v.x[2]), "r"(v.x[3]),
                    "r"(v.x[4]), "r"(v.x[5]), "r"(v.x[6]), "r"(v.x[7]) : "memory");
  else
    asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :: "l"(p), "r"(v.x[0]), "r"(v.x[1]), "r"(v.x[2]), "r"(v.x[3]),
                    "r"(v.x[4]), "r"(v.x[5]), "r"(v.x[6]), "r"(v.x[7]) : "memory");
}

__device__ __forceinline__ void accum(vec32 &a, const vec32 &v) {
#pragma unroll
  for (int i = 0; i < 8; ++i) a.x[i] += v.x[i];
}

template <int LP, int SP, bool kStore, int UNROLL>
__global__ __launch_bounds__(kThreads, 1) void tiled(const vec32 *__restrict__ src,
                                                     vec32 *__restrict__ dst,
                                                     vec32 *__restrict__ sink) {
  constexpr int kVecPerChunk = 128 / 32;  // 128 B runs, as TMA emits today
  constexpr int kRowsPerPass = kThreads / kVecPerChunk;
  constexpr int kPasses = kBlockN / kRowsPerPass;
  constexpr int kChunksPerRow = kK / 128;
  constexpr int kRowVec = kK / 32;
  constexpr int kDRowVec = kN * 2 / 32;
  constexpr int kDTileVec = kBlockN * 2 / 32;

  const int lane_row = threadIdx.x / kVecPerChunk;
  const int lane_vec = threadIdx.x % kVecPerChunk;
  const int num_tiles = kNumExperts * (kN / kBlockN);

  vec32 acc{};
  for (int tile = blockIdx.x; tile < num_tiles; tile += kNumSMs) {
    const int expert = tile / (kN / kBlockN);
    const int nblk = tile % (kN / kBlockN);
    const long long base = ((long long)expert * kN + (long long)nblk * kBlockN) * kRowVec;
#pragma unroll UNROLL
    for (int c = 0; c < kChunksPerRow; ++c) {
      const long long coff = (long long)c * kVecPerChunk + lane_vec;
#pragma unroll
      for (int p = 0; p < kPasses; ++p)
        accum(acc, ldg<LP>(src + base + (long long)(lane_row + p * kRowsPerPass) * kRowVec + coff));
    }
    if constexpr (kStore) {
      const long long dbase =
          ((long long)expert * kSlab) * kDRowVec + (long long)nblk * kDTileVec;
      const int t = threadIdx.x;
      if (t < kStoreRows * kDTileVec) {
        const int r = t / kDTileVec, v = t % kDTileVec;
        stg<SP>(dst + dbase + (long long)r * kDRowVec + v, acc);
      }
    }
  }
  if (acc.x[0] == 0xdeadbeefu) sink[blockIdx.x] = acc;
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

struct Row { const char *name; double us; };

int main() {
  int dev = 0; CHECK(cudaGetDevice(&dev));
  int clk_mem = 0, bus = 0;
  CHECK(cudaDeviceGetAttribute(&clk_mem, cudaDevAttrMemoryClockRate, dev));
  CHECK(cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, dev));
  const double peak_tbs = 2.0 * (double)clk_mem * 1e3 * (double)(bus / 8) / 1e12;

  vec32 *src = nullptr, *dst = nullptr, *sink = nullptr;
  CHECK(cudaMalloc(&src, kBytes));
  CHECK(cudaMalloc(&dst, kDBytes));
  CHECK(cudaMalloc(&sink, kNumSMs * sizeof(vec32)));
  CHECK(cudaMemset(src, 0x11, kBytes));
  CHECK(cudaMemset(dst, 0, kDBytes));
  CHECK(cudaMemset(sink, 0, kNumSMs * sizeof(vec32)));

  std::vector<Row> rows;
#define RUN(NAME, LP, SP, S, U)                                                \
  rows.push_back({NAME, time_median_us([&] {                                   \
    tiled<LP, SP, S, U><<<kNumSMs, kThreads>>>(src, dst, sink); }, 3, 15)})
  // U=16 gives 32 outstanding 32 B loads per thread (1024 B/thread in flight),
  // past the measured MLP saturation point; U=8 brackets it from below.
  RUN("read_only_ceiling_u8",           LD_NORMAL,       ST_NORMAL,      false, 8);
  RUN("read_only_ceiling_u16",          LD_NORMAL,       ST_NORMAL,      false, 16);
  RUN("baseline_rw",                    LD_NORMAL,       ST_NORMAL,      true,  16);
  RUN("ld_evict_first",                 LD_EVICT_FIRST,  ST_NORMAL,      true,  16);
  RUN("ld_evict_last_control",          LD_EVICT_LAST,   ST_NORMAL,      true,  16);
  RUN("st_evict_last",                  LD_NORMAL,       ST_EVICT_LAST,  true,  16);
  RUN("ld_evict_first_st_evict_last",   LD_EVICT_FIRST,  ST_EVICT_LAST,  true,  16);
  RUN("ld_evict_last_st_evict_last",    LD_EVICT_LAST,   ST_EVICT_LAST,  true,  16);
  RUN("st_evict_first",                 LD_NORMAL,       ST_EVICT_FIRST, true,  16);
#undef RUN
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());

  const double base_us = rows[2].us;
  std::printf("{\n  \"theoretical_peak_tb_s\": %.4f,\n  \"read_bytes\": %lld,\n"
              "  \"epilogue_write_bytes\": %lld,\n"
              "  \"reference_bm16_2sm_ncu\": {\"us\": 126.656, \"pct_peak_read\": 83.918},\n"
              "  \"rows\": [\n",
              peak_tbs, kBytes,
              (long long)kNumExperts * (kN / kBlockN) * kStoreRows * kBlockN * 2);
  for (size_t i = 0; i < rows.size(); ++i) {
    const double tbs = (double)kBytes / (rows[i].us * 1e-6) / 1e12;
    std::printf("    {\"name\": \"%s\", \"us\": %.3f, \"read_tb_s\": %.4f, "
                "\"pct_peak\": %.3f, \"speedup_vs_baseline_rw\": %.5f}%s\n",
                rows[i].name, rows[i].us, tbs, 100.0 * tbs / peak_tbs,
                base_us / rows[i].us, i + 1 == rows.size() ? "" : ",");
  }
  std::printf("  ]\n}\n");
  CHECK(cudaFree(src)); CHECK(cudaFree(dst)); CHECK(cudaFree(sink));
  return 0;
}
