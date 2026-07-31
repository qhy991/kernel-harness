"""Independent attainable-bandwidth probe for the fused kernel's exact access pattern.

Never divide a kernel's bytes by its own achieved bandwidth to claim a ceiling.  This
runs a *different* kernel with the SAME footprint and the SAME access shape (read two
bf16 [M,K] tensors, write one bf16 [M,K] and one fp8 [M,K]) but with no reduction, no
barrier and no second pass, so the number it returns is what the memory system will
give this address stream — the honest denominator for "how much of the gap is
structure rather than DRAM".
"""
from __future__ import annotations
import importlib.util, sys, json
from pathlib import Path
import torch
from torch.profiler import ProfilerActivity, profile
from torch.utils.cpp_extension import load_inline

_REPO = Path(__file__).resolve().parents[3]
def _load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
bench = _load("_grb", _REPO / "work/norm_quant_gate_prefill/graph_region_bench.py")

SRC = r'''
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
// One pass, no reduction, no barrier: the same bytes and the same 16B/16B/16B/8B
// per-thread access shape as the fused kernel.
template <int ROWS>
__global__ __launch_bounds__(ROWS * 64) void probe(
    const __nv_bfloat16* __restrict__ a, __nv_bfloat16* __restrict__ b,
    __nv_fp8_e4m3* __restrict__ q, int M) {
  const int t0 = threadIdx.x % 64, rib = threadIdx.x / 64;
  const int row = blockIdx.x * ROWS + rib;
  if (row >= M) return;
  const long base = (long)row * 6144 + t0 * 8;
#pragma unroll
  for (int k = 0; k < 12; ++k) {
    const long off = base + k * 512;
    int4 av = *reinterpret_cast<const int4*>(a + off);
    int4 bv = *reinterpret_cast<const int4*>(b + off);
    const __nv_bfloat16 *ab = reinterpret_cast<const __nv_bfloat16*>(&av);
    const __nv_bfloat16 *bb = reinterpret_cast<const __nv_bfloat16*>(&bv);
    __nv_bfloat16 ob[8]; uint2 qb;
    auto* op = reinterpret_cast<__nv_fp8x2_storage_t*>(&qb);
#pragma unroll
    for (int j = 0; j < 8; ++j) ob[j] = __float2bfloat16(__bfloat162float(ab[j]) + __bfloat162float(bb[j]));
#pragma unroll
    for (int j = 0; j < 8; j += 2)
      op[j >> 1] = __nv_cvt_float2_to_fp8x2(
          make_float2(__bfloat162float(ob[j]), __bfloat162float(ob[j + 1])), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<int4*>(b + off) = *reinterpret_cast<const int4*>(ob);
    *reinterpret_cast<uint2*>(q + off) = qb;
  }
}
void run_probe(at::Tensor a, at::Tensor b, at::Tensor q, int64_t rows) {
  int M = a.size(0); auto st = at::cuda::getCurrentCUDAStream();
  if (rows == 1) probe<1><<<(M + 0) / 1, 64, 0, st>>>((const __nv_bfloat16*)a.data_ptr(), (__nv_bfloat16*)b.data_ptr(), (__nv_fp8_e4m3*)q.data_ptr(), M);
  else if (rows == 2) probe<2><<<(M + 1) / 2, 128, 0, st>>>((const __nv_bfloat16*)a.data_ptr(), (__nv_bfloat16*)b.data_ptr(), (__nv_fp8_e4m3*)q.data_ptr(), M);
  else probe<4><<<(M + 3) / 4, 256, 0, st>>>((const __nv_bfloat16*)a.data_ptr(), (__nv_bfloat16*)b.data_ptr(), (__nv_fp8_e4m3*)q.data_ptr(), M);
}
'''
ext = load_inline(name="bwprobe", cpp_sources="void run_probe(at::Tensor,at::Tensor,at::Tensor,int64_t);",
                  cuda_sources=SRC, functions=["run_probe"], extra_cuda_cflags=["-O3"], verbose=False)

dev = torch.device("cuda:0"); torch.cuda.set_device(dev)
K = 6144
out = []
for M in (1024, 2048, 4096):
    a = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
    b = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
    q = torch.empty(M, K, dtype=torch.float8_e4m3fn, device=dev)
    byts = M * K * 2 * 2 + M * K * 2 + M * K            # same model as leaf_bench
    for rows in (1, 2, 4):
        fn = lambda: ext.run_probe(a, b, q, rows)
        pool = torch.cuda.graph_pool_handle()
        g = bench.capture(fn, pool)
        flush = bench.Flusher(dev)
        for _ in range(5):
            flush(); g.replay()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            for _ in range(40):
                flush(); g.replay()
            torch.cuda.synchronize()
        us = sum(e.self_device_time_total for e in p.key_averages()
                 if e.self_device_time_total > 0 and "FillFunctor<signed char>" not in e.key) / 40
        tb = byts / (us * 1e-6) / 1e12
        out.append({"M": M, "rows": rows, "us": round(us, 3), "TBps": round(tb, 3)})
        print(f"M={M:5d} rows={rows}  probe={us:7.2f}us  {tb:.2f} TB/s   ({byts/1e6:.0f} MB)")
Path("/home/qinhaiyan/glm52-fusion-goal-runs/tasks/norm_quant_gate_prefill/evidence/bw_probe.json").write_text(json.dumps(out, indent=2))
