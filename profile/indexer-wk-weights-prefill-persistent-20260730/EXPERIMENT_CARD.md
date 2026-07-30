# Experiment card

## Frozen boundary

- Leaf: BF16 `x[4096,6144] @ weight[160,6144].T -> kw[4096,160]`.
- Complete region: stock/candidate WK projection, split `key=kw[:,:128]` and
  `weights_raw=kw[:,128:]`, fused K LayerNorm/interleaved-RoPE/FP8 quant/page-64
  store, and FP32 head gates.
- Unchanged branch: BF16 WQ-B and fused Q preparation retain the production
  alternate/current stream dependencies.
- Production mode: eager. PCG/BCG graph performance is non-promotional because
  DP attention and DeepEP disable prefill graphs; graph liveness is still a
  required semantic check.

## Baseline model

- GEMM work: `2 * 4096 * 160 * 6144 = 8,053,063,680` FLOPs.
- BF16 traffic lower bound, excluding cache effects:
  `x=50,331,648 B`, `weight=1,966,080 B`, `output=1,310,720 B`.
- A 128x128 mainloop exposes only `32 * 2 = 64` output tiles; 128x64 exposes
  `32 * 3 = 96`. Both underfill a 148-SM B200 before tail and dependency costs.
- The mandatory activation-first `128x32` persistent route exposes
  `32 * 5 = 160` logical work tiles, or 1.081 tiles per B200 SM. Runtime grid
  inspection and cubin CLC metadata must still prove that the compiler emitted
  the intended persistent scheduler.
- Task 11 terminal commit
  `b14aac5a88d7204819dcb0f85f50757c81e20e54` found that its weight-first
  `128x32` collective failed exact BF16 equality and had a directionally slower
  selected kernel than the combined stock projection kernels. It is therefore
  read-only negative evidence, not a Task-13 binary.
- The historical stock capture launched 128 CTAs, used 255 registers and about
  224,760 B shared memory per CTA, reached only 0.865 waves, and reported
  38.81% SM / 41.83% DRAM throughput. Those profiler percentages diagnose
  underfilled residency; they are not a latency claim on the current checkout.
- Split-K/stream-K is admissible only if a current baseline confirms that
  increasing independent K work outweighs workspace, reduction, and launch
  cost. Two FP32 partials would add at least 5,242,880 B of partial-output
  writes before reduction, plus reads and the final BF16 store. Because the
  `128x32` route already supplies more than one logical tile per SM, B3 is
  initially rejected by this model and will be opened only by contradictory
  current profiler evidence.

## Bounded portfolio

At most five measured binaries/identities are allowed:

1. `A0 stock identity`: same-process stock reference through the V2 runner; no
   candidate binary and forced non-win.
2. `B1 task11_collective_m4096`: ineligible and not built. Task 11 had no
   correct collective to reuse, and the dependency rule forbids independently
   repeating its failed weight-first route.
3. `B2 persistent_clc`: genuine SM100 persistent tile scheduler / CLC route,
   chosen to expose at least one full device wave for skinny N.
4. `B3 stream_k`: built only if the current measured underfill model predicts
   a net win after explicit reduction traffic and launch cost.
5. `B4 refinement`: either projection-plus-consumer epilogue fusion or exactly
   one Nsys/NCU-justified change to the best prior binary.

Legacy TGV, FlashInfer backend sweeps, plain `torch.mm`, K-before-Q, and
single-stream scheduling are closed negative routes and will not be rerun.

## Promotion checks

- Exact shape/dtype/layout and current production symbol reachability.
- Projection tolerance plus anomaly diagnostics; exact Q preparation; FP32
  gate tolerance; byte-exact full K cache against stock under two cache poisons.
- Changed-input replay, input immutability, stable ownership/pointers, fail-
  closed unsupported ABI, and independent stock/candidate graph liveness.
- Three independent same-process series, at least 50 pairs each. In every
  series, pooled, order-balanced, AB-median, and BA-median speedups must all be
  at least 1.03x for both leaf and complete eager region.
- Exact measured cubin proof: kernel identity, grid/block/cluster, CLC, PTX
  `tcgen05` intent, SASS `UTCQMMA` truth, TMEM/TMA instructions, registers,
  shared memory, stack/local/spills, and instruction counts.
- Nsys must show equal event counts and the same ordered non-target kernels
  after replacing only WK. NCU is limited to named questions about underfill,
  wait states, memory traffic, or the chosen scheduler.
