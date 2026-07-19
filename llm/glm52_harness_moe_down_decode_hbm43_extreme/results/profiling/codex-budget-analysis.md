**FEASIBILITY**

43% on both shapes is possible only if the pack path is brought close to a best-case small-kernel floor. The binding M=16 budget is:

```text
target pack+gap <= 1.438 us
current pack+gap = 2.672 + 0.22 = 2.896 us
required saving ~= 1.46 us
```

A hand-written CUDA/CuTe kernel can plausibly beat the Triton pack by roughly `1.5x-2.0x` because the current kernel is not bandwidth limited: `dram_throughput=0.26%`, SM throughput only ~5%, and the useful work is tiny. The likely achievable range is:

```text
good custom CUDA pack:       ~1.1-1.6 us device span
plus inter-kernel gap:       ~0.15-0.25 us
total pack+gap:              ~1.25-1.85 us
```

So 43% is feasible but marginal for M=16. I would call it a real campaign target, not a guaranteed win.

44% is not realistic by only shrinking this pack while preserving the separate DeepGEMM launch:

```text
M=16 44% budget pack+gap <= 0.760 us
```

That is below a credible separate-kernel launch/drain floor for this amount of work on B200. Hitting 44% likely requires eliminating the pack kernel, changing the DeepGEMM scale interface, or making the pack persistent/fused.

A reasonable irreducible floor estimate for a separate tiny B200 device kernel in this harness is:

```text
launch/drain/scheduling floor: ~0.8-1.1 us
minimal actual pack work:      ~0.25-0.45 us
inter-kernel gap:              ~0.15-0.25 us
credible total floor:          ~1.2-1.8 us
aggressive best case:          ~1.0-1.2 us
```

That puts 43% barely inside reach and 44% outside reach for M=16.

**GEOMETRY**

Use a single custom CUDA kernel, not Triton, with two logical phases:

```text
phase A: pack compact scales
  x_scale: produce xs[8,128,4]
  w_scale: produce compact_w[8,48,4] = 1536 int32 values

phase B: broadcast compact_w into ws[8,6144,4]
  for each e,k4,nb:
    store compact_w[e,nb,k4] to ws[e, nb*128 : nb*128+127, k4]
```

Most likely geometry:

```text
block size:        128 or 256 threads
grid:              enough CTAs to exceed one full resident wave, target 3k-6k CTAs if CTA work is tiny
preferred split:   CTA owns one or two 128-int broadcast runs
store pattern:     vectorized 128-bit stores, int4 per thread where aligned
threads/run:       32 threads per 128-int run, each thread writes 4 contiguous int32 as int4
```

For weight broadcast, the natural mapping is:

```text
one warp handles one (e, nb, k4) run of 128 int32
lane l stores ws[e, nb*128 + 4*l : nb*128 + 4*l+3, k4]
```

There are only:

```text
8 * 48 * 4 = 1536 broadcast runs
```

So one warp per run gives 1536 warps, or 384 CTAs at 4 warps/CTA. That may still be too small. To improve launch drain and scheduler fill, use smaller independent work units only if overhead does not dominate:

```text
option 1: 4 warps/CTA, 384 CTAs
  clean and efficient stores
  may underfill resident wave

option 2: 2 warps/CTA, 768 CTAs
  better CTA-level distribution
  still reasonable overhead

option 3: 1 warp/CTA, 1536 CTAs
  best grid fill
  higher CTA overhead, but work is latency dominated anyway
```

Given the current Triton grid is already 1536 blocks x 128 threads yet reports only `waves_per_multiprocessor=0.65`, the relevant NCU definition is likely resident-block-slot quantization, not simply `blocks >= SMs`. A custom kernel should avoid bloated 128-thread CTAs doing little work. I would test:

```text
variant A: 1536 CTAs x 32 threads, one warp per broadcast run
variant B: 768 CTAs x 64 threads, two runs per CTA
variant C: 384 CTAs x 128 threads, four runs per CTA
variant D: 3072 CTAs x 32 threads, split each 128-row run into two 64-row half-runs
```

Variant D may improve wave fill but doubles compact-value use and CTA scheduling. It is worth testing because the current kernel is not bandwidth bound.

Precomputing `compact_w[8,48,4]` is useful, but not in shared memory globally because CTAs cannot share it. Good choices:

```text
within CTA:
  load one w_scale group of 4 f32
  extract exponent bytes
  pack to uint32 in a register
  immediately broadcast-store that value

for x_scale:
  separate small branch/path in same kernel
  enough CTAs or warps to cover xs[8,128,4] with coalesced stores
```

Do not spend much effort reducing reads. Reads are tiny. The only store that matters is the 786 KB `ws`, and even that is L2-absorbed. The main goal is minimizing instruction count and launch/scheduler drain.

Pseudocode geometry:

```cpp
run_id = global_warp_id;  // 0..1535 for weight broadcast
e  = run_id / (48 * 4);
r  = run_id % (48 * 4);
nb = r / 4;
k4 = r % 4;

uint32 p = pack4_exp_bytes(w_scale[e, nb, 4*k4 : 4*k4+3]);

int n0 = nb * 128;
int lane = threadIdx.x % 32;

// each lane writes 4 contiguous int32
int4 v = make_int4(p, p, p, p);
store_int4(&ws[e, n0 + 4*lane, k4], v);
```

For `xs`, either dedicate the first `8*128*4 = 4096` scalar outputs to a grid-stride loop or assign additional warps after the weight runs. Its 16 KB output is not the binding piece.

**LAUNCH_FLOOR_RISK**

Yes, there is a serious risk that no separate pack geometry hits `1.44 us` pack+gap for M=16.

The current pack is already doing almost no DRAM work:

```text
dram read ~= 94 KB
dram write = 0 by NCU DRAM accounting
L2-absorbed logical ws write ~= 786 KB
SM throughput ~= 5%
```

That means optimization is fighting fixed costs:

```text
kernel launch/device scheduling
CTA issue and drain
partial-wave/tail quantization
L2 write allocation / writeback behavior
inter-kernel dependency gap before GEMM
```

If a tight CUDA kernel lands at:

```text
pack span >= 1.3 us
gap ~= 0.18-0.22 us
```

then M=16 misses 43%. That is a plausible outcome. The campaign should treat `<=1.44 us pack+gap` as an empirical threshold, not an assumption.

**ALTERNATIVES**

Most promising alternative: change the DeepGEMM entry to accept compact weight scale layout:

```text
current ws:      [8,6144,4] int32 = 786 KB, broadcasted across 128 rows
compact ws:      [8,48,4] int32 = 6 KB
```

Then the DeepGEMM kernel computes:

```text
nb = n / 128
scale = compact_ws[e, nb, k4]
```

instead of loading from the broadcasted `n`-major scale tensor. This removes nearly all pack output and makes the pack tiny:

```text
xs:          16 KB
compact ws:  6 KB
```

That is the cleanest path to 44% and makes 43% robust.

Risk:

```text
byte-identity risk: low for GEMM numerics if the exact same packed int32 is consumed
layout/API risk: medium-high because it changes DeepGEMM scale addressing assumptions
statelessness risk: low if compact scale is an explicit input/output buffer
maintenance risk: medium because it forks or extends a lower-level DeepGEMM path
```

Second alternative: fuse packing into the DeepGEMM prologue. This can preserve external semantics but is more invasive. It avoids a launch and avoids the 786 KB broadcast, but risks disturbing the carefully tuned masked grouped GEMM schedule.

Risk:

```text
performance risk: medium-high
correctness risk: medium
maintenance risk: high
```

Third alternative: persistent resident helper kernel. This can remove ordinary launch overhead, but it is awkward for a stateless harness and CUDA graph workflow.

Risk:

```text
byte-identity risk: low
statelessness risk: high
integration risk: high
debug/profiling risk: high
```

CUDA graph replay caching may reduce host launch overhead, but your metric is CUPTI device-kernel span plus inter-kernel gap. It will not eliminate the separate device kernel’s own execution/drain floor. It helps less than changing the scale interface.

**DECISION_RULE**

Use this rule:

```text
1. Implement the best separate CUDA pack kernel.
2. Measure pack span, inter-kernel gap, and e2e on both M=16 and M=32 with the same cold-L2 CUPTI span protocol.
3. Declare hard target met only if:
   M=16 pack+gap <= 1.438 us and e2e <= 29.806 us
   M=32 pack+gap <= 2.022 us and e2e <= 30.342 us
   across repeated runs, not just best case.
```

Evidence-backed no-go for pack-only if either condition holds:

```text
best custom CUDA pack+gap for M=16 >= 1.55 us after geometry sweep
or
pack span bottoms out around >=1.30 us while gap remains >=0.18 us
```

At that point, stop spending budget on pack geometry. The data would show a fixed-cost floor. Move to the compact DeepGEMM scale interface, because it attacks the actual structural waste: materializing a 786 KB broadcast tensor to communicate only 6 KB of unique weight scale information.
