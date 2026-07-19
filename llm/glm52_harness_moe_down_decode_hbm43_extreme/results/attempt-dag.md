# Attempt DAG — glm52 moe_down_proj_decode HBM43 extreme (Round 0)

Nodes are attempts; edges are "informed by". Each attempt lists what changed, the
authoritative/measured result, and the decision taken.

```
A0 seed (hbm40 Triton pack + masked DeepGEMM, disable_ue8m0_cast=True)
│     idle 3-gate: M16 31.256us/41.00%, M32 31.280us/41.71%; correct; win/win
│     -> reproduces published seed; baseline locked. Below 43%.
│
├─> A1 profiling decomposition (no code change)
│     run()=2 kernels; GEMM floor 28.34us; pack 2.67us; gap 0.2us
│     NCU: pack waves 0.65, DRAM 0.26%, 786KB ws L2-absorbed -> latency/wave bound
│     -> M16 pack+gap budget for 43% = 1.438us (binding). Hypothesis: native pack may cut it.
│
├─> A2 native CUDA pack, warp-per-run int4 broadcast + grid-stride activation (tpb256/split1)
│     byte-identical to helper (both shapes); correct calc_diff=0; multi-swap 12 layers OK
│     idle 3-gate: M16 31.248us/41.01%, M32 31.280us/41.71%  == seed (no gain)
│     pack-only ~2.64us  ~= Triton 2.67us
│     -> native pack does NOT beat seed. Why? -> A3, A4
│
├─> A3 geometry sweep from A2 (12 combos: tpb{64,128,256,512} x split{1,2,4})
│     pack floor geometry-INSENSITIVE ~2.59-2.64us; split=1 best; none reaches 43%
│     NCU(A2): waves 0.18, warps 17% -> ~1536 runs can't fill B200 (single partial wave)
│     -> floor is not geometry; test whether it is the 786KB broadcast write -> A4
│
├─> A4 compact-pack floor test (diagnostic; writes 22KB, no 786KB broadcast)
│     still 2.37us (M16) / 2.53us (M32) -- removing broadcast saves <=0.26us
│     -> floor is fixed launch/drain + cold-scale-read latency, NOT write volume.
│        => compact-scale DeepGEMM interface would also miss the 1.438us budget
│           (and breaks byte-identity). Ruled out.
│
├─> A5 GEMM characterization (NCU, no change; preserved path)
│     waves=1, warps 12.4%, ~60% DRAM -- tiny-M occupancy-limited; DeepGEMM tuned kernel
│     -> no cheaply-recoverable GEMM headroom nameable; replacement out of scope.
│
└─> TERMINAL: evidence-backed NO-GO (AC-6.2)
      T_gemm_floor(28.34) + T_pack_achievable(>=2.37) > 29.806us (M16 ceiling)
      Codex review: NO_GO_SOUND. Ship A0 (seed) as best correct candidate.
```

## Rejected / not-pursued (with reason)
- split>1 sub-run geometries (A3): slower (more overhead, less efficient int4 stores).
- Fuse pack into GEMM to remove the gap: gap is only ~0.2 us — not the lever.
- CUDA Graph / persistent launcher (DEC-1): metric is device-kernel span; it excludes
  host dispatch, so graphs don't reduce it. Persistence also risks statelessness.
- Compact-scale DeepGEMM interface (A4, DEC-2): saves ≤0.26 µs AND breaks byte-identity.
- Replace masked DeepGEMM GEMM: out of scope; no NCU-named recoverable headroom (A5).
