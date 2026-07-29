# Task 08 build and final-binary evidence

## Stock

The current-source stock DeepGEMM package `_C.so` hashes to
`ff0c4707948ba260826499514e505634eb0f081de89b8fd280139687667ee6a5`.
Its exact M4096/N4096/K6144 compiled-NK source hashes to
`228246c5d9d0d9fde1fa14d0ad0e1e7f8c590724aa7530c361dd23bf040b8d8b`
and cubin to
`f3a323ade4c7a17fc905fe58c723c44a63ac24bb3e8613e140ace92f151bb3ce`.

Graph geometry is grid `[148,1,1]`, block `[256,1,1]`, cluster `[2,1,1]`.
The exact stock binary contains 16 group-2 PTX MMA instructions, 32
`UTCQMMA.2CTA`, group-2 TMEM metadata, TMA/mbarrier markers, and zero
stack/local usage. PDL=true is a runtime launch attribute and does not mutate
the cubin.

## B1: CUTLASS 4.2.1 two-SM packed-scale GEMM

Pinned CUTLASS commit:
`f3fde58372d33e9a5650ba7b80fc48b3b49d40c8`.

- source SHA256:
  `88db3b9e355e7e5874afad5ca0d7fef0d0f66c705215ac70066b538ab01d6f7c`;
- builder SHA256:
  `2bda7e9932c9d086e303569a4f79f30a7751006fb8b184613e8be2f0a5202665`;
- build fingerprint:
  `a4ab867c064636314c8745433d20f169d22a806ba4b3c88d8441ed81ced2d1d0`;
- linked module SHA256:
  `2d7981463e1db5368443c6bf7788a955a5e499391a449a25715932626436bdb7`.

The bounded portfolio contains only `128x128x128` and `128x256x128` per-CTA
tiles, static cluster `2x1x1`. Both are bitwise-correct and graph-live. The
selected final timing tile is 128x256; its graph is grid `[32,16,1]`, block
`[256,1,1]`, cluster `[2,1,1]`.

The linked module's retained PTX/SASS/ELF evidence contains:

| Proof | Count |
| --- | ---: |
| PTX `tcgen05.mma...cta_group::2` | 12 |
| PTX `tcgen05.alloc.cta_group::2` | 2 |
| SASS `UTCQMMA.2CTA` | 24 |
| PTX TMA markers | 20 |
| PTX mbarrier markers | 152 |
| PTX CLC markers | 18 |
| two-SM TMEM ELF attributes | 2 |

CUTLASS is launched with `launch_with_pdl=true`. It consumes packed int32
UE8M0 scales directly and performs no external transform, transpose,
workspace, helper launch, allocation, or output conversion.

## B2: two-SM gated-dual GEMM + SwiGLU

The staged host extension hashes to
`cb4d25eaa662581a170a5d22410f4866196e3f1331d9dda4f26579ed11fea0fd`.
The generated Task 08 wrapper source hashes to
`edfcc9c9144d7ded447fc26b7a9cac01ac341f62f9143ddb58ab9a931fe9628f`
and its final cubin to
`aecbab1be902e274a32a5584cdb446b365e86dbd90a5bee0e37d30e741cae39a`.

The exact-instantiation PTX hashes to
`3832b7cd9d13e97866d9b173a2d2b29fed70b5216cb6a0951d704ec578e1f025`
and contains 32 group-2 MMA, one group-2 TMEM allocation, 17 TMA and 37
mbarrier markers. Final SASS contains 64 `UTCQMMA.2CTA`; ELF contains
two-CTA/two-SM TMEM attributes and resource evidence reports zero stack/local
usage.

The live graph has one kernel at grid `[148,1,1]`, block `[256,1,1]`,
cluster `[2,1,1]`. The implementation uses separate gate/up B streams and
disjoint TMEM accumulator regions, reuses A, performs the stock BF16
round-trip semantics in registers, applies unclamped SwiGLU in FP32, and
stores BF16 N2048 directly.

All CUDA compilation, graph execution, disassembly and PTX compilation used
the campaign scheduler wrapper and task-local caches. Nsight tools were
identified and hashed but not executed; paired timing left no concrete
profiler question.
