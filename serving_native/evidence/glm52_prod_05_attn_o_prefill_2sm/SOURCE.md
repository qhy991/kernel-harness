# Task 05 source and binary provenance

## Repository and dependency identities

- Kernel-Harness campaign base:
  `a648060c502f2ebcdb2126af7ed6f33e49a46cc3`.
- SGLang campaign base:
  `0a723222cf653758dcf5ad677453b226f1981444`.
- current production DeepGEMM source:
  `731e7c7a97d269e4b9f482ea18d0e709a948f293`.
- installed `sgl-deep-gemm`: 0.1.4; `_C.so` SHA256
  `0901459aa5687df50b030f1516d1de38afb24ed920d060583d932fb465f70a07`.
- pinned vendored CUTLASS: version 4.2.1, revision
  `f3fde58372d33e9a5650ba7b80fc48b3b49d40c8`, tree
  `5b393769cfb402384cb360823af13dd615ba1048`.

## Kernel-Harness source

Task 05 adds only serving-native workload/evidence infrastructure and
diagnostic candidates:

- `serving_native/workloads.py`: exact M4096 leaf, apply, and rank-local
  RowParallel boundaries.
- `serving_native/runner.py`: exact shared BF16/FP8/packed-scale tensors,
  production DeepGEMM worker policy, real TP1 RowParallel initialization,
  candidate preparation outside timing, and all three semantic graph lanes.
- `serving_native/contract_v2.py`: CUDA graph kernel cluster-dimension
  introspection.
- `serving_native/test_task05_prefill.py`, `selftest.py`, and `README.md`:
  structural and usage coverage.
- `profile/attn-o-prefill-two-sm-20260729/`: bounded DeepGEMM/CUTLASS source,
  build tools, correctness tools, disassembly tools, mechanism cards, and
  knowledge draft.
- this evidence directory and the new append-only knowledge entry.

No testbench oracle, timer, generated task definition, existing knowledge
entry, or legacy source was edited.

## SGLang source

No SGLang runtime, model, quantizer, linear layer, DeepGEMM wrapper, graph
backend, dispatcher, registry, or default changed. The task SGLang branch
adds only `docs/glm52_task05_attn_o_prefill_2sm.md`, committed as
`02813f8f3ca592f7065a3a5f71d87d3f281670cf`. Production runtime is therefore
byte-for-byte stock at the campaign base.

## Current-source stock reproduction

The reached runtime JIT source and the independent current-source overlay both
have SHA256:

`c4abf34ff496c7ba655ab5fb3b30ddcfca5efe33142d7f14efe349946bc4dd2c`.

The runtime cubin SHA256 is
`c1067023082d38ebbf82499d3061695e56131763aaa21989b3fe2b468a054c83`;
the independent overlay cubin SHA256 is
`ac6589d6f798426f0cecf18d41d9515fc2bea04ef38f5f69ab4a6c0830292b42`.
The cubin containers are not byte-identical because NVCC gives anonymous
constant/global objects cache-specific internal names. Their cuobjdump
executable SASS is byte-identical with SHA256
`37566754c4adadc5e8a44b5aeb9249040cd62fbed538b12d0ef30d130dc20ec8`;
the nvdisasm delta is confined to those internal object names. Resources are
also identical:

- 42 registers;
- zero stack and local memory;
- 1,024 bytes static shared memory;
- zero spills;
- 208,684 bytes requested dynamic shared memory;
- one resident CTA per SM.

Both binaries select swap-AB `240x128x128`, `1x2` cluster, six stages,
PDL=true, and 148 SMs. Each contains 90 `UTCQMMA.2CTA`, 22 `UTMALDG`, and
4 `UTMASTG`; no `UTCQMMA.1CTA` supplies the GEMM.

## DeepGEMM bounded sources

`deepgemm_overlay.py` SHA256 is
`8b8d629e7c78ad27133a1dc5076e296de9181848c0857cfaab284c4935b1a55a`.
It loads stock and fork modules side by side, applies PDL/148 only to the
isolated fork runtime, requires the exact packed ABI, and rejects any selected
SGLang stock dispatch instead of timing fallback as candidate.

The M256 compile-feasibility source reaches the intended six-stage recipe but
fails its static TMEM-column assertion at 524 > 512. The local146 source
changes only the per-kernel `kNumSMs` template value from 148 to 146. Its
cubin SHA256 is
`4602094398a270ba6b759c29f7f1ad63b6d967a4f705381cb276b3d19cd9f164`.
Stock and local146 retain the same registers, memory, TMA, TMEM, and tensor
instruction classes; final SASS differences are scheduler immediates and the
template symbol.

## CUTLASS 4.2.1 packed-scale patch

The unmodified CUTLASS header SHA256 is
`ddb9540b67ab79df2f12e0490610332d2659841d8cf858986d4199e3a5fb67cd`.
Applying
`profile/.../candidates/cutlass_packed/packed_ue8m0_cutlass_4_2_1.patch`
(SHA256
`f3813347b2ab2281597d0304793e69f2da25672a057cfe152027b6e5b1af1810`)
produces header SHA256
`d582501ca3fd8000a85b5bb0d1f393dd2c6987b93963922a0024d06f30cc5931`.
`prepare_cutlass_source.py` rejects any other pre- or post-patch identity.

The patch changes only CUTLASS's software-blockwise scale producer. It loads
the existing K-major packed int32 word, extracts the requested exponent byte,
and writes `__uint_as_float(byte << 23)` into the CTA-local FP32 scale slot.
The existing K128 partial accumulation, TMA A/B loads, CLC scheduler,
two-SM UMMA/TMEM, epilogue, and direct BF16 store remain CUTLASS. There is no
external scale tensor, transform launch, transpose/copy, workspace, allocator,
or helper.

Tracked build-input hashes:

| Input | SHA256 |
|---|---|
| `binding.cpp` | `ce2726556442c5f6d3294e17064a8b7514bb0b5b91a7e77dfc4d9880761584b2` |
| `cutlass_packed_gemm.cu` | `8af97c167be1bcb5df243f52dc1b90eacd128780827841aefb677bc932dfa3fc` |
| `build_variant.py` | `09de47557b56a127128daa75ece77ba782990188dd58005b3b35830b11bcea64` |
| candidate wrapper | `6cfbc0f1e7751487eae3f198d413babe6029552126847f56ef7716c561635d5a` |

Final binaries:

| Variant | `.so` SHA256 | grid | cluster | registers | stack | spill store/load | dynamic shared |
|---|---|---:|---:|---:|---:|---:|---:|
| direct 128x256 | `bd5eef1fc22e7c8a252cf9a5e211f64c9d53c9ca77e041af6cbdf798db729148` | 48x32x1 | 2x1x1 | 168 | 200 B | 208/196 B | 224,768 B |
| direct 256x128 | `ccd2666db2dc1fc1b2f0b81f6a08ba9badbc8541723bf1fd774b56a53aa1c5bf` | 32x48x1 | 2x1x1 | 168 | 200 B | 208/196 B | 222,720 B |
| transpose-equivalent 256x128 | `153358dc5363915db04a81e5640e128d5b89da49b17f4674d5d1858c78a57e3d` | 48x32x1 | 2x1x1 | 168 | 8 B | 16/4 B | 223,232 B |

Every final binary retains compute_100a PTX and sm_100a SASS. Each PTX has
one `tcgen05.alloc.cta_group::2`, four
`tcgen05.mma.cta_group::2`, one group-2 deallocation, four group-2 TMA tensor
loads, and eleven CLC operations. Each SASS has four `UTCQMMA.2CTA`.
Graph introspection independently proves an actual two-CTA cluster and exactly
one launched kernel node.

## Cache and command policy

All CUDA work ran below
`/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh`. DeepGEMM, CUTLASS,
CUDA, Triton, XDG, and Torch-extension caches are children of:

`/home/qinhaiyan/glm52-v2-goal-runs/cache/05-attn_o_prefill`.

No cache from another task was copied and no installed package was
overwritten. An irrelevant inherited bulk precompile was interrupted before
timing; final controls used the already-proven task-local cache with
`SGLANG_JIT_DEEPGEMM_PRECOMPILE=0`.
