# Isolated build provenance

The installed `sglang-kernel` package is unchanged.  The candidate is compiled
into `sgl_kernel_goal02`, allowing stock and experiment calls to alternate in
one process without monkey-patching dispatch or replacing a shared library.

## Source identity

- SGLang base: `f93f8867b4bc124c9809c9110ec7361ed11b6b4a`
- SGLang isolated-namespace hook: `5db482acd95020a3113ff4c1d65e8406d71f5a14`
- FlashMLA base: `05e26647fe840b8baedae486c2d86d5ce4efeb7c`
- FlashMLA experiment: `beeba02f55bc577786737c2d8addad204ebccf50`
- CUTLASS gitlink: `147f5673d0c1c3dcf66f78d677fd647e4a020219`
- PyTorch: `2.11.0+cu130`
- Build CUDA: `13.2.78`

The portable delta is
`source/0001-experiment-rotate-V32-raw-NoPE-staging-banks.patch`.

## Reproduction

From the isolated Kernel-Harness root, run this CPU-only build command; it does
not reserve or initialize a GPU:

```bash
profile/dsa_flashmla_kv_bank_conflict_20260722/harness/build_candidate.sh
```

The script configures SGLang's `sgl-kernel` CMake project against the isolated
FlashMLA tree, compiles `flashmla_ops`, emits the portable patch, and copies the
extension to `artifacts/flashmla_goal02_ops.so`.

## Artifact

- Path: `artifacts/flashmla_goal02_ops.so`
- Size: 15,293,968 bytes
- SHA-256: `a978dd3f307a5d25dc90595b2b2cb832fdc726c1094df32a7179ac6e82e83560`
- Python init symbol: `PyInit_flashmla_goal02_ops`
- Operator namespace: `sgl_kernel_goal02`

Both MODEL1 and V32 instantiations passed compilation, including the existing
`sizeof(SharedMemoryPlan) < 227 KiB` assertion.  Offline resource inspection
shows the exact SM100 V32 main kernel remains at 168 registers/thread, zero
static stack, and 1,024 bytes static shared memory.

Compilation is the only successful status for this binary.  Its first strict
M16 GPU validation failed in the modified main kernel with a misaligned shared
address, before any timing or candidate profiler collection.  Memcheck and cubin
inspection identify the second unrolled `UTMALDG.2D.GATHER4` destination at
shared offset `0x24810`, following the aligned `0x24000` destination.  The
2,064-byte (`0x810`) experimental group stride violates the instruction's
128-byte shared-address alignment contract.  The artifact is preserved solely
to make this negative result reproducible; it must not be deployed.
