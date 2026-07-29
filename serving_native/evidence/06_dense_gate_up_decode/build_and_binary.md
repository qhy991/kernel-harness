# Task 06 build and final-binary evidence

## Source base and guidance

The implementation uses the SGLang-vendored DeepGEMM 0.1.4 tree and its
vendored CUTLASS/CuTe 4.2.1 sources. The authoritative pin is
`third_party/DeepGEMM-GLM52/provenance/bootstrap.json`:

```text
DeepGEMM 731e7c7a97d269e4b9f482ea18d0e709a948f293
CUTLASS f3fde58372d33e9a5650ba7b80fc48b3b49d40c8
```

KernelWiki pages `kernel-gated-dual-gemm`,
`technique-epilogue-fusion`, `kernel-fp8-block-scale-gemm`,
`doc-cutlass-blackwell`, and `pr-cutlass-2946` were used as structural
guidance. Their applicable pattern is activation-tile reuse, disjoint live
TMEM accumulators, synchronized TMEM drain, and a fused FP32 activation
epilogue. Their performance claims use other shapes/dtypes and were not used
as Task 06 performance evidence.

The CUDA/PTX/SASS audit rule was followed: the exact JIT cubins used by the
final run were retained and disassembled. PTX/source intent alone was not
treated as topology proof.

## B1: packed-scale one-SM gate-up

The explicit `fp8_gemm_nt_task06_one_sm` API:

- accepts only M16/M32, N4096, K6144;
- accepts only contiguous FP8 E4M3 activation/weight, exact packed-int32 UE8M0
  scale shapes/strides, and caller-owned contiguous BF16 output;
- selects the transpose-equivalent physical tiles
  `128x16x128` and `128x32x128`, cluster `1x1x1`;
- directly consumes the packed K128 scale words through the existing
  CUTLASS/CuTe/DeepGEMM block-scale path;
- writes BF16 `[M,4096]` without a transpose, repack, helper, or copy.

The bounded feasibility portfolio stopped after the allowed 128-wide tiles
compiled and passed. No unlisted tile and no broad autotune was built; the
optional 256-wide variants were unnecessary.

## B2: true one-SM gated dual GEMM

The explicit `fp8_gemm_nt_task06_gated_dual` API:

- keeps one activation SMEM/TMA pipe and two weight/SFB pipes;
- reads gate rows from the first weight half and up rows from the second half;
- issues two one-CTA MMAs for every K tile using the same activation descriptor;
- places gate accumulation in TMEM
  `[0, 2 * UMMA_N)` and up accumulation in
  `[2 * UMMA_N, 4 * UMMA_N)`;
- places gate and up weight scale data in distinct TMEM scale columns;
- uses the same full/empty and TMEM full/empty mbarrier protocol for both
  regions, so the epilogue cannot read a partial accumulator;
- derives legal dual-stream stage counts from the SM100 shared-memory
  capacity: 6 stages for M16 and 5 for M32;
- loads matching FP32 accumulators from both TMEM regions, computes exact
  `SiLU(gate) * up`, converts once to BF16, and TMA-stores `[M,2048]`.

The graph contains exactly one B2 kernel. The stock enlarged denominator has
two kernels: stock DeepGEMM and stock FlashInfer `act_and_mul`. The candidate
has no BF16 `[M,4096]` argument, result, intermediate allocation, activation
helper, or persistent transformed weight.

## Exact final binaries

| Variant | JIT key | Cubin SHA256 | REG | STACK/LOCAL | UTCQMMA | `.2CTA` | MUFU | Topology |
|---|---|---|---:|---:|---:|---:|---:|---|
| stock leaf | `d5ff9948168fe694c87501518ecc9ab4` | `85c1e3331bde78b2996603237cdb7c6c83350bd859509aa3b0464e1e89409e1e` | 36 | 0/0 | 16 | 16 | 4 | two-CTA |
| stock apply/dynamic | `205c21dcc479f2ba4863cf2e4d0c2de7` | `97817bd2dca8cfa3e5f74cde4b3dc5d0d0c78d64c63c143105f9660b4bb4e20c` | 37 | 0/0 | 90 | 90 | 4 | two-CTA |
| B1 M16 | `6028d774b6eee91ab7557c42e89834fb` | `ecc0f88f1aae279798699faec5176c92d131ee3723aa67fc7e32d5448af8c5d5` | 26 | 0/0 | 16 | 0 | 0 | one-CTA |
| B1 M32 | `25b3910a520c65faaa9a0caf3382ca77` | `33b17ce7e83141c5b6aea7b4f8e5dd1e1e51c13eb98cb9b01067f6d84857894c` | 26 | 0/0 | 16 | 0 | 0 | one-CTA |
| B2 M16 | `ee62bef2611a3d4f97f03eff4d2f194d` | `d9c9d646dc7a1caa1c4467b0ab500d90b53e00e80959dedeb4998802ff991034` | 34 | 0/0 | 32 | 0 | 34 | one-CTA |
| B2 M32 | `5b8c81517f3d26ea070cabc1f8cf30ea` | `1334726781086f83723186c6a08e27393565ec5733abe1a64a8a4ef340f8ff37` | 40 | 0/0 | 32 | 0 | 34 | one-CTA |

For B1 and B2, final ELF metadata contains
`EIATTR_TCGEN05_1CTA_USED`, does not contain
`EIATTR_TCGEN05_2CTA_USED`, and final SASS has no `UTCQMMA.2CTA`, `LDL`, or
`STL`. Stock shows the inverse tcgen05 attribute and `.2CTA` instruction
forms. Source/PTX instantiates `tcgen05.mma.cta_group::1`; launch layout is
cluster `1x1x1`. Together with one-CTA graph nodes and one-SM TMEM allocation,
this satisfies all one-SM proof dimensions.

Exact source, cubin, `nvdisasm`, ELF, and resource files live under each
`binaries/<variant>/` directory. Their individual hashes are recorded in
`terminal_summary.json`.

## Shared object and build outcome

The staged extension used by correctness and performance is:

```text
third_party/DeepGEMM-GLM52/build/deep_gemm/_C.so
SHA256 ff0c4707948ba260826499514e505634eb0f081de89b8fd280139687667ee6a5
```

The installed stock extension is:

```text
/home/qinhaiyan/Kernel-Harness/.venv/lib/python3.12/site-packages/deep_gemm/_C.so
SHA256 0901459aa5687df50b030f1516d1de38afb24ed920d060583d932fb465f70a07
```

They were imported side by side; the installed package was never overwritten.
The selected staged extension compiled successfully. A subsequent isolated
wheel-packaging step failed because the offline build environment could not
obtain `setuptools>=77`; that packaging-only failure does not alter the built
extension identity and is retained in the attempt ledger.

