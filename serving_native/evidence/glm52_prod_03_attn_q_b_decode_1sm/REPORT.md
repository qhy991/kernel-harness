# GLM-5.2 Task 03: attention q_b decode one-SM result

Date: 2026-07-29

Disposition: **NO REPLACEMENT** for both independent promotion buckets,
M16 and M32 at N16384 K2048. The exact current stock binaries are two-SM
kernels. The task plan requires stopping before candidate timing when stock is
not one-SM, so no CUTLASS candidate was built, timed, integrated, or enabled.
SGLang remains unchanged and its production default remains stock.

## Governing stop condition

Task 03 says runtime evidence on this checkout is authoritative and:

> If the current binary is not one-SM, stop before timing and revise the task
> rather than relabeling it.

The exact selected binaries fail the one-SM premise independently in both
buckets:

| M | JIT cache key suffix | template multicast | TMEM route | SASS | cluster | cubin SHA256 |
|---:|---|---:|---|---|---|---|
| 16 | `c7ec055b16cab8705130b74314604a68` | 2 | `Allocator2Sm` | 90 `UTCQMMA.2CTA`, 0 `UTCQMMA.1CTA` | 2x1x1 | `a478c6d72c4a6b7c3a032f4398fbcebb2566703f0ffd01436668e0312de023ae` |
| 32 | `48f794af82da2badbb8cbb7a62a5c198` | 2 | `Allocator2Sm` | 90 `UTCQMMA.2CTA`, 0 `UTCQMMA.1CTA` | 2x1x1 | `18794f03887d2fcf37a5766c887331470c9008a0a4247ab89e0cd3e951b92d28` |

The selected JIT specializations pass `kNumMulticast=2`. The retained DeepGEMM
source maps that value to `cute::TMEM::Allocator2Sm` and
`SM100_MMA_MXF8F6F4_2x1SM_SS`. Its host launch uses the configuration's cluster
size as `cudaLaunchAttributeClusterDimension`, giving 2x1x1. Disassembly then
closes the proof with only two-CTA UMMA instructions. Schedule class names were
not treated as topology proof.

This is not a candidate performance failure. It is a failed mandatory
production-identity precondition that makes the planned stock-versus-one-SM
experiment invalid.

## Exact production reachability and ABI

Two independent wrapper-leased B200 processes entered the current
`Fp8LinearMethod.apply` route with `SGLANG_GLM52_OPT=0` and the q_b operation
context. The observed call chain was:

`Fp8LinearMethod.apply` →
`deepgemm_w8a8_block_fp8_linear_with_fallback` →
`w8a8_block_fp8_matmul_deepgemm` →
`deep_gemm.fp8_gemm_nt`.

The global GLM52 experiment registry counters did not change. The operation was
`q_b_proj`, not the DSA indexer's `wq_b`: q_b has N16384 K2048, while the
indexer up-projection has N4096 K2048 in this checkout.

Both buckets preserved the production ABI:

| Tensor | M16 | M32 | dtype and layout |
|---|---|---|---|
| caller input | `[16,2048]` | `[32,2048]` | BF16, contiguous |
| quantized activation | `[16,2048]` | `[32,2048]` | FP8 E4M3, contiguous |
| activation scale | `[16,4]` | `[32,4]` | int32 packed UE8M0, stride `[1,M]` |
| weight | `[16384,2048]` | same | FP8 E4M3, contiguous |
| weight scale | `[16384,4]` | same | int32 packed UE8M0, stride `[1,16384]` |
| output | `[16,16384]` | `[32,16384]` | BF16, contiguous |

Each independently captured apply graph contains exactly two kernel nodes: the
stock per-token/group-128 quantizer and the selected stock DeepGEMM. There are
no forbidden nodes. The target node uses grid `[148,1,1]`, block `[256,1,1]`,
and dynamic shared memory of 230188 bytes at M16 or 223020 bytes at M32.
Within each process, eager, first graph replay, and second graph replay are
bitwise identical. The output SHA256, graph signature, ABI signature, selected
JIT source, and selected cubin reproduce across both processes.

The current GLM model constructs an alternate stream for its decoder layers but
does not pass that stream into `DeepseekV2AttentionMLA`; it is passed only to
the MLP path. Consequently, the generic q_b/indexer overlap branch is not
reached here. The source route keeps q_a RMSNorm, q_b projection, the
`[M,64,256]` view, 192/64 split, and reached RoPE on the attention stream.
Because no candidate was admitted, none of these operations, streams, graph
nodes, or outputs were changed.

## Identity controls

Before the selected profiler symbol had been disassembled, an explicitly
selected `IDENTITY_CONTROL` ran three eager leaf series per bucket, with 50
alternating pairs per series. The serving-native auditor validates both result
files and forces identity controls to non-win. The four estimators recomputed
from raw samples are:

| M | series | pooled median | order-balanced | AB median | BA median | all >=1.03 |
|---:|---:|---:|---:|---:|---:|---|
| 16 | 1 | 0.959357 | 0.957119 | 0.949219 | 0.965085 | no |
| 16 | 2 | 0.978048 | 0.960343 | 0.979239 | 0.941813 | no |
| 16 | 3 | 0.927768 | 0.960147 | 0.963558 | 0.956748 | no |
| 32 | 1 | 0.958641 | 0.968519 | 0.977505 | 0.959615 | no |
| 32 | 2 | 0.983775 | 0.979874 | 0.986968 | 0.972830 | no |
| 32 | 3 | 0.965033 | 0.968502 | 0.973369 | 0.963660 | no |

These measurements are controls only. They are not a CUTLASS result, do not
satisfy any promotional lane, and are not used to claim a regression or
speedup. Their repository provenance records the newly created evidence tree
as uncommitted; the selected identity candidate itself is the clean,
explicitly named reference file.

## Bounded sequence

- A0 environment, repository, package, runtime reachability, exact ABI, graph,
  source, binary, topology, disk, and same-source reproducibility controls were
  retained.
- The stock one-SM gate failed for M16 and M32.
- B1's four CUTLASS 4.2.1 feasibility tiles were not built or timed, as required
  by the earlier stop condition.
- B2 was not eligible because no correct B1 candidate reached its entry gate.
- B3 was not eligible because no B1/B2 candidate reached its profile gate.
- The optional current-source DeepGEMM control was not run; it cannot replace
  CUTLASS and no admissible candidate existed.
- NCU was not invoked. The concrete topology question was conclusively answered
  by the exact JIT source, launch metadata, TMEM selection, cubin, and SASS, so
  profiling would not alter the stop decision.

The archived FP32-scale benchmark was used only as negative prior context. Its
pack cost, approximately 2.87x result, and FP32-scale denominator were not
reused. Task 14's packed-warp v1/v2/v3, lane-0 broadcast, and static-N/K
variants were not rerun. Citations to that campaign are bound to committed
report commit `93fc189` and the retained artifact hashes.

KernelWiki's SM100 tcgen05/TMEM, two-SM cooperative, FP8 block-scale, and
CUTLASS Blackwell guidance was used to choose the proof obligations. The
CUDA/PTX/SASS workflow then bound the live profiler symbol to one exact JIT
source and cubin per bucket and checked launch geometry, resources, TMEM
selection, and SASS. This is why a source schedule name alone was not accepted
and why NCU was unnecessary after the binary question closed.

## Environment and limitations

The host has four B200 GPUs (compute capability 10.0), driver 610.43.02, CUDA
compiler 13.2.78, PyTorch 2.11.0+cu130, Triton 3.6.0, DeepGEMM package 0.1.4,
NCU 2026.1.1, and Nsys 2025.6.3. CUTLASS is pinned to
`f3fde58372d33e9a5650ba7b80fc48b3b49d40c8` (4.2.1). The installed
DeepGEMM `_C.so` SHA256 is
`0901459aa5687df50b030f1516d1de38afb24ed920d060583d932fb465f70a07`.
Root free space was 49,148,649,472 bytes.

Only GLM-5.2 config files are present locally; checkpoint weight shards and an
eight-GPU TP8 lane are unavailable. The two-process apply trace therefore
proves the exact production software route and ABI using controlled tensors,
not a checkpoint-backed full server. This limitation cannot upgrade or
downgrade the already terminal local stop condition.

## Enable and rollback policy

No runtime, kernel, dispatcher, quantizer, graph, or model source was changed.
There is no candidate artifact and no enable flag. Production remains stock,
with `SGLANG_GLM52_OPT=0` as the explicit reference setting. Rollback is a
no-op: retain the exact SGLang base
`0a723222cf653758dcf5ad677453b226f1981444`.

Neither bucket is an external-acceptance candidate. A future task must first
state a comparison valid for the observed two-SM stock topology before any
one-SM CUTLASS implementation is timed.

## Validation

- `testbench/bin/selftest.py`: 24 tasks, pass.
- `serving_native/selftest.py`: 40 fixed workloads, pass.
- `serving_native.test_contract_v2`: 29 tests, pass.
- Knowledge lint: 13 entries, zero problems; generated indexes and
  distillation are current.
- Both serving-native identity result audits: valid non-win.
- Raw four-estimator replay: exact match with the retained audit JSON.
- `testbench/bin/verify_harness.py`: exit 0 when run through the flexible-GPU
  wrapper with Task 03 caches; all 24 generated task directories are in sync.
- The verifier's missing `runs/index.jsonl` pointer finding is advisory and
  expected in this run-free worktree; its audit sweep contains zero invalid
  results.
- Scoped whitespace checks for authored source/docs and tracked knowledge:
  pass. Raw capture/source snapshots retain their original whitespace and are
  byte-bound by `SHA256SUMS`.
