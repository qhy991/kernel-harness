# Task 04 source and binary manifest

## Repository identities

- Kernel-Harness campaign base:
  `c153bced679f4e502792890557bfaa89ade31453`.
- SGLang campaign base:
  `7ab48410199c87abd78bc6761d495bcc835069c9`.
- SGLang no-replacement evidence commit:
  `e32a87e1949cf38db0b4be0fa6e34779a3a8f224`.
- Installed `sgl-deep-gemm`: 0.1.4; `_C.so` SHA256
  `0901459aa5687df50b030f1516d1de38afb24ed920d060583d932fb465f70a07`.
- CUTLASS: 4.2.1, provenance commit
  `f3fde58372d33e9a5650ba7b80fc48b3b49d40c8`.

`FINAL_MANIFEST.json` records the exact pre-commit heads, dirty paths, required
document hashes, named prior-evidence hashes, source hashes, selected binary
hashes, toolchain, hardware, cache roots, checkpoint inventory, and disk.

## Kernel-Harness source

Task 04 adds only serving-native workload/evidence infrastructure and
candidate implementations:

- `serving_native/workloads.py`: exact leaf, SGLang apply, and containing
  query-preparation M4096 workloads.
- `serving_native/runner.py`: q-a RMSNorm, q_b apply, 64-head 192/64 split,
  RoPE, graph mutation/poison semantics, and destructive K restoration outside
  timing.
- `serving_native/contract_v2.py`: raw CUDA graph cluster-dimension
  introspection.
- `serving_native/test_task04_prefill.py` and `serving_native/selftest.py`:
  structural contract checks.
- `serving_native/candidates/attn_q_b_prefill_deepgemm_*.py`: current-source
  dynamic/NK/MNK diagnostic wrappers.
- `serving_native/candidates/task04_cutlass_packed_k128.cu`: genuine
  CUTLASS 4.2.1 direct and transpose-equivalent two-SM packed-scale portfolio.
- `serving_native/candidates/task04_cutlass_b1.py` and
  `attn_q_b_prefill_cutlass_b1_*.py`: import-time build and fail-closed
  candidate wrappers.
- this evidence tree: run scripts, raw results, audits, disassembly, reports,
  and manifests.

No forbidden testbench oracle, timer, task definition, legacy source, or
existing knowledge entry was edited. The new knowledge entry was installed
through `testbench/bin/knowledge.py add`.

## SGLang source

No SGLang runtime, model, quantization, DeepGEMM, graph, dispatcher, or
registry source changed. The SGLang branch adds only:

`docs/glm52_task04_attn_q_b_prefill_2sm.md`.

Production therefore remains byte-for-byte stock at the campaign base.

## Selected current-source DeepGEMM binaries

| Variant | JIT key | source SHA256 | cubin SHA256 |
|---|---|---|---|
| stock dynamic | `5555bbc002eeba36abda9214e8606d6c` | `03cacff2c84012db57b524ca9e5558cf1b18d884eed417f7919e73beeb37171d` | `6557d613379987792bf88d43c3a2c86f42ba60b814af576ba65a980a9d5ffda6` |
| compiled N/K | `4a14c3fa548456326baa45fa72605dd6` | `809d3d15b1136cf8daa4041d1aebc82b815f87ed0d4ef752b4d3b0b347554bda` | `241d12a6c78ff5a7fb22043953cfd5fdb30c5a3e216253efc42e9fb51ce52626` |
| exact M/N/K | `77af4173a5fcceee520a9b16e7d45c72` | `a1cedb26f455050361c7ea3a498c29abb5de4663041dda0fc3571aadcf012f92` | `cd3348aa8e978378b666c055027d4785b3e9563aa581dd37843fb905105f9a82` |

`capture_stock_topology.sh` and
`capture_a1_specialization_topology.sh` retain source, cubin, cuobjdump SASS,
nvdisasm, embedded-PTX attempts, resources, selected instructions, and
SHA256 manifests. These DeepGEMM cubins do not embed PTX, so current source,
SASS, and graph cluster geometry jointly provide the lowering evidence.

## CUTLASS build and binaries

`task04_cutlass_b1.py` validates CUTLASS 4.2.1 and hashes every required SM100
header before building the bounded portfolio into the task-local extension
cache. `b1_cutlass_20260729/topology/build_manifest.json` retains the build
fingerprint, source/header hashes, command substrate, module path, and
portfolio metadata.

- CUDA source SHA256:
  `3a3bdb4f510db9e483dd9f10efe08175e8e017c0b235c9c58a9d36746f106e62`.
- importable module SHA256:
  `1a5b82e0d7d85efc50968e25a9b6d87830d12346f3b2565806a051e673e46662`.
- extracted SM100a cubin SHA256:
  `c5d6d956a4fdfbc9647850345c078a51fe9ac2c4420591204f6523ab8aa473ba`.

`capture_cutlass_b1_topology.sh` retains PTX, SASS, nvdisasm, resource usage,
ELF listings, selected instructions, and hashes. `topology_audit.json` binds
each reached graph symbol to that binary.

## Cache and command policy

Every CUDA command ran below
`/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh`. The final cache roots
are all children of:

`/home/qinhaiyan/glm52-v2-goal-runs/cache/04-attn_q_b_prefill`.

The manifest records the DeepGEMM JIT, Triton, CUDA, and Torch-extension paths
and all selected JIT keys. No cache from another task was copied and no
installed package was overwritten.

Timing results were captured while the new Task 04 source/evidence tree was
necessarily uncommitted. Each result records that dirty provenance, while the
terminal bundle hashes the exact candidate/common/harness sources and binaries.
The final local commit makes the complete reviewed tree reproducible. No result
is promoted, so this disclosed dirty-tree provenance cannot mask a production
claim.
