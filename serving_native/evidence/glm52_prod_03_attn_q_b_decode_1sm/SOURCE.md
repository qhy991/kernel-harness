# Task 03 source and evidence manifest

## Repository bases

- Kernel-Harness:
  `a648060c502f2ebcdb2126af7ed6f33e49a46cc3`
- SGLang:
  `0a723222cf653758dcf5ad677453b226f1981444`
- DeepGEMM selected package: `sgl-deep-gemm==0.1.4`
- DeepGEMM source commit:
  `731e7c7a97d269e4b9f482ea18d0e709a948f293`
- CUTLASS 4.2.1:
  `f3fde58372d33e9a5650ba7b80fc48b3b49d40c8`

## Session source

- `capture_a0_contract.sh` captures repository, environment, package, source,
  prior-art, checkpoint, disk, and cache identities.
- `run_a0_leaf_identity.sh` runs the explicitly named identity controls only
  through the flexible-GPU wrapper.
- `capture_stock_reachability.py` enters the exact q_b apply route, records the
  ABI and graph, and checks eager/graph equality.
- `capture_stock_topology.sh` binds profiler symbols to selected JIT cubins and
  retains source, SASS, nvdisasm, and resource output.
- `audit_stock_reproducibility.py` closes two-process source/ABI/graph/output and
  topology identity.
- `audit_identity_estimators.py` recomputes pooled, order-balanced, AB, and BA
  estimators from raw ordered samples.

There is intentionally no candidate kernel source: the current stock binary
failed the plan's one-SM prerequisite before B1 admission. No source was copied
from the archived FP32-scale path or the rejected Task 14 packed-warp variants.

All retained artifact hashes are rooted by the top-level `SHA256SUMS`; the
nested manifests preserve the state at each capture stage.
