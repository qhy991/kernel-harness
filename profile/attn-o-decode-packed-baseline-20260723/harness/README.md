# Reproduction harness

- `run_gpu_bundle.sh`: primary same-GPU paired series, synthetic mismatch,
  components, graph checks, Nsys, and NCU.
- `run_graph_followup.sh`: same-GPU integrated dispatch series plus corrected
  graph-node Nsys collection.
- `compiled_nk_candidate.py`: smallest direct production-ABI experiment with a
  fail-closed unsupported-shape fallback.
- `integrated_o_proj_candidate.py`: exercises the already-present SGLang
  registry/dispatch path.
- `profile_driver.py`: exact packed inputs, component timing, real
  `Fp8LinearMethod.apply`, CUDA Graph capture/replay, and profiler ranges.
- `synthetic_reference.py`: frozen-task identity control only.
- `empty_glm52.env`: prevents a machine-global side channel from enabling an
  optimization in the reference.

GPU scripts must be invoked through the goal scheduler wrapper; do not execute
them directly. The completed markers prevent accidental evidence overwrite.
DeepGEMM JIT cache expansions are intentionally ignored; the selected generated
source/cubins are preserved in `../configs/`.
