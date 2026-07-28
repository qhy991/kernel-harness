# Goal 00 final report

Disposition: **harness foundation complete**

This goal does not claim a model-performance or production win. The fresh GPU
campaign is an identity control and all five rows are valid non-wins.

## Delivered contract

- Explicit eager/CUDA Graph workload allowlists.
- Exact packed O-projection matrix:
  - decode M16 and M32 in eager and CUDA Graph modes;
  - prefill M4096 in eager mode.
- Three independent alternating AB/BA series with exact raw-sample closure and
  a per-series `1.03x` requirement.
- Independently captured R→C and C→R graph replicas on distinct non-default
  streams after JIT warmup.
- Graph input mutation, output poison, deterministic replay, approved
  tolerance, stable pointers, node enumeration, and adapter/copy/allocation
  rejection.
- Schema-v2 provenance for canonical workload, source/artifact hashes, actual
  Python/shared-object imports, clean repository SHAs, physical GPU UUID,
  clocks, CUDA/driver, execution mode, kernels/nodes, and exact hit/fallback
  accounting.
- Fail-closed standalone auditor that recomputes all derived performance,
  graph, identity, and accounting fields.
- Auditor-owned return disposition: an invalid document always returns
  `performance_gate_passed=false`, even if its untrusted aggregate claims a
  win.
- Candidate modules remain in `sys.modules` for real import provenance.
- Candidate-controlled reference-delegation exemption removed. The only
  trusted delegation lane is the runner-owned declarative DeepEP normal-mode
  Config API.

Validated implementation commit:
`c1c48c3d1e826c243727ed45d52ef8dbfeb3f701`.

SGLang remained read-only and clean at
`0a723222cf653758dcf5ad677453b226f1981444`.

## Validation

CPU P0:

- 29 adversarial auditor tests pass.
- Serving-native selftest: 40 workloads, pass.
- Synthetic harness selftest: 24 tasks, 0 problems.
- Complete CPU verifier: `ok=true`.
- Standalone py_compile, ruff, and diff checks pass.
- Exact commands and outputs:
  [`CPU_P0_REPORT.md`](CPU_P0_REPORT.md).

Fresh one-lease B200 identity smoke:

- GPU `GPU-30b619de-87f2-1862-0d07-a595da8fe417`.
- All five exact workload/mode rows pass correctness and the fail-closed
  auditor.
- All rows are identity-forced non-wins.
- All result repositories are clean at their recorded SHAs.
- No capture/timing JIT or artifact activity.
- All 24 graph captures pass node and replay semantics.
- Device-backed generated-task projection: 24 task directories in sync.
- Summary: [`GPU_SMOKE_REPORT.md`](GPU_SMOKE_REPORT.md).
- Raw artifacts:
  [`gpu_smoke_c1c48c3_20260728T162905Z`](gpu_smoke_c1c48c3_20260728T162905Z/).

Historical design evidence and exclusions are recorded in
[`HISTORICAL_AUDIT.md`](HISTORICAL_AUDIT.md). Earlier development GPU probes
are not cited or committed.

## Acceptance boundary

The contract is ready for goals 26/27 to consume. It establishes trustworthy
promotion evidence but does not enable a production default, change SGLang, or
demonstrate an optimized candidate. A future candidate must independently
satisfy every series, correctness, provenance, graph, and no-fallback gate.
