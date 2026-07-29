# Task 06 attempt ledger

## A0 — contract, identity, and reachability

Hypothesis: the only eligible shape is the standalone sparse-layer shared
expert, and stock is a genuine two-SM DeepGEMM route.

Evidence: current model source, cached config, production FP8 helper, stock JIT
keys/cubins, eager events, raw graph nodes, identity controls, and
same-source/artifact hashes.

Decision: confirmed conditionally at source level. Early dense N24576, routed
grouped W13, fused shared/Waterfill, prefill, and unsupported topology are not
eligible. Immutable checkpoint/TP8 runtime reachability is unavailable.

## Build attempt 1 — wrong Python precompile

Delta: the first extension-build invocation inherited a Python environment
without Torch.

Result: it failed before compilation with `ModuleNotFoundError: torch`.

Decision: rejected as environment setup, not a kernel result. The rerun used
the Kernel-Harness Python environment and task-local caches through the GPU
scheduler wrapper.

## Build attempt 2 — staged extension plus offline wheel packaging

Delta: compile the dedicated Task 06 APIs and modified SM100 template into the
side-by-side staged extension.

Result: CUDA/C++ compilation succeeded and produced `_C.so` SHA256
`ff0c4707948ba260826499514e505634eb0f081de89b8fd280139687667ee6a5`.
The later isolated wheel packaging step failed because the offline build
environment could not fetch `setuptools>=77`.

Decision: retain the successfully built staged extension and record the
packaging-only failure. The installed stock extension was not overwritten.

## B1 — 128x16 and 128x32 one-SM packed gate-up

Hypothesis: replacing stock two-SM tiny-M DeepGEMM with a one-SM
transpose-equivalent tile will reduce grid-starved leaf latency.

Delta: dedicated fail-closed API, fixed M/N/K, cluster 1x1x1, one-SM
packed-scale kernel. Only allowed `128x16x128` and `128x32x128` physical tiles
were built.

Correctness/code generation: final matrix is bitwise on all tested cases.
Final B1 cubins use 26 registers, no local/stack memory, 16 one-CTA UTCQMMA,
and no `.2CTA`.

Performance: device-only leaf capture improves by `1.3713x` at M16 and
`1.2834x` at M32. The mandatory three-series promotional leaf boundaries are
not stable: eager and graph fail for both buckets.

Decision: reject for promotion; keep as negative source/binary evidence.

## B2 — one-SM gated dual GEMM plus exact SwiGLU

Hypothesis: reusing activation tiles and eliminating the BF16 N4096
intermediate plus helper launch will beat the complete stock gate-up plus
activation block.

Delta: two weight/SFB streams, disjoint gate/up TMEM regions, two one-CTA MMAs
per K tile, exact FP32 SiLU/multiply epilogue, direct BF16 N2048 output.

Correctness/code generation: final matrix is bitwise on all tested cases. B2
graphs have one candidate kernel versus the exact two-kernel stock denominator.
Final cubins have 34/40 registers, zero local/stack memory, 32 one-CTA UTCQMMA,
34 MUFU, and no `.2CTA`.

Performance: eager submission-boundary lanes pass, but the independently
captured graph boundary regresses to `0.876950x` pooled at M16 and `0.821885x`
at M32. Device-only sums are also slower (`0.9685x` and `0.8278x`).

Decision: reject for promotion. Eliminating a launch and intermediate does not
offset the dual-MMA/TMEM/SFU epilogue cost at these tiny-M buckets.

## Harness fairness correction

An early nonfinal series repeated full semantic identity validation inside the
timed candidate call. It was classified as contaminated and superseded.
Canonical workload binding and the dedicated C++ API now perform fail-closed
shape/dtype/stride/scale/output checks without repeating the untimed semantic
fault matrix inside the measured call. Only `performance/final/` is
promotional.

## Accidental broad precompile

One prefix probe entered the production wrapper without
`SGLANG_JIT_DEEPGEMM_PRECOMPILE=0` and began a broad M sweep. It was
immediately interrupted after six small keys. The run is not evidence and is
retained only as an aborted attempt. The final harness requires the environment
control, records it in provenance, rejects a broad sweep, and JITs only exact
M16/M32 artifacts before timing.

## Profiling decision

Final SASS/resources prove topology and absence of spills; eager CUPTI captures
identify exact kernels and device durations; the full paired matrix answers the
promotion question. No unresolved concrete question justified NCU collection,
so the NCU report skill was not invoked.

## Canonical knowledge-base disposition

No append-only `testbench/knowledge` entry was added. That schema requires a
canonical `run.sh` task result, while this campaign target is the standalone
GLM-5.2 shared-expert gate-up decode path. The superficially similar
`moe_gate_proj_decode` task is the routed masked expert projection with a
different ABI and ownership contract. Recording this result under that task
would make the knowledge corpus non-reproducible and misidentify the measured
operator; this evidence directory is the task-local append-only record instead.

## Terminal decision

Correctness passes but required local B1 and B2 lanes fail. Per the plan, the
terminal disposition is `no-replacement`; no integration, dispatch, or
production enable was added.
