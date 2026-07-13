# GLM-5.2 and DeepSeek-V4-Pro Benchmark Design

## Goal

Add a complete, source-traceable benchmark catalog for every one of the 47
GLM-5.2 and DeepSeek-V4-Pro B300 operator-list items while keeping an honest
boundary between independently replayable kernels, runtime-bound paths, and
binary-only implementations. B200 on `verda` is the primary benchmark target;
B300 on `verda-b300` is a compatibility-validation target.

## Source of truth

The source shape manifest is
`/Users/lishuaiheng/Project/sglang/outputs/b300_operator_sweep/20260710-090329/GLM5.2_DeepSeekV4_operators_shape_revised.xlsx`, specifically its compact
operator catalog and `GLM-5.2任务Shape` tab. The workbook's B300 timings are
selection evidence only. They are never copied into benchmark denominator data.

The semantic oracle for every runnable task is the corresponding live SGLang
dispatch symbol. `reference.py` remains byte-identical to the embedded
definition reference and is both the correctness oracle and the measured
baseline.

## Catalog model

One generated catalog row represents one model, operator, and phase family.
Every source item is recorded exactly once with one of these statuses:

| Status | Meaning | Benchmark behavior |
| --- | --- | --- |
| `replayable` | Inputs, outputs, dispatch symbol, and isolated SGLang call are available. | A normal harness task with the full source-derived workload sweep. |
| `blocked` | The path has source but cannot be replayed in isolation without model runtime state. | Records its exact missing prerequisite and expected future integration boundary; has no fabricated timing result. |
| `mapping_only` | Core implementation is a cubin or has no compatible kernel image/source route. | Records backend, hardware support, and optimization boundary only; has no candidate task. |

The catalog owns the status and source provenance. Generated harness task files
are derived from catalog entries; task-local metadata does not become a second
authority.

## Runnable task contract

Each `replayable` entry has one directory under
`testbench/tasks/<model>/<operator>_<phase>/`. Its `reference.py` invokes the
actual SGLang symbol, `solution.py` begins as the same source, and
`workload.jsonl` contains the source-derived shapes. General prefill/decode
sweeps are used only when the workbook provides an operator's token family;
context-sensitive operations retain the explicit context shapes from the
workbook. Tolerances follow the existing family-level policy.

Task construction will reuse the current declarative `TaskSpec` writer and
recipes where the SGLang contract already matches. New recipes are limited to
the DSV4-specific interfaces that have a replayable dispatch symbol. The
generator must emit `reference.py`, `solution.py`, `definition.json`,
`workload.jsonl`, `task.json`, and `run.sh` so the existing structural selftest
can validate them.

## Hardware portability and evidence

Shape definitions and correctness tolerance are common to B200 and B300.
Latency caches are hardware-local and are tagged with GPU name, compute
capability, driver, CUDA/toolchain, SGLang commit, reference hash, and harness
iteration settings. A B200 result is never compared against a B300 result or
reused as that card's baseline.

`verda` is the first and authoritative execution target. Its benchmark checkout
will use the repository-local `.venv` and `check_env.py` before evaluation.
`verda-b300` runs only compatibility checks and independently measures tasks
that pass its environment preflight. Its root filesystem is full, so its source
checkout, virtual environment, JIT caches, and results must live under
`/mnt/SFS-Shared/users/Agent-lsh/`.

SM100-only cubins and B300-incompatible images are explicitly represented as
`mapping_only`; a B300 failure to load such an image is not a benchmark result.
Architecture-specialized candidates may dispatch by detected compute
capability, but both branches must implement the same SGLang I/O and mutation
contract.

## Validation

1. Generator tests assert the catalog has exactly the source items and every
   item has one valid status.
2. `python3 testbench/bin/selftest.py` validates every generated replayable
   task without a GPU.
3. On B200, `.venv/bin/python testbench/bin/check_env.py` precedes a
   correctness-only one-shape check for every replayable task. Full
   `evaluate.py --repeat 3` establishes authoritative per-shape B200 baselines.
4. On B300, the same environment preflight and correctness-only checks establish
   compatibility. Full timing is performed only for replayable, compatible
   tasks after the SFS-backed environment is confirmed.
5. A catalog report distinguishes `replayable`, `blocked`, and `mapping_only`
   entries; it must not summarize non-runnable entries as failures or wins.

## Out of scope

This work does not alter SGLang reference kernels, evaluator timing/correctness
logic, workload tolerances, or task solutions. It does not claim that a catalog
entry is optimized, deployable, or end-to-end model validated. Sparse attention
and MTP paths remain blocked or mapping-only until an interface-exact runtime
fixture exists.
