# Task 01 CPU prelaunch audit

Date: 2026-07-28 UTC

## Decision

The direct DeepGEMM `compiled_dims="nk"` candidate is released only for
bounded B200 portfolio-runner preparation. No GPU attempt has been consumed,
and no performance or promotion claim is made.

## Frozen source identities

- Kernel-Harness source commit:
  `ac0a5a05ecf07a1a665fad9364cfa68f2bcffc42`
- SGLang source commit:
  `57ea0e8dd98b90d9cf33098b11316ba7f5628bdf`
- Candidate identity:
  `task01:layer-private fused-QKV-A DeepGEMM compiled_dims='nk' v2`
- Candidate configuration records candidate `compiled_dims="nk"` and stock
  `compiled_dims=""`.
- Eleven explicit candidate artifacts bind the modified SGLang production
  sources, `python/pyproject.toml`, and the package-tree hashing helper. Clean
  Kernel-Harness and SGLang repository heads remain mandatory in every result.

## Runtime distribution gate

The installed runtime is `sgl-deep-gemm 0.1.4`, while the paired SGLang
checkout declares `sgl-deep-gemm==0.1.4.post1`. This is not hidden or relabeled:
the candidate result records the checkout pin and fail-closes on the exact
installed runtime tree used by both stock and candidate.

The accepted installed tree is:

- 872 regular files;
- 29,479,319 total bytes;
- SHA256
  `8d29fc1c1a74e41d03464617a58ce50f63c6570430e1b8815abae84e7d815ed4`;
- loaded `_C.so` SHA256
  `0901459aa5687df50b030f1516d1de38afb24ed920d060583d932fb465f70a07`.

Candidate import aborts before any CUDA query when the complete distribution
record differs.

## CPU validation

- 40 GPU-free serving-native adversarial contract tests passed.
- 17 paired SGLang unit tests passed.
- The serving-native self-test passed all 44 fixed workloads.
- The full harness verifier passed; its only diagnostic was the known absent
  optional `runs/index.jsonl` pointer file.
- Ruff lint and Python compilation passed on every changed Python file.
- A live campaign-environment import recomputed the full DeepGEMM tree and
  resolved all eleven candidate artifact paths.

## Remaining pre-performance gates

The bounded B200 runner must still:

1. consume exactly one immutable attempt;
2. prove the stock generated kernel is one-SM using symbol, launch geometry,
   PTX/SASS, and cache/configuration evidence;
3. compile/warm both `M=16` and `M=32` before timing;
4. run stock-vs-stock identity controls;
5. correctness-filter the candidate before timing;
6. preserve exact target-only eager and CUDA Graph substitution;
7. collect 50 alternating AB/BA pairs in each of three independent series for
   every required leaf, apply, and containing-region lane.

Production remains default-off. Checkpoint-backed TP8/DP8/EP8 server acceptance
is still external.
