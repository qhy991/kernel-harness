# Task 27 v5 contamination postmortem

## Disposition

`gpu-bundle-20260728-v5` is irreversibly mixed, read-only, and quarantined.
It is diagnostic history only. It must never be retried, repaired, copied into
a v6 bundle, or used to support a release or performance claim.

The forensic marker is:

`/home/qinhaiyan/glm52-v2-goal-runs/cache/27-attn_o_decode_direct_nk/evidence/gpu-bundle-20260728-v5.CONTAMINATED.txt`

The bundle and marker were made read-only. Nothing was deleted, so the failure
remains recoverable for forensic inspection.

## Point-in-time state before contamination

The original v5 invocation ran once under the GPU scheduler and completed its
runtime audit plus all eight raw lanes. At that point:

- all 19 signed manifest files matched;
- the seven-file frozen cache passed all 10 checks;
- repository, GPU, scheduler, CUDA, nvcc, DeepGEMM, route, and correctness
  contracts were green;
- graph replay passed output poison, input mutation, restoration, no-JIT, and
  no-allocation checks;
- diagnostic apply-graph speedups were approximately 1.33–1.36x for M16 and
  1.09–1.12x for M32.

The v5 analyzer still exited nonzero. It correctly refused promotion because:

1. Torch profiler emitted a full demangled DeepGEMM signature that the v5
   kernel-name recognizer did not yet parse.
2. Exact-identity eager controls were incorrectly subjected to a directional
   every-series `>=1.00x` rule instead of a symmetric health band.

Those are protocol defects, not permission to reinterpret v5 as passing.

## Contamination event

After the original analyzer exit, a separate stale Codex goal reused the same
predictable v5 output path and overwrote a subset of the evidence. Confirmed
mixed files include:

- `environment.txt`;
- `runtime_contract.json`;
- all four `apply_*.json` results;
- `audits/apply_m16_eager.json`;
- unsigned analyzer summary/log output.

The stale goal identifier was
`019fa966-2bb0-7492-a736-de41111ea4b5`. Its code-mode host PID `842581` was
stopped with `SIGSTOP` and remains stopped. No v5 GPU runner remains active.

Any current v5 summary claiming a local pass was written after contamination
and is invalid.

## Root cause

The v5 protocol used a shared predictable directory and did not publish a
finalized read-only boundary. A stale process could therefore mistake an
already adjudicated path for its own output and mutate it after the signed
point-in-time state.

## v6 prevention

Code commit `23f2c6782803ec126e3fbf8bffc1fd3da0674960` replaces that protocol:

- the reviewed runbook pins one literal SHA-shaped basename and run nonce;
- the driver syntax-checks the basename, rejects reuse, and atomically consumes
  one persistent schema-wide v6 attempt sentinel after preflight;
- output, final marker, and staged marker reuse are rejected;
- `TASK27_CACHE`, `TASK27_OUT`, SGLang SHA, scheduler lock, and cache roots are
  exact preconditions;
- the lock owner claims the output root with one atomic `mkdir`;
- only that owner may finalize or publish a marker;
- lock losers cannot chmod another process's active output;
- every attempted owned bundle is made recursively read-only;
- the sibling `.COMPLETE` success marker is staged read-only and atomically
  published only after analyzer success and successful bundle finalization;
- v6 runtime, manifest, and summary schemas reject all v5 artifacts.

A fresh v6 run is a new evidence protocol, not a retry or reinterpretation of
v5. Read-only modes protect against accidental mutation; the recorded hashes
and forensic checks, rather than Unix permissions alone, establish integrity.
