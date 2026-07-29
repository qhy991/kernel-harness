# Task 01 A1 v1 preflight failure

Date: 2026-07-29 UTC

## Outcome

The immutable `a1-compiled-nk-v1` attempt launched on physical B200 GPU 0 and
failed closed during its first workload's eager-profile identity check. No
timing lane ran and no performance observation was produced. The attempt and
bundle remain consumed, preserved, and read-only.

- READY contract:
  `bc695f658d27d70b8c01b666d1a9f4f7bbe39f0b28a7503f681e15dd38048137`
- READY file SHA256:
  `210906399f957567b0f106589e2ba8122703697b4a61c5e16d6a46c0034d72db`
- Sealed bundle:
  `/home/qinhaiyan/glm52-v2-goal-runs/cache/01-attn_fused_qkv_a_decode/a1-compiled-nk-v1/evidence/20260729T001725Z-21bf76d7e5b7`
- Failure:
  `linear_fused_qkv_a_decode_m16 eager stock target is not dynamic-M/N/K`

## Root cause

This was a harness identity-format bug. CUDA Graph introspection returns a
mangled kernel identity, in which the dynamic dimensions appear as
`ELj0ELj0ELj0E`. Torch eager profiling returns a demangled C++ template name,
in which the same dimensions appear as `0u, 0u, 0u`. The v1 preflight accepted
only the mangled spelling in both contexts.

The sealed JIT cache independently proves that the reached stock and candidate
kernels were the intended pair:

- stock source compiled dimensions: `(0, 0, 0)`;
- candidate source compiled dimensions: `(0, 2624, 6144)`;
- all other parsed configuration fields matched:
  `BM=32, BN=32, BK=128`, one-SM multicast, 24 stages, 148 SMs, packed
  FP8/UE8M0 ABI, and BF16 output.

Existing immutable Task 27 result artifacts also show both runtime spellings:
demangled eager profiler identities and mangled CUDA Graph identities for the
same DeepGEMM kernel family.

## Remediation

Commit `969d6b62a81127ed794be5b77bd31bb132462abd` adds a structural 29-template-
argument parser for demangled eager identities while retaining the exact
mangled checks. CPU coverage now tests both spellings. The full verifier passes
12 Task 01 driver tests, 40 general contract tests, and all other harness gates;
its JSON SHA256 is
`02c68746f19f3b601ee62d701fda5eb34da81384637af6a1199b82b2ccf1fa8f`.

The remediation is released as `a1-compiled-nk-v2` with a separate cache root,
lease sentinel, READY contract, and one-attempt sentinel. This is a harness-only
retry: the candidate, workload, denominator, compiler configuration, and timing
contract are unchanged, and v1 disclosed no timing information that could be
used for adaptive tuning.
