# Enable, fallback, and rollback

The stock path is the default. No side-channel `glm52_opt.env` or
`glm52_opt/runtime.env` exists in this worktree, and `SGLANG_GLM52_OPT` defaults
to false.

The experimental W13 path is eligible only when all of these match:

- `SGLANG_GLM52_OPT=1`;
- variant `w13-bm32-a674bcf69`;
- serving-safe profile permits `moe_gate_proj`;
- forward mode is decode and local M is 16 or 32;
- exact E32/slab1024/K6144/N4096 packed-FP8 or recipe-bearing NVFP4 ABI;
- `expected_m` is 4/5 for M16 or 8/9 for M32;
- no overlap argument is present;
- the loaded module path contains the pinned clean-overlay ID.

Every mismatch, loader error, unsupported recipe, topology, shape, dtype,
forward mode, or overlap call immediately executes stock DeepGEMM.

Operational rollback is to leave or set `SGLANG_GLM52_OPT=0`. Removing
`SGLANG_GLM52_DEEPGEMM_VARIANT` or the local ignored overlay manifest also
fails closed. The installed `deep_gemm` package was never overwritten.

Because EP8/full-server acceptance is unavailable on this four-GPU host, this
session does not create a runtime environment file and does not activate the
candidate by default.
