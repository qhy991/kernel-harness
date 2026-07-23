# Measurement status

## Available on this host

- Four physical B200 GPUs (SM100).
- Single-GPU production-ABI component measurements while all four GPUs are
  reserved by the required lock.
- Nsight Systems and Nsight Compute component profiling.
- Four-rank DeepEP dispatch/combine/full-region diagnostics using the pinned
  stock overlay.
- CPU-only structural, source, provenance, and no-GPU integration tests.

## Not available on this host

- An eight-rank TP8/DP8/EP8 run: the host has only four GPUs.
- The exact FP8 GLM-5.2 checkpoint needed for SGLang server acceptance. The
  local model inventory under the configured model/cache roots found only
  `/mnt/OS-oKqEXySb/models/GLM-5.2-NVFP4`.

The NVFP4 checkpoint is a different expert dtype/recipe path and is not used as
FP8 evidence. The production eight-rank gate remains unchanged and is described
in `ep8_external_acceptance_runbook.md`.

## Gate matrix

| Gate | Local status | Promotion authority |
|---|---|---|
| Exact packed FP8 W13 component M16/M32 | Measurable locally | Necessary only |
| Fresh-input correctness | Measurable locally | Necessary only |
| CUDA graph liveness | Measurable for component harness | Necessary only |
| Nsight launch/scale-path decomposition | Measurable locally | Diagnostic |
| Full region EP4 | Measurable locally | Diagnostic only |
| Full region EP8 | External eight-B200 host required | Required |
| Production overlap/graph replay | Exact FP8 TP8 server required | Required |
| End-to-end SGLang decode | Exact FP8 TP8 server required | Required |

Until every required EP8/server row passes for a bucket, the deployment policy
is stock (`SGLANG_GLM52_OPT=0`), with `$SGLANG_GLM52_ENV_FILE`, the default
side-channel file, and repository `glm52_opt/runtime.env` absent or also
resolving to OPT0. No locally measured result may weaken or relabel that gate.
