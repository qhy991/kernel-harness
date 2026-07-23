# External production-validation blocker

## Hardware topology

The production acceptance contract is one node with TP8/DP8/EP8. This host
exposes four NVIDIA B200 GPUs. No local command can instantiate eight ranks,
and the goal explicitly forbids weakening or relabeling that gate.

The completed EP4 lane is a separately named diagnostic:

- four physical B200s;
- 8,192 local prefill tokens, preserving 32,768 global tokens;
- 64 local experts per EP4 rank, not the production 32;
- eager execution, not proof of the production graph/overlap path.

Its six validated identity-control results diagnose normal DeepEP
dispatch/combine behavior only. They
cannot be entered in a TP8/DP8/EP8 acceptance row.

## Checkpoint and quantization ABI

No target GLM-5.2 FP8 checkpoint was found locally. The discovered checkpoint
is `nvidia/GLM-5.2-NVFP4`, including:

```text
/home/qinhaiyan/.cache/huggingface/hub/models--nvidia--GLM-5.2-NVFP4
/mnt/OS-oKqEXySb/models/GLM-5.2-NVFP4
```

NVFP4 expert weights/recipes are not interchangeable with the target FP8
E4M3 plus packed int32 UE8M0 ABI. Launching that model and labeling it as the
FP8 production target would violate `COMMON_RULES.md`.

Without the FP8 checkpoint and eight devices, this host cannot provide:

- a checkpoint-derived EP8 expert distribution;
- live W13 recipes and graph/stream/overlap state from the target server;
- the complete TP8 dispatch -> W13 -> SwiGLU+quant -> W2 -> combine region;
- end-to-end target-model correctness or prefill throughput.

## What remains locally actionable

The blocker does not prevent:

- static current-source reachability;
- exact single-B200 production-ABI W13 component correctness/timing;
- paired Nsys/NCU profiling of stock and the justified PSUM attempt;
- separately labeled EP4 normal-DeepEP communication diagnostics;
- CPU tests, source review, build/import provenance, and fail-closed policy.

These artifacts are preserved by this goal. The component passed its 3% gate,
but the missing TP8 region and end-to-end gates keep stock production dispatch
active.
