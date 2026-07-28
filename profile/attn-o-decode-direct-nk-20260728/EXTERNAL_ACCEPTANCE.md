# External TP8/DP8/EP8 acceptance

Task 27 finishes locally as `no-replacement` because M32 eager fails the
uniform 1.03 performance gate. The command below is retained only as a future
diagnostic recipe for a new source candidate; it is not a pending gate that
can rescue the rejected result. It requires one eight-B200 node with the real
`zai-org/GLM-5.2-FP8` checkpoint and is intentionally **non-MTP**: no
EAGLE/speculative arguments are present, and `TARGET_VERIFY` is excluded.

## Exact command

Run from the task SGLang checkout at the measured/final commit
`150469614f69829c91b3493efcf51a6e12f54e8b`. The fixed-N/K implementation was
bound after weight loading at
`17629734140c2a0de24c09cdca897a5746785b59`; the later commits add the manual
acceptance test, the real-MLA-call CPU reachability test, and the
semantics-preserving low-overhead private context measured in diagnostic v7:

```bash
cd /home/qinhaiyan/glm52-v2-goal-runs/worktrees/27-attn-o-decode-direct-nk/sglang

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONPATH="$PWD/python"
export DG_JIT_CACHE_DIR=/home/qinhaiyan/glm52-v2-goal-runs/cache/27-attn_o_decode_direct_nk/external-tp8/deepgemm
export SGLANG_DG_CACHE_DIR="$DG_JIT_CACHE_DIR"
export TORCH_EXTENSIONS_DIR=/home/qinhaiyan/glm52-v2-goal-runs/cache/27-attn_o_decode_direct_nk/external-tp8/torch_extensions
export TRITON_CACHE_DIR=/home/qinhaiyan/glm52-v2-goal-runs/cache/27-attn_o_decode_direct_nk/external-tp8/triton

python test/manual/8-gpu-models/test_glm52_attn_o_decode_direct_nk.py -v \
  2>&1 | tee /home/qinhaiyan/glm52-v2-goal-runs/cache/27-attn_o_decode_direct_nk/external-tp8/server-gate.log
```

The test itself fixes these server controls on every launch:

```text
--tp=8 --dp=8 --ep=8 --enable-dp-attention
--cuda-graph-bs-decode 16 32
--max-running-requests=256
SGLANG_GLM52_OPT=0
SGLANG_ENABLE_JIT_DEEPGEMM=1
SGLANG_JIT_DEEPGEMM_PRECOMPILE=1
```

The stock variants set
`SGLANG_OPT_GLM52_ATTN_O_DECODE_DIRECT_NK=0`; candidate variants set it to
`1`. Performance launch order is AB, BA, AB over three independent series.
Global B128/B256 is deliberate: under DP8 it targets local decode M16/M32.
The test also runs checkpoint-backed GSM8K accuracy on stock and candidate.

## Required trace audit

The command succeeding is necessary but not sufficient. Retain its generated
`performance_profiles_glm_52_attn_o_direct_nk` files and verify:

1. The candidate server is `GlmMoeDsaForCausalLM`, the marked module is
   `DeepseekV2AttentionMLA.o_proj`, attention TP size is 1, and its local O
   weight is `[6144,16384]`.
2. Global B128 and B256 actually produce per-rank exact `DECODE` M16 and M32.
   If scheduler batching differs, rename and rerun a workload that proves the
   local sizes; do not relabel another M.
3. Each candidate graph contains the unchanged activation-quantization node
   plus one GEMM whose identity encodes N6144/K16384. Stock and candidate graph
   node counts and allocation behavior must match.
4. Both fixed-N/K binaries were prewarmed before capture. There must be no
   compilation, synchronization, adapter, copy, pack, or extra allocation in
   capture/replay.
5. All three server series are non-regressing at both named buckets, checkpoint
   accuracy passes, and the containing-server metric improves. Preserve raw
   order and distributions; do not accept an aggregate that hides a losing
   series.
6. With the flag off, all launches are stock. Pure attention TP8/local K2048
   must remain stock even with the flag on.
7. Retain the focused unmodified-HEAD/default-off control in
   `evidence/default-off-control-20260728-v1/`. If a checkpoint server shows a
   flag-off regression, compare unmodified `0a723222...` with patched flag-off
   before promotion; the candidate A/B alone cannot dismiss shared overhead.

## Explicit exclusions

- Do not add EAGLE/MTP flags to this benchmark name.
- Do not count a `TARGET_VERIFY` hit; task 27 requires it to remain stock.
- Do not treat pure TP8/local K2048 as the candidate shape.
- Do not substitute a four-rank TP4 diagnostic or a weightless synthetic run.
- Do not run this gate to waive a failed local lane. A future candidate must
  first pass every local 1.03 gate.
- Do not turn the production default on unless all local gates and this
  checkpoint-backed trace audit pass.

The current disposition is already `no-replacement`; stock remains active.
