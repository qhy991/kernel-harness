# GLM-5.2 serving-native harness

This is an isolated replacement-oriented suite for the fixed B200
TP8/DP8/DeepEP balanced target recipe plus a separate four-GPU diagnostic lane;
individual goal reports state whether that external TP8 acceptance was obtained.
It leaves the frozen 24-task synthetic suite under `testbench/tasks/glm52/`
unchanged.

The important difference is the reference contract: every task calls the
production SGLang or DeepEP symbol with the production dtype/layout. FP8 GEMMs
use packed int32 UE8M0 scales; DSA uses FlashInfer TRT-LLM; the indexer uses
`wq_b` and fused `wk_weights_proj`; MoE exposes the real fused W13, SwiGLU+quant,
and W2 stages; and communication includes both DP AllGather and both DeepEP modes.

## Fixed deployment shapes

| Phase | Fixed local shape | Reason |
|---|---:|---|
| decode | `M=16` and `M=32` on every DP rank | observed production CUDA-graph buckets; DP8 does not divide M |
| prefill | `M=4096` per DP rank | 32768-token balanced chunk split across DP8 |
| indexer fused prefill | `x=[4096,6144]`, `q_lora=[4096,2048]` | eager two-stage current/alternate-stream production region |
| DeepEP buffer | max dispatch 128 per rank | current SGLang production default |
| DeepEP-LL MoE | E=32, slab=1024, expected M=4/8 | EP8 packed receive layout at decode M=16/32 |
| topology | 8 ranks | official single-node B200 TP8/DP8/EP8 lane |
| diagnostic topology | 4 ranks | separate TP4/DP4/EP4 lane; not equivalent to TP8/EP8 |
| model | hidden 6144, 256 experts, top-k 8 | GLM-5.2 FP8 |

These are deliberate test shapes, not a claim that every runtime step has the
same M. Add another named workload when a different serving lane is needed.

## Commands

```bash
cd /home/qinhaiyan/Kernel-Harness

serving_native/run.sh --list
serving_native/run.sh --describe dp_allgather_decode_m16

# One-GPU production ABI
serving_native/run.sh linear_indexer_wq_b_decode_m16 \
  --candidate serving_native/candidates/reference.py

# One-GPU isolated BF16 projection and fused prepare/store subregion
SGLANG_ROOT=/home/qinhaiyan/glm52-goal-runs/05-indexer_k_weights_prefill/sglang \
  /home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh -- \
  serving_native/run.sh indexer_wk_weights_prefill_m4096
SGLANG_ROOT=/home/qinhaiyan/glm52-goal-runs/05-indexer_k_weights_prefill/sglang \
  /home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh -- \
  serving_native/run.sh \
    indexer_fused_prepare_store_prefill_m4096_eager_dual_stream

# Eight-GPU SGLang GroupCoordinator AllGather
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  serving_native/run.sh dp_allgather_decode_m16 \
  --candidate serving_native/candidates/allgather_torch.py

# Eight-GPU DeepEP normal config tuning
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  serving_native/run.sh deepep_normal_dispatch_prefill \
  --candidate serving_native/candidates/deepep_config.py

# Four-GPU SGLang AllReduce, independently at M16 and M32
CUDA_VISIBLE_DEVICES=0,1,2,3 \
  serving_native/run.sh tp4_allreduce_decode_m16 \
  --candidate serving_native/candidates/allreduce_torch.py
CUDA_VISIBLE_DEVICES=0,1,2,3 \
  serving_native/run.sh tp4_allreduce_decode_m32 \
  --candidate serving_native/candidates/allreduce_torch.py

# Four-GPU DeepEP low-latency dispatch/combine
CUDA_VISIBLE_DEVICES=0,1,2,3 \
  serving_native/run.sh ep4_deepep_ll_dispatch_decode_m16
CUDA_VISIBLE_DEVICES=0,1,2,3 \
  serving_native/run.sh ep4_deepep_ll_combine_decode_m16
```

Candidate comparisons alternate reference/candidate order on every repeat and
report the median of paired latency ratios. Distributed samples use the maximum
CUDA-event latency across all ranks. The target environment must provide the
same `deep_ep` package as the SGLang image; the lightweight Kernel-Harness venv
may not contain it. Point `KERNEL_HARNESS_PYTHON` at that environment when
needed.

The result JSON preserves `reference_samples_ms`; candidate runs additionally
preserve `candidate.samples_ms` and the ordered `candidate.paired_speedups`.

The TP4 communication tasks call the production SGLang coordinator but this
standalone runner measures eager execution. Decode AllReduce backend promotion
still requires a CUDA-graph SGLang replay and end-to-end confirmation, because
the coordinator intentionally selects different backends in eager and graph
modes.

The runner pins the reference process to `SGLANG_GLM52_OPT=0` after consuming
any worker side-channel env file, so a stale deployment configuration cannot
silently replace the baseline.

## Candidate contract

A candidate exports:

```python
def run(inputs, runtime):
    return runtime.reference(inputs)
```

`runtime.reference(inputs, config=...)` keeps the exact production call while
allowing a DeepEP `Config` dictionary to be tuned. A replacement collective or
kernel may instead return its own tensor/tree. Correctness is checked before
timing and replayed after the timed series; the fused indexer replay uses a
fresh deterministic seed generation. The reference candidate is intentionally
neutral and is useful for validating a target node.

For `indexer_fused_prepare_store_prefill_m4096_eager_dual_stream`, a backend
candidate selects only the BF16 `wk_weights_proj` implementation explicitly:

```python
def wk_backend(x, weight):
    return my_bf16_linear(x, weight)

def run(inputs, runtime):
    return runtime.indexer_fused_prepare_store(
        inputs, wk_backend=wk_backend
    )
```

Passing no `wk_backend` retains the exact stock
`ReplicatedLinear -> UnquantizedLinearMethod`; this is used for schedule-only
controls.

The helper invokes SGLang's actual unbound
`Indexer._fused_q_prepare_and_store` method. The fixed NVIDIA NVFP4 checkpoint
excludes
`self_attn`, so `indexer.wq_b` is an unquantized BF16 `ReplicatedLinear` and
produces BF16 `[4096,4096]`. The selected BF16 backend produces the fused
`[4096,160]` key/head-weight tensor.
The method then executes the production eager two-stage overlap schedule on a
real alternate CUDA stream. Whether kernels actually overlap is a profiler
question; this goal's heavily perturbed M4096 Nsys capture observes gaps and no
device overlap, which is not an unprofiled production-overlap claim.
The reference binds both linears through SGLang's production
`ReplicatedLinear -> UnquantizedLinearMethod` wrapper, independently of
candidate code and without toggling `SGLANG_GLM52_OPT` between calls.

Correctness observes `q_fp8`, head weights, and the full page-64 `uint8` index-K
cache. Outside the CUDA-event window, each correctness replay runs with two
different cache poisons and requires byte-exact agreement with the reference;
this proves full writes even when a valid output byte happens to equal one
poison value. Tensor dtypes, shapes, and floating values are also checked.
Candidate runs perform both a pre-timing shared-input comparison and a
post-series replay on a freshly generated deterministic tensor set. Candidate
backends must be stable module-level callables so backend-specific runtime state
is reused across samples.

Treat wins below 3% as noise unless the target deployment has established a
tighter paired noise floor. A candidate is not serving-ready until the complete
SGLang request workload and overlap region also improve.

Promotion is evaluated independently for each `operator x M` bucket. A win at
M16 may be deployed only for M16 while M32 keeps the stock SGLang path; both
buckets do not need to win. Configure that policy in SGLang with, for example,
`SGLANG_GLM52_OPT_OPS=q_b_proj` and
`SGLANG_GLM52_OPT_M_BUCKETS=q_b_proj:16`.

## Superseded synthetic tasks

- `index_k` + `index_weights` are replaced by
  `indexer_wk_weights_decode_m16/m32`, the isolated
  `indexer_wk_weights_prefill_m4096`, and the named fused prepare/store subregion.
- indexer Q is `linear_indexer_wq_b_decode_m16/m32`, separate from attention Q-B.
- separate `moe_gate`/`moe_up` assumptions are replaced by
  M16/M32 variants of fused W13, SwiGLU+quant, and W2.
- `flash_mla_sparse_fwd` is replaced by `dsa_trtllm_decode_m16/m32`.
- communication is represented explicitly by M16/M32 AllGather and DeepEP tasks.
- the four-GPU diagnostic lane adds M16/M32 AllReduce, AllGather, and DeepEP
  tasks with `world_size=4`; EP4 has 64 local experts per rank.

Run the GPU-free structural check with:

```bash
.venv/bin/python serving_native/selftest.py
```
