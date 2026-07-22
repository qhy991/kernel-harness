# GLM-5.2 serving-native harness

This is an isolated replacement-oriented suite for the verified B200
TP8/DP8/DeepEP balanced deployment plus a separate four-GPU diagnostic lane.
It leaves the frozen 24-task synthetic suite under `testbench/tasks/glm52/`
unchanged.

The important difference is the reference contract: every task calls the
production SGLang or DeepEP symbol with the production dtype/layout. FP8 GEMMs
use packed int32 UE8M0 scales; DSA uses FlashInfer TRT-LLM; the indexer uses
`wq_b` and fused `wk_weights_proj`; MoE exposes the real fused W13, SwiGLU+quant,
and W2 stages; and communication includes both DP AllGather and both DeepEP modes.
Decode AllGather is source-mapped and harnessed as graph-replayed PyNCCL. A
committed TP4 M16 CUPTI/NCCL trace observes that diagnostic backend; TP8 and all
other production-runtime identities still require their own trace. Default eager prefill is represented
separately by the SUM_LEN zero/copy/AllReduce bridge; prefill AllGather is an
explicitly labeled, non-default MAX_LEN diagnostic.

## Fixed deployment shapes

| Phase | Fixed local shape | Reason |
|---|---:|---|
| decode | `M=16` and `M=32` on every DP rank | observed production CUDA-graph buckets; DP8 does not divide M |
| prefill | `M=4096` per DP rank | 32768-token balanced chunk split across DP8 |
| DeepEP buffer | max dispatch 128 per rank | current SGLang production default |
| DeepEP-LL MoE | E=32, slab=1024, expected M=4/8 | EP8 packed receive layout at decode M=16/32 |
| topology | 8 ranks | official single-node B200 TP8/DP8/EP8 lane |
| diagnostic topology | 4 ranks | separate TP4/DP4/EP4 lane; not equivalent to TP8/EP8 |
| model | hidden 6144, 256 experts, top-k 8 | GLM-5.2 FP8 |

These are deliberate test shapes, not a claim that every runtime step has the
same M. Add another named workload when a different serving lane is needed.

## Commands

```bash
cd /home/qinhaiyan/glm52-goal-runs/23-dp_allgather_production/kernel-harness

serving_native/run.sh --list
serving_native/run.sh --describe dp_allgather_decode_m16
serving_native/run.sh --describe dp_sumlen_gather_prefill

# CPU-only campaign validation.
profile/dp-allgather-production-b200-20260722/harness/validate_cpu.sh

# TP4 diagnostics and profiling self-enter the required four-GPU lock wrapper.
profile/dp-allgather-production-b200-20260722/harness/run_tp4_diagnostic.sh \
  --workload tp4_allgather_decode_m16 \
  --replicates 1 \
  --candidate serving_native/candidates/allgather_grouped_broadcast.py \
  --session UNIQUE_TP4_SESSION
profile/dp-allgather-production-b200-20260722/harness/run_tp4_profile.sh \
  tp4_allgather_decode_m16 \
  serving_native/candidates/allgather_grouped_broadcast.py \
  --nccl-proto LL

# Print, but do not execute here, the external eight-B200 acceptance manifest.
profile/dp-allgather-production-b200-20260722/harness/print_external_tp8_acceptance.sh \
  "$(pwd)/serving_native/candidates/allgather_grouped_broadcast.py" \
  UNIQUE_TP8_SESSION
```

Candidate comparisons alternate reference/candidate order on every repeat and
report the median of paired latency ratios. Distributed samples use the maximum
CUDA-event latency across all ranks. The target environment must provide the
same `deep_ep` package as the SGLang image; the lightweight Kernel-Harness venv
may not contain it. Point `KERNEL_HARNESS_PYTHON` at that environment when
needed.

The campaign oracle admits only completed three-session bundles whose individual
results record at least five warmups and 30 repeats, clean pre-session source
status, matching loaded imports, explicit candidate applicability, and the full
graph correctness contract. Smoke/profiler runs and any directory containing an
`INCOMPLETE.txt` marker remain visible but cannot enter the local gate.
Three separately labeled `--replicates 1` bundles are equivalent to the default
three-launch bundle and reduce the chance that an unrelated scheduler violation
invalidates already completed sessions.

The decode AllGather tasks capture and replay the call inside
`GroupCoordinator.graph_capture`, so the source-expected stock dispatch is PyNCCL
with stable caller-owned pointers. The runner poisons the output before correctness, checks
exact rank-major values and aliasing, verifies that the input is unchanged, and
performs three graph replays. It records ordered per-rank samples and uses their
maximum as the serving-step latency.

`dp_sumlen_gather_prefill` and `tp4_dp_sumlen_gather_prefill` call the actual
`_dp_gather_via_all_reduce` function with production SUM_LEN buffer geometry.
`dp_allgather_prefill` and `tp4_allgather_prefill` remain MAX_LEN alternate-path
diagnostics and must not be cited as the default eager prefill path.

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
timing. The reference candidate is intentionally neutral and is useful for
validating a target node.

The AllGather examples all use the caller-provided output: `allgather_torch.py`
is an eager-only c10d probe and fails closed for CUDA Graph replay,
`allgather_pynccl_native.py` is a neutral direct PyNCCL control, and
`allgather_grouped_broadcast.py` compares PyNCCL's grouped broadcast path without
an allocation or copy adapter.

Treat wins below 3% as noise unless the target deployment has established a
tighter paired noise floor. A candidate is not serving-ready until the complete
SGLang request workload and overlap region also improve.

Promotion is evaluated independently for each `operator x M` bucket. A win at
M16 may be deployed only for M16 while M32 keeps the stock SGLang path; both
buckets do not need to win. Configure that policy in SGLang with, for example,
`SGLANG_GLM52_OPT_OPS=q_b_proj` and
`SGLANG_GLM52_OPT_M_BUCKETS=q_b_proj:16`.

## Superseded synthetic tasks

- `index_k` + `index_weights` are replaced by `indexer_wk_weights_decode_m16/m32`.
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
