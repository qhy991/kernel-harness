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
cd /home/qinhaiyan/Kernel-Harness

serving_native/run.sh --list
serving_native/run.sh --describe dp_allgather_decode_m16

# One-GPU production ABI
serving_native/run.sh linear_indexer_wq_b_decode_m16 \
  --candidate serving_native/candidates/reference.py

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
  --candidate serving_native/candidates/reference.py \
  --execution-mode eager --stream nondefault
CUDA_VISIBLE_DEVICES=0,1,2,3 \
  serving_native/run.sh tp4_allreduce_decode_m32 \
  --candidate serving_native/candidates/reference.py \
  --execution-mode cuda_graph --stream nondefault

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

The three TP4 AllReduce names are routed to the narrow
`tp_allreduce_runner.py`; the other 36 workloads retain the generic runner's
existing behavior. These direct coordinator calls are standalone TP4
diagnostics, not proof of a reachable GLM serving caller/ABI and never TP8
evidence. CUDA Graph mode fails closed unless `--stream nondefault` is explicit.

The AllReduce runner alternates two bounded signed BF16 variants of a 127-period
two-dimensional row/column hash (including a cross term) with independently
computed exact sums. TP4 partial and final sums stay in BF16's
consecutive-integer range, so the oracle is exact for every reduction order.
Changing every element between consecutive calls prevents a persistent graph
output from passing with a stale prior result. The runner requires exact values,
dtype, device, shape, stride, immutable source state, destructive-input
poststate, and the reference input/output alias
contract. Candidate inputs are a read-only mapping; candidate setup hooks are
forbidden, and input/coordinator/probe state is guarded after import and every
candidate call. Directory candidates receive a full recursive manifest in the
result, excluding only generated `__pycache__` directories and `.pyc` files;
compiled artifacts and all other files remain included.

Every AllReduce sample restores its selected variant and poisons preallocated
consumer/probe buffers before timing. It records both collective-only latency
and a consumer-inclusive ready-region latency. The latter ends after a
full-tensor same-stream negation plus a position-sensitive gather; both are
checked exactly on every sample. This exposes a missing internal-stream join for
any tensor element. After restoration and selected-stream synchronization, the
four same-host ranks CPU-all-gather monotonic timestamps, choose one common
deadline 5 ms after the latest arrival, and busy-wait before recording their
start events. The gathered arrivals, common target, and actual host record
brackets are persisted; the goal campaign rederives the 5 ms target and rejects
an actual rank envelope above 0.5 ms. Rare host preemption retries the whole
logical A/B pair for at most ten physical attempts. Admission uses only the
scheduled-start host metadata and never collective or ready-region latency. The
logical A/B order stays fixed across an attempt, while the exact input variant
alternates on every physical pair so stale private graph output cannot survive
into an accepted attempt. Every attempt in a completed result is retained
chronologically; the accepted arrays are projections used for summaries and the
paired rank-max ready-region p50 performance gate. Exhausting the fixed attempt
budget writes a separate non-selectable `*.alignment_failure.json` ledger and
fails the run instead of shortening the sample.
Raw per-rank samples, input variant, A/B order, and alignment-attempt ledger are
persisted under `runs/serving_native/<task>/<run_id>/result.json`. Only the
measured repeats are enclosed in the stable NVTX range recorded in the JSON.
Rank 0 owns that range; CPU-group barriers after its push and before its pop
make it a single process-tree profiler trigger that encloses work from all four
ranks. A profile therefore contains every accepted and rejected physical pair;
consumers reconcile graph/kernel call counts against `measurement_attempts` and
exclude rejected timings from summaries and gates.

Normal TP AllReduce shutdown first resets every captured candidate/reference
graph, then rendezvouses on the TP CPU group. It does not destroy an NCCL process
group while a raw c10d graph is live or enqueue a new NCCL barrier after graph
replay; the outer command exit/status receipt therefore covers graph and
process-group teardown, not merely result serialization.

For a short reachability run, set `SGLANG_ALL_REDUCE_TRACE` before launch to an
explicit evidence-directory path. Buffered per-rank traces are flushed only
after measurement. Trace-enabled timings are ineligible for the performance
gate, and the reachability artifact exits nonzero after persisting its result if
any rank has no records or reports a trace-hook failure. Python observes graph
capture, not replay; correlate the recorded NVTX range and kernel names in
Nsight Systems for replay proof.

The runner pins the reference process to `SGLANG_GLM52_OPT=0` after consuming
any worker side-channel env file, so a stale deployment configuration cannot
silently replace the baseline.

## Candidate contract

A candidate exports:

```python
def run(inputs, runtime):
    return runtime.reference(inputs)
```

For the three TP4 AllReduce tasks specifically, `inputs` is read-only at the
mapping level and no `setup` hook is accepted. One untimed correctness call is
guaranteed before measurement for lazy candidate initialization. A candidate
directory must use `candidate.py` as its entry point and is recorded as a full
manifest.

`candidates/allreduce_torch.py` is the raw in-place c10d/NCCL comparison.
`candidates/allreduce_torch_outplace.py` clones first to preserve an
out-of-place reference ABI; that timed clone is intentional adapter tax, not a
free setup transformation.

`runtime.reference(inputs, config=...)` keeps the exact production call while
allowing a DeepEP `Config` dictionary to be tuned. A replacement collective or
kernel may instead return its own tensor/tree. Correctness is checked before
timing. The reference candidate is intentionally neutral and is useful for
validating a target node.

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
