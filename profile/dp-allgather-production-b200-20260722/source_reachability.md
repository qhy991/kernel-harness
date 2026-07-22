# DP AllGather source reachability

Status: the production call chain is source-mapped and the exact serving-native
ABI has locked TP4 runtime, CUDA Graph, NCCL, and topology evidence. The live
TP8 GLM layer, model pointers, and containing-region consumer trace remain
external. No four-rank observation here is a production-performance claim.

## Frozen deployment

The isolated SGLang checkout's B200 balanced GLM-5.2 recipe uses `--tp 8 --dp 8
--enable-dp-attention --moe-a2a-backend deepep` in
`docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`. It does not by itself prove
which decoder layers invoke a DP AllGather; that requires a live model trace.

The production acceptance shapes remain BF16 `[16, 6144]`, `[32, 6144]`, and
`[4096, 6144]` per rank at world size 8. The local diagnostic shapes are the
separately named TP4 workloads. Local decode M is never divided by world size.

## Source-mapped call chain

The source-level path that can reach the target is:

1. `GlmMoeDsaForCausalLM` inherits `DeepseekV2ForCausalLM.forward`, which runs
   `DeepseekV2Model` and each `DeepseekV2DecoderLayer.forward`. After attention,
   that decoder calls `LayerCommunicator.prepare_mlp` and then passes the
   returned hidden states directly to `self.mlp(...)`.
2. `LayerCommunicator.prepare_mlp` selects a communication function in
   `python/sglang/srt/layers/communicator.py`.
3. `CommunicateWithAllReduceAndLayerNormFn._gather_hidden_states_and_residual`
   obtains the caller-owned global DP buffer and calls `dp_gather_replicate` or
   `dp_gather_partial`.
4. `python/sglang/srt/layers/dp_attention.py::_dp_gather` selects either the
   MAX_LEN AllGather path or the SUM_LEN zero/copy/AllReduce path.
5. With MAX_LEN and attention TP size 1,
   `_dp_gather_via_all_gather` calls
   `get_tp_group().all_gather_into_tensor(global_tokens, local_tokens)`.
6. `python/sglang/srt/distributed/parallel_state.py::GroupCoordinator._all_gather_into_tensor`
   writes directly into the caller-provided output. It selects PyNCCL when that
   communicator is enabled (or symmetric memory is active), otherwise
   `torch.distributed.all_gather_into_tensor`.
7. `python/sglang/srt/distributed/device_communicators/pynccl.py::PyNcclCommunicator.all_gather`
   calls `ncclAllGather` when `sizes` is absent. The alternate `sizes` path is a
   grouped sequence of NCCL broadcasts and is not assumed equivalent in latency.

The intended ABI is contiguous BF16 local input `[M, 6144]`, caller-owned output
`[world_size * M, 6144]`, rank-major ordering, asynchronous work on the current
CUDA stream, and no setup/allocation/copy inside the measured operation. Runtime
tests must prove all of those facts, including input/output addresses and aliasing.

At TP=DP=8 and attention TP=1, the source mapping assigns attention-DP rank equal
to TP rank. TP groups are contiguous ascending global ranks, so output chunk `r`
is contributed by global rank `r`; the TP4 diagnostic analog is `[0,1,2,3]`.
The runtime exact-value oracle still verifies this rather than trusting the map.

## Decode reachability

`DpPaddingMode.get_dp_padding_mode(False, [M] * DP)` chooses MAX_LEN for balanced
decode. Decode CUDA graphs use `DpPaddingMode.get_default_mode_in_cuda_graph()`,
which is MAX_LEN on CUDA. `GroupCoordinator.graph_capture` enables PyNCCL inside
the graph-capture stream. This makes the MAX_LEN PyNCCL/NCCL path source-reachable
for the M16 and M32 graph buckets.

Still pending from a live server or equivalent TP8 runtime trace:

- the exact GLM-5.2 layer/caller and whether it is a dense-layer boundary, logits
  boundary, or another consumer;
- TP group ranks and rank order;
- backend selected at capture and replay;
- NCCL algorithm/protocol and kernel identity;
- input/output pointers, capture stream, replay stream, graph hit count, and the
  immediate consumer's stream/dependency.

`LayerScatterModes._compute_mlp_mode` selects SCATTERED for sparse MoE layers when
the DeepEP A2A backend is active. Therefore this audit does not claim that every
sparse GLM-5.2 MoE layer reaches the DP AllGather. Runtime layer IDs and consumers
are required before attributing a serving bottleneck to this call chain. Dense
layers can still gather with the default `moe_dense_tp_size`, and the final logits
path can gather while DP LM-head is disabled. This hidden-size-6144 workload maps
to the dense-layer bridge, where the returned caller buffer is passed directly
to dense `self.mlp`; a live trace must identify which
of these consumers generated any measured serving event.

The audited balanced B200 recipe does not pass `--enable-symm-mem`. Registered or
symmetric-memory alternatives would therefore change the live storage ABI and are
not deployable here if they add a timed allocation, registration, or copy.
The production engine also resolves this recipe to `NCCL_CUMEM_ENABLE=0`,
`NCCL_NVLS_ENABLE=0`, `CUDA_DEVICE_MAX_CONNECTIONS=8`, and
`CUDA_MODULE_LOADING=AUTO`. The diagnostic and external command manifests freeze
those values and clear inherited algorithm/protocol/library overrides; a named
configuration attempt must record any deliberate override separately.

## Prefill reachability correction

For extend/prefill with DP size greater than one,
`DpPaddingMode.get_dp_padding_mode(True, ...)` selects SUM_LEN in the ordinary
path. `_dp_gather` then invokes `_dp_gather_via_all_reduce`, not AllGather. A
captured breakable-prefill graph may explicitly force MAX_LEN, but this is a
separate mode whose production enablement must be proved from the launch and trace.

Consequences for this campaign:

- `dp_sumlen_gather_prefill` and `tp4_dp_sumlen_gather_prefill` call the exact
  `_dp_gather_via_all_reduce` symbol with the production SUM_LEN global-buffer
  geometry.
- `dp_allgather_prefill` and `tp4_allgather_prefill` are retained only as explicit
  MAX_LEN alternate-path diagnostics.
- Their timings must not be reported as the default balanced prefill path.
- A live default-prefill bottleneck should pivot to a separately named SUM_LEN
  containing-region workload rather than silently changing these fixed workloads.

## TP8 live runtime evidence checklist

| Fact | Decode M16 | Decode M32 | Default prefill | MAX_LEN prefill alternate |
|---|---|---|---|---|
| Caller and layer ID | Source-mapped; live layer pending | Source-mapped; live layer pending | Source-mapped; live layer pending | Source-mapped; live layer pending |
| Group rank list | Pending | Pending | Pending | Pending |
| Backend / NCCL version | Pending | Pending | Pending | Pending |
| NCCL algorithm / protocol / kernel | Pending | Pending | Not assumed AllGather | Pending |
| Input/output pointers and ownership | Pending | Pending | Pending | Pending |
| Capture/replay stream and graph hits | Pending | Pending | Pending | Pending |
| Exact rank order and values | Pending | Pending | Pending | Pending |
| Immediate consumer and dependency | Pending | Pending | Pending | Pending |
| NVLink traffic | Pending | Pending | Pending | Pending |

No row may be changed from Pending based only on a static code path or a TP4 result
standing in for TP8. The independently named TP4 facts follow instead.

## TP4 production-ABI runtime facts

The locked TP4 smoke and decode sessions prove only the four-rank diagnostic
analog. They do not identify a live GLM layer and cannot clear any TP8 item above.

- Group `tp:0` contains ascending global ranks `[0, 1, 2, 3]`; each rank reports
  c10d backend `nccl`, a present/available PyNCCL communicator, `libnccl.so.2`,
  NCCL `2.28.9`, and symmetric memory disabled.
- On decode graph capture, runtime state selects the graph-enabled PyNCCL branch.
  The runner deliberately leaves its own `reference_observed=null` because it
  cannot infer a kernel from Python dispatch. The separate stock M16 Nsight/NCCL
  TRACE capture identifies a 196,608-byte, 32-channel
  `ncclDevKernel_AllGather_RING_LL` launch under auto selection.
- Each rank's local tensor is contiguous BF16 `[M, 6144]`; output is a distinct,
  caller-owned contiguous BF16 `[4*M, 6144]` buffer. Exact rank-pattern values,
  rank-major order, caller-output aliasing, input immutability, and output poisoning
  checks pass.
- The timed graph contains the collective. A separately captured off-timing
  producer, collective, and dependent-consumer ordering graph uses the
  coordinator capture stream and replays from the current stream. Three exact
  ordering replays pass for reference and every completed grouped/direct-PyNCCL
  candidate.
- `nvidia-smi topo -m` is stable at SHA-256
  `5798bf8fdb5c04b1cd5fab8c7f0656fdb0aa2284d8cf8198f0c305edeea44726` and
  reports `NV18` between every GPU pair on physical GPUs 0-3.

The dependent consumer in this microbenchmark is an exact stream-order sentinel,
not the full dense MLP. The precise live GLM dense-layer ID, model tensor addresses,
and containing-region latency therefore remain external validation blockers.
