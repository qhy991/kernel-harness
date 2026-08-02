# B300 steady-graph fusion-boundary audit

`stock-fusion-boundaries-20260802.json` was generated from the stock fixed-KV
decode trace with `testbench/bin/analyze_cuda_graph_fusion_boundaries.py`. It
selects graphId 2, containing 3,041 nodes per replay, 47 complete replays and three
reported streams on the representative rank.

The report is a candidate miner, not a dependency oracle. Nsight's exported SQLite
does not contain CUDA Graph edges. Reported-stream neighbors are repeated temporal
adjacencies; negative gaps are preserved because persistent DeepEP kernels,
programmatic-dependent launch, or timestamp semantics can overlap neighbors.
Every proposed fusion still requires source-level tensor-flow proof.

Source inspection confirms this repeated 75-layer MoE chain:

`router projection -> split-K reduce -> router top-k -> padded-ID mask -> int64 copy -> DeepEP dispatch -> W13 -> SwiGLU+quant -> W2 -> DeepEP combine -> shared/routed BF16 add -> next-layer add+RMSNorm -> group quant -> DeepGEMM`

The first implemented source-proven opportunity is the router producer-to-DeepEP
ID ABI fusion. Other high-value candidates are deliberately kept separate:

- `shared/routed add -> next-layer add+RMSNorm -> quant`: 74 complete inter-layer
  contexts; ordinary reassociation is invalid because the existing BF16
  intermediate round is observable. A three-input fused kernel must reproduce
  `(bf16(shared + routed) + residual)` before normalization.
- `per_token_group_quant -> dynamic DeepGEMM`: 231 contexts/replay and about
  396.9 us/replay in the quant producer. Eliminating it requires a DeepGEMM
  prologue or persistent producer/consumer design that preserves packed UE8M0
  scales; it is not an epilogue-only change.
- `DeepGEMM -> fused_add_rmsnorm`: 78 contexts/replay and about 352.1 us/replay in
  the normalization consumer. RMSNorm is a row reduction with an observable
  residual write, so a conventional GEMM epilogue is insufficient; a cooperative
  or two-phase megakernel is required.

Large DeepEP rank max/min duration ratios are not ranked as removable fusion time.
Earlier arrival analysis showed the resident wait dominates those durations and
the post-arrival communication tail is small. Optimization starts at the confirmed
compute ABI nodes adjacent to communication, then returns to the unchanged
distributed serving gate.
