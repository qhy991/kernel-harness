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

`router projection -> split-K reduce -> router top-k -> padded-ID mask -> int64 copy -> DeepEP dispatch -> W13 -> SwiGLU+quant -> W2 -> DeepEP combine -> scaled shared/routed BF16 add -> next-layer add+RMSNorm -> group quant -> DeepGEMM`

The first implemented source-proven opportunity is the router producer-to-DeepEP
ID ABI fusion. It landed in SGLang as `a33044fd7`; its paired one-node CUDA Graph
boundary saves 0.848 us/layer at p50. The next source-proven opportunity is now
also implemented: the post-MoE split output crosses only a trivial SCATTERED
layer seam and is consumed by a three-input add+RMSNorm+quant megakernel. The
original `fae1e9c`/`f81935b09` implementation omitted the live routed coefficient
and is superseded by the corrected scaled contract and production evidence below.

The current dependency-chain ranking is:

1. `scaled shared/routed add -> next-layer add+RMSNorm -> quant`: closed. In the
   production 8-rank trace, 74 three-node contexts become 74 one-node contexts,
   deleting 148 graph nodes. Boundary p50 falls from 7.008 to 6.656 us
   (1.0529x, 0.352 us/layer); fixed-32K-KV/global-BS-128 serving is neutral at
   +0.10% median with a regressed mean, so the candidate remains default-off.
2. `q_a RMSNorm -> per-token quant -> {q_b projection, DSA}`: closed as an
   opt-in producer fusion. Exact matching finds 78 H=2048 contexts, not the
   unrelated 79th RMSNorm from generic name matching. The source is the
   non-contiguous `qkv_a[:, :2048]` view with stride `(2624, 1)`, and normalized
   BF16 remains a live DSA input. The formal Harness task is exact and wins 6/6
   shapes at 1.6786x geomean. Production v2 deletes exactly 78 graph nodes and
   lowers the two-node boundary p50 from 4.256 to 3.936 us (1.0813x); rank-median
   full-graph p50 improves by about 0.419%. An order-balanced, unprofiled 32K-KV /
   global-BS-128 A/B gives a conservative +0.103% median and +0.094% mean win.
   The gain is real but small, so the provider remains default-off.
3. `per_token_group_quant -> dynamic DeepGEMM`: 390 of 411 quant nodes in the
   representative replay belong to the three dominant DeepGEMM consumer
   classes. Their quant-producer p50 totals are about 934.6 us/replay. A naive
   GEMM prologue is not acceptable because each N tile would redundantly
   quantize the same activation row. This requires a persistent producer /
   consumer schedule, cluster-visible staging, or another design that proves
   each activation group is quantized once.
4. `W2 -> DeepEP combine`: high compute/communication adjacency, but the tested
   padded registered-buffer zero-copy path is closed. Its logical N is 6144
   while the physical stride is 6240; eager p10 regressed to 0.9520 and CUDA
   Graph replay hit an illegal access. Reopening it requires a new backend ABI
   or epilogue mechanism, not another relaxed-contiguity patch.
5. `DeepGEMM -> row reduction`: conventional epilogue fusion is insufficient
   for RMSNorm because the norm needs a row-wide reduction and the residual
   write remains observable. Consider only a bounded two-phase design with a
   measured containing-region ceiling; do not expand it into a whole-layer
   megakernel.

Two candidate classes are deliberately not reopened. The production
`W13 -> SwiGLU+quant -> W2` path is already memory-bound and prior containing
regions did not clear their gate, while whole-layer megakernels have a negative
measured precedent. The viable surface is a source-proven two-to-four-op seam
that removes a real materialization or ABI transform.

The raw communication imbalance is diagnostic rather than a fusion budget. In
this trace one dispatch graph node reaches a 20.6x rank max/min mean-duration
ratio, but the aligned steady distribution has only about 4.6 us p50 start skew
and 2.1 us p50 duration spread; rare profiler tails dominate the larger ratios.
DeepEP resident waiting and PDL overlap must be separated from the post-arrival
critical tail before any communication time is declared removable.

Earlier high-value candidates retained for historical context were:

- `shared/routed add -> next-layer add+RMSNorm -> quant`: 74 complete inter-layer
  contexts; ordinary reassociation is invalid because the existing BF16
   intermediate round is observable. The serving audit additionally proved
   that this backend leaves `routed_scaling_factor=2.5` for the add site. The
   corrected kernel reproduces `(bf16(shared + 2.5*routed) + residual)`.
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
