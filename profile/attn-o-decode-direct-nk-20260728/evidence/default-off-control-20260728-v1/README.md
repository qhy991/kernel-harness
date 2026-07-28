# Default-off control against unmodified SGLang HEAD

This bundle isolates the two costs that are present even when task 27 is
disabled:

- the missing-marker `getattr` branch around each MLA O projection, compared
  with the exact direct O-call statement from unmodified SGLang commit
  `0a723222cf653758dcf5ad677453b226f1981444`;
- the one startup runner-identity comparison in
  `process_weights_after_loading_block_quant`, compared with the exact method
  compiled from that same unmodified commit.

The measured task source was
`e57b4048a0b823e51baa48cd02a44290e4a3e9ea`. The measured Kernel-Harness
source was `fb525d9ece5c84eeb10f7209afc47f6d1edbf532`, which contains exact
task00 V2 commit `c1c48c3d1e826c243727ed45d52ef8dbfeb3f701` as an ancestor.
Both worktrees were clean.

## Result

The CPU-only control did not initialize CUDA. Across three AB/BA/AB series,
the maximum positive median delta was 26.7611 ns for the O-call marker branch
(250 ns budget) and 92.90197 ns for the post-load identity comparison
(1000 ns budget).

The single-B200 control ran in one scheduler-wrapper invocation on physical
GPU 1, UUID `GPU-5b9be10b-5bfc-b658-9b31-f7ae8516dc54`. It compared the
unmodified direct call statement with the patched missing-marker statement
around the same packed stock O projection:

| Bucket | Three HEAD / patched-default-off median speedups | Result |
|---|---|---|
| M16 | 1.001388 / 1.000780 / 0.994735 | pass |
| M32 | 1.003028 / 0.993755 / 0.989964 | pass |

The fixed no-regression floor was 0.97 per series. The worst observed delta
was a 1.00% slowdown. Outputs were exact; both sides produced the same two
CUDA profiler events and the same two CUDA Graph kernel nodes; no import,
shared-object, cache, candidate-artifact, or JIT change occurred during any
timed series. The task flag and legacy GLM52 flag were both zero.

`cpu.json` and `gpu.json` are byte-for-byte copies of the accepted cache
artifacts. The post-measurement independent auditor at Kernel-Harness commit
`9a841528088a997f04affc39a96affbce0ceff3f` recomputes committed source/AST
identity, every paired metric from raw samples, thresholds, kernel identities,
graph topology, runtime-state cleanliness, repository provenance, and the
exact V2 ancestry. Its reports are under `audits/`.

This is a focused statement/method control, not checkpoint-backed server
acceptance. Production remains default-off.
