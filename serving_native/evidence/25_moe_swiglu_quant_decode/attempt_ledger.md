# Task 25 attempt ledger

## 1. Warm start and contract closure

Ran `python3 testbench/bin/brief.py moe_swiglu_quant_decode` before changing
the kernel. There was no reproducible current-contract result for this
serving-native fused boundary. Read every prior-evidence file named by the
plan, including Goal 06's packed W2 work and Goal 24's final W13 reachability
evidence.

Closed the actual DeepEP low-latency → W13 → activation/quant → W2 → combine
route, exact packed ABI, stock symbol, semantic mode, graph behavior,
environment versions, disk threshold, and build support before implementation.

An early generic stock-versus-stock correctness attempt compared poisoned
inactive scale storage as if it were live output. It failed in the validator,
not the kernel. The comparator was corrected to compare live rows while
separately enforcing inactive poison preservation.

## 2. Mandatory Triton portfolio

### `row2048_w8`

Outcome: correct; fastest Triton leaf; abandoned for promotion.

One program owns one live 2048-wide output row. It removes padded stock CTAs,
uses FP32 activation math and direct UE8M0 packing, and measured 2.624 us
versus the 7.583 us ordinary-profiler stock leaf at M16. The M16/em4
containing region nevertheless failed both eager and graph 1.03 gates.

### `split1024_w4`

Outcome: correct; slower than row variant; abandoned.

Two programs own each live row. It measured 2.655 us in the bounded leaf
probe, so it offered no region-level advantage over `row2048_w8`.

### `group512_w1`

Outcome: correct; slowest Triton point; abandoned.

Four group-owned programs cover each live row. It measured 2.816 us and used
more registers than the row/split kernels, so it was not promoted.

All three variants passed exact FP8/packed-scale, W2-consumption, poison,
eager, graph, and fail-closed correctness.

## 3. Concrete NCU question

Question: after the best correct Triton kernel missed the containing-region
gate, was enough leaf latency still recoverable for a bounded CUDA fallback
to plausibly reach 1.03?

NCU showed stock's 8192-CTA count-scanning grid, while Triton's 128-CTA grid
had no spills, low DRAM utilization, and long-scoreboard pressure consistent
with small-grid memory latency. Region arithmetic required an activation
near 1.6 us; even eliminating activation entirely offered only about 1.037x.
This made one conservative CUDA attempt reasonable, but did not justify a
broad search.

## 4. Evidence-gated CUDA fallback

### `cuda_valid_cta`

Outcome: correct; leaf graph win; containing-region failure; abandoned.

This route kept the exact stock vectorized CUDA body and changed only the grid
from 8192 padded CTAs to 128/256 host-known routed CTAs. It measured 2.527 us,
only 0.097 us faster than Triton. It passed all correctness and graph gates,
then ran the complete 16-lane CUDA matrix plus 16 identity controls.

All four leaf graph lanes passed, all four eager leaf lanes failed with a
disclosed wrapper-timing asymmetry, and all eight required containing-region
lanes failed below 1.03. No further CUDA mapping, vector width, or reduction
search was supported by the profile.

## 5. Production dispatch validation

Several initial validator runs exposed validator-only defects:

- graph capture attempted an unsupported `keep_graph=True` argument;
- a mocked runtime accepted a stale keyword set;
- an environment-cache reset called the wrong cache method.

These were repaired in the task harness. The final production dispatch run
passes default-off stock, exact armed selection, automatic pre-launch
fallback, and post-selection error propagation with no stock retry.

## 6. Optional W13 epilogue

Outcome: not attempted.

The plan permits this only after standalone attribution. The standalone
activation candidate already failed the mandatory containing-region gate,
and the measured CUDA-over-Triton delta was too small to justify changing the
W13 attribution boundary. Goal 24 and Goal 26 stock GEMMs remained untouched.

## 7. Terminal decision

The complete official corpus contains 34 results and 102 series. All 10
candidate containing-region lanes failed the per-series four-estimator 1.03
rule. Per the plan, Task 25 terminates as **no-replacement** with production
default off.

No prohibited host count read, FP32 scale adapter, second packing kernel,
transpose, zero-fill, unsafe buffer reuse, wrapper-only substitution, global
knob, or blind autotune was introduced.
