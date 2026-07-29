# GLM-5.2 Task 25 final report

## Terminal disposition

**NO REPLACEMENT.**

All four implementations are correct: the required three-kernel Triton
portfolio and the one evidence-gated CUDA fallback reproduce the production
FP8 E4M3 bytes and packed `int32` UE8M0 words, preserve the output ABI, and
pass eager plus independently captured CUDA Graph replay. The optimized leaf
is materially faster once host dispatch is removed by graph capture.

The mandatory containing region is decisive, however. None of its ten
candidate lanes passed the rule that pooled, order-balanced, AB-median, and
BA-median speedups must each be finite and at least `1.03x` in every one of
three independent series. The strongest CUDA aggregate was only `1.020408x`
pooled, and its weakest required per-series estimator was `1.016345x`.
Overall, `0/10` candidate region lanes passed.

This result fails locally before checkpoint-backed TP8 acceptance is relevant.
It is neither a production win nor an external-acceptance candidate. The
production default remains stock:

```bash
export SGLANG_GLM52_OPT=0
unset SGLANG_GLM52_SWIGLU_QUANT_VARIANT
```

No side-channel winner file exists at either configured location.

## What was built

- Triton `row2048_w8`: one program per live row
- Triton `split1024_w4`: two programs per live row
- Triton `group512_w1`: four group-owned programs per live row
- CUDA `cuda_valid_cta`: the audited stock vectorized body with the padded
  `8192`-CTA launch replaced by the host-known `M * topk = 128/256` grid

Every implementation is one launch, reads device-resident expert counts,
keeps the SwiGLU product in FP32, directly emits FP8 plus four packed UE8M0
scale words per row, and introduces no scale adapter, transpose, pack,
zero-fill, or host count read.

The production integration is default-off and requires all of:

```text
SGLANG_GLM52_OPT=1
SGLANG_GLM52_OPT_PROFILE=task25_swiglu_quant
SGLANG_GLM52_OPT_OPS includes moe_swiglu_quant
SGLANG_GLM52_SWIGLU_QUANT_VARIANT=<explicit bounded variant>
```

Unsupported automatic requests select stock before candidate launch.
Explicitly selected candidate errors propagate; stock is not retried.

## Decisive measurements

The table reports the CUDA fallback because it was the terminal full-matrix
candidate. `min-series` is the minimum of all four required estimators over
the three independent series.

| Bucket | Mode | stock region (us) | candidate region (us) | pooled | order-balanced | min-series | Gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| M16/em4 | eager | 231.504 | 227.936 | 1.015654 | 1.015975 | 1.013736 | fail |
| M16/em4 | graph | 231.552 | 227.360 | 1.018438 | 1.018088 | 1.010620 | fail |
| M16/em5 | eager | 231.440 | 227.456 | 1.017515 | 1.017045 | 1.010374 | fail |
| M16/em5 | graph | 231.520 | 227.456 | 1.017867 | 1.017943 | 1.009697 | fail |
| M32/em8 | eager | 232.144 | 228.368 | 1.016535 | 1.017976 | 1.011395 | fail |
| M32/em8 | graph | 231.536 | 227.520 | 1.017651 | 1.016807 | 1.008648 | fail |
| M32/em9 | eager | 232.000 | 227.360 | 1.020408 | 1.018719 | 1.016345 | fail |
| M32/em9 | graph | 231.472 | 227.584 | 1.017084 | 1.017796 | 1.008788 | fail |

The best Triton variant was also measured in the M16/em4 region:

| Mode | pooled | order-balanced | min-series | Gate |
| --- | ---: | ---: | ---: | --- |
| eager | 1.013375 | 1.011677 | 1.009492 | fail |
| graph | 1.018008 | 1.018139 | 1.014017 | fail |

The CUDA leaf graph lanes pass strongly (`1.507x` to `1.635x` pooled), but
all eager leaf lanes fail because the callable candidate path includes Python
dispatch/allocation work between stream-event brackets. Stock-v-stock eager
leaf controls exhibit the same systematic asymmetry (`0.916x` to `0.958x`
pooled), so eager leaf results are not promoted. Region identity controls are
stable near `1.0x`, and the region failure is independent of this leaf-control
caveat.

## Correctness and attribution

- 4 variants × 12 adversarial eager cases passed.
- FP8 byte mismatches: zero in every recorded case.
- Packed scale-word mismatches: zero in every recorded case.
- Inactive rows retained poison; output and scale storage are distinct.
- Every candidate fed unchanged stock W2 successfully at M16 and M32.
- Independent graph captures mutate inputs and counts, poison outputs before
  replay, replay deterministically, and contain exactly one leaf kernel node.
- Region graphs contain exactly three kernel nodes in the same order:
  unchanged stock W13, stock-or-candidate activation, unchanged stock W2.
- Production dispatch tests prove default-off stock, exact-bucket candidate,
  pre-launch automatic fallback, and no fallback after a candidate error.

## Profile-guided stopping decision

Nsight Compute was used only to answer whether a CUDA fallback could plausibly
recover enough latency to cross the region gate. It showed that the stock
kernel launches `8192` CTAs and wastes most of them scanning expert counts.
Triton reduces that to `128` CTAs, but the resulting small grid is
latency-bound rather than bandwidth-bound. The best Triton ordinary-profiler
latency was `2.624 us`; the bounded CUDA fallback reached `2.527 us`, only
`0.097 us` better. The surrounding stock W13 and W2 consume roughly `220 us`,
so a broader leaf-kernel search cannot close the remaining region gap.

The optional W13 epilogue route was therefore not attempted: it changes the
attribution boundary and cannot rescue a mandatory standalone route that
already failed.

## Revisions

- Kernel-Harness exact base:
  `d432ea821494b591d6f5bbbf2adb4301c4ce6579`
- Kernel-Harness source commit:
  `f48bba19ac5017ac82c51d7c9d22bf9ab4acca81`
- SGLang exact base:
  `1c671bf3a30360100e7947c87e0c873a387ad0be`
- SGLang source commit:
  `03b41db52f955d9816a62f393233936449e42553`

All official performance results captured both source commits with clean
candidate and harness provenance. The final evidence commits are recorded in
the repository histories; nothing was pushed.
