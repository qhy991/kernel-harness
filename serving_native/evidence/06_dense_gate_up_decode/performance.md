# Task 06 performance evidence

## Protocol

Every CUDA command was admitted through
`/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh`. Final performance
results all ran on physical GPU 1
(`GPU-5b9be10b-5bfc-b658-9b31-f7ae8516dc54`) at P0, with 1965 MHz SM and
3996 MHz memory clocks recorded around each lane. Task-local Torch, Triton,
TVM-FFI, DeepGEMM, CUDA, and XDG caches were used.

For every final lane:

- stock and candidate coexist in one process and use the same tensors, caller
  stream, output ownership, and execution mode;
- exact-shape JIT and warmup finish before timing or graph capture;
- `SGLANG_JIT_DEEPGEMM_PRECOMPILE=0` prevents an unbounded JIT sweep;
- three independent order-alternating AB/BA series retain raw samples;
- pooled, AB-median, BA-median, and
  `sqrt(AB-median * BA-median)` order-balanced speedups are independently
  recomputed by `serving_native/audit_result.py`;
- every estimator in every series must be finite and at least `1.03x`;
- CUDA Graph reference and candidate are independently captured;
- an identity candidate is always rejected as a performance win.

The promotional timer is a CUDA-event submission-to-device-completion boundary
around one Python boundary invocation. Eager results also retain one untimed
CUPTI kernel-duration capture as a diagnostic; it is never a promotional
estimator.

## Final candidate matrix

`Series` reports the pass/fail result for each of the three independent
series.

| Boundary | Mode | Gate | Pooled | AB median | BA median | Balanced | Series | Stock us | Candidate us |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M16 standalone shared prefix | graph | pass | 1.098833 | 1.133233 | 1.079872 | 1.106231 | P/P/P | 22.592 | 20.560 |
| M16 standalone shared prefix | eager | pass | 1.636995 | 1.532710 | 1.865069 | 1.690742 | P/P/P | 135.648 | 82.864 |
| M16 BF16-caller apply | graph | pass | 1.398864 | 1.391204 | 1.404922 | 1.398046 | P/P/P | 19.696 | 14.080 |
| M16 BF16-caller apply | eager | pass | 1.422262 | 1.401235 | 1.503827 | 1.451625 | P/P/P | 114.896 | 80.784 |
| M16 prequantized leaf | graph | **fail** | 1.054121 | 1.082474 | 1.057789 | 1.070060 | P/F/P | 13.712 | 13.008 |
| M16 prequantized leaf | eager | **fail** | 1.067778 | 0.986223 | 1.130952 | 1.056111 | F/F/P | 30.752 | 28.800 |
| M16 gate-up plus SwiGLU | graph | **fail** | 0.876950 | 0.896491 | 0.892123 | 0.894305 | F/F/F | 16.192 | 18.464 |
| M16 gate-up plus SwiGLU | eager | pass | 1.270943 | 1.215474 | 1.324841 | 1.268980 | P/P/P | 53.888 | 42.400 |
| M32 standalone shared prefix | graph | **fail** | 1.030015 | 1.048632 | 1.010160 | 1.029216 | F/F/F | 22.512 | 21.856 |
| M32 standalone shared prefix | eager | pass | 1.694882 | 1.494822 | 1.648432 | 1.569749 | P/P/P | 149.936 | 88.464 |
| M32 BF16-caller apply | graph | pass | 1.378705 | 1.384091 | 1.302632 | 1.342744 | P/P/P | 20.096 | 14.576 |
| M32 BF16-caller apply | eager | pass | 1.455618 | 1.335137 | 1.657712 | 1.487707 | P/P/P | 120.432 | 82.736 |
| M32 prequantized leaf | graph | **fail** | 1.064773 | 1.076923 | 1.066038 | 1.071467 | P/F/P | 14.992 | 14.080 |
| M32 prequantized leaf | eager | **fail** | 0.983600 | 0.955796 | 1.060811 | 1.006936 | F/F/F | 37.424 | 38.048 |
| M32 gate-up plus SwiGLU | graph | **fail** | 0.821885 | 0.809836 | 0.839344 | 0.824458 | F/F/F | 16.464 | 20.032 |
| M32 gate-up plus SwiGLU | eager | pass | 1.260529 | 1.130862 | 1.221148 | 1.175138 | P/P/P | 54.112 | 42.928 |

All values above are read from the hashed result files under
`performance/final/candidate/`; no value is an estimate.

## Device-only diagnostics

The one-capture CUPTI sums help explain why a fast isolated device kernel is
not sufficient:

| Bucket/boundary | Stock kernel us | Candidate kernel us | Device-only speedup |
|---|---:|---:|---:|
| M16 B1 leaf | 10.400 | 7.584 | 1.3713 |
| M32 B1 leaf | 10.143 | 7.903 | 1.2834 |
| M16 B2 stock GEMM + activation | 12.737 | 13.151 | 0.9685 |
| M32 B2 stock GEMM + activation | 12.608 | 15.230 | 0.8278 |

B1 improves isolated kernel duration but fails required stable leaf boundary
estimators. B2 is slower than the complete stock kernel sequence at the
device-only boundary and regresses independently captured graph latency.

## Identity and decision

All 16 stock-vs-stock controls are retained under
`performance/final/identity/`. Their order-balanced aggregate range is
`0.966349x` to `1.024337x`, median `1.008137x`; they are correctly forced
non-winning. Every one of the 32 final JSON results passes the strict auditor.

Because M16 and M32 each have at least one required local failure, the only
allowed disposition is `no-replacement`.

