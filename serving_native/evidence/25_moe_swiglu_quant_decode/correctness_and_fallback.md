# Task 25 correctness and fallback evidence

## Correctness matrix

`correctness_matrix.json` records a pass for all four bounded variants:

- `row2048_w8`
- `split1024_w4`
- `group512_w1`
- `cuda_valid_cta`

Each variant passed these 12 eager cases:

1. production M16 random
2. production M16 zero
3. production M16 ramp
4. production M32 extreme finite
5. near-clamp values with the authoritative no-clamp semantics
6. FP8 saturation and scale behavior
7. values spanning every 128-element group boundary
8. NaN/Inf exceptional values
9. zero total mask
10. expert counts at 31/32/33
11. maximum single-expert M32 load
12. skewed counts with an empty expert

The comparison is limited to live rows while separately requiring every
inactive output and scale location to retain its poison. Across all recorded
cases there are zero anomaly-position mismatches, zero failing live elements,
zero diagnostic FP8-byte mismatches, and zero packed-scale-word mismatches.

Every candidate returns:

```text
output: float8_e4m3fn [32,1024,2048], stride [2097152,2048,1]
scale:  int32          [32,1024,4],    stride [4096,1,1024]
```

Storage offsets are zero; input, output, and scale allocations do not alias.
Unchanged stock W2 consumed each candidate's output and exact packed scale
view successfully at M16 and M32.

## Independent CUDA Graph proof

Stock and candidate graphs were captured independently after compilation and
warmup. For every variant:

- each leaf graph has exactly one kernel node and no forbidden nodes;
- candidate and reference graph objects are distinct;
- inputs and device count tensors change after capture;
- output and scale buffers are poisoned before each replay;
- both replays produce fresh, exact live-row results;
- inactive rows remain poisoned;
- repeated replay is bitwise deterministic on live outputs and scale words.

The candidate launch geometry is `128x1` for row/CUDA, `128x2` for split, and
`128x4` for group at M16. Region graphs contain three kernel nodes with stock
W13 first and stock W2 last; only the middle activation identity and its grid
change. M32 uses 256 live routed rows.

## Fail-closed matrix

Both explicit and automatic interfaces were tested for:

- wrong input shape or stride
- wrong BF16 input dtype
- wrong `int32[32]` mask dtype/shape
- group size other than 128
- top-k other than 8
- unknown or unsupported host bucket
- clamp semantics
- swizzle
- `gemm1_alpha` mode
- unknown variant

Explicit selection raises and records the ABI reason. Automatic dispatch
returns stock eligibility miss before candidate launch. No selected candidate
error is hidden by a stock retry.

## Why the CUDA fallback was allowed

The three correct Triton candidates first established the functional and ABI
frontier. Ordinary-profiler M16 leaf measurements were:

| Kernel | latency |
| --- | ---: |
| stock | 7.583 us |
| Triton row2048_w8 | 2.624 us |
| Triton split1024_w4 | 2.655 us |
| Triton group512_w1 | 2.816 us |

The best Triton candidate then missed the M16 containing-region gate. Nsight
Compute answered the concrete fallback question: stock wastes thousands of
CTAs on masked-count checks, whereas Triton has only 128 CTAs and becomes a
small-grid memory-latency kernel with no spills and little DRAM utilization.
That evidence justified exactly one CUDA candidate.

The CUDA fallback reuses the stock kernel body and only bounds the grid to
host-known live routed rows. It preserved the single-launch ABI and reached
2.527 us in the same profiler, just 0.097 us ahead of Triton. Its full region
matrix still missed 1.03, so no further CUDA portfolio or W13 epilogue was
allowed.
