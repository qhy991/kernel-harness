# Expert and tail schedule analysis

## Deterministic development fixture

The selected provisional EP8 router-contract replay has:

| Quantity | Value |
|---|---:|
| local experts | 32 |
| valid rows | 32,982 |
| aligned rows | 35,200 |
| padding rows | 2,218 (6.3011% of aligned rows) |
| raw rows/expert, min / max | 975 / 1,104 |
| raw rows/expert, mean / median | 1,030.6875 / 1,034 |
| population standard deviation | 29.2804 |
| max/min raw work ratio | 1.1323x |
| 1,024-row experts | 13 |
| 1,152-row experts | 19 |
| aligned W13 work | 1.771674 TFLOP |
| valid-row W13 work | 1.660038 TFLOP |

The raw routing counts are comparatively balanced; the main deterministic
tail opportunity is the 128-row alignment gap rather than one extremely hot
expert. This statement applies only to the fixture. A live checkpoint-derived
EP8 capture may have a different expert distribution.

## Stock versus PSUM semantics

Normal `ep_scatter` already computes both data needed by the two upstream
DeepGEMM layouts:

- stock row layout: one int32 expert id per aligned row (`m_indices`);
- PSUM layout: one int32 valid end offset per expert (`expert_start_loc`).

The current SGLang pre-permute returns the row layout and discards the endpoint
tensor after scatter. Retaining that tensor would not require a new kernel,
host read, pack, allocation, or copy; it is an existing `ep_scatter` output.

DeepGEMM's public API verifies that PSUM accepts exactly `num_groups` int32
endpoints, uses them to skip scale-factor gap rows, and optionally suppresses
output-gap zeroing. The upstream generator defines expert `i` as:

```text
start_i = 0                              (i == 0)
start_i = align(valid_end_(i-1), 128)    (i > 0)
valid_end_i = start_i + raw_m_i
aligned_end_i = start_i + align(raw_m_i, 128)
```

The serving-native fixture constructs the same endpoints and zeros activation
padding before quantization. Correctness compares only
`[start_i, valid_end_i)` because those are the rows consumed by the following
SwiGLU stage. The `ensure_zero_padding=True` variant separately tests whether
writing the aligned gaps changes cost.

## Measurement questions

The profiler campaign is designed to answer, rather than assume:

1. Does PSUM reduce UTCQMMA/TMEM/output-store work or only scalar row lookup?
2. Is the W13 launch one wave over 148 B200 SMs, and is the last wave partial?
3. Are TMA/long-scoreboard and barrier stalls reduced or merely traded for
   more control/shared-memory work?
4. Does N=4096 change the W2 result enough that PSUM no longer clears 3%?
5. Do PM WarpStates show a gradual late tail?
6. Do source-mapped SASS and resource usage show spills or a residency change?

No answer to these questions is claimed until the locked NCU/Nsys artifacts
exist and are parsed.
