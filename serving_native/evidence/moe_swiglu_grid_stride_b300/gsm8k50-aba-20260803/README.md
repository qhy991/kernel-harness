# GSM8K 50-example quality A/B/A on B300-M2

This is an answer-quality regression gate for the route-complete MoE SwiGLU
candidate. It is not the 32K fixed-KV performance workload and its latency rows
must not be used to promote decode TPOT.

## Frozen contract

- Service: real GLM-5.2-FP8 weights on B300-M2, TP8/DP8/EP8, FlashMLA,
  DeepEP, FP8 KV cache and the existing `combined_winners` baseline.
- Arms: `winners_before -> swiglu(cuda_grid_stride) -> winners_after`, with a
  fresh service start and server seed 42 for every arm.
- Dataset: upstream GSM8K `test.jsonl`, 1,319 rows, 749,738 bytes, SHA256
  `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14`.
- Selection: rows 0--4 are the fixed 5-shot prefix; rows 5--54 are the 50
  scored questions.
- Requests: SGLang's built-in `GSM8KEval` and `ChatCompletionSampler`
  semantics, 50 threads, temperature 0, top-p 1, max 512 output tokens and an
  explicit `chat_template_kwargs.enable_thinking=false`.
- Completeness: all three arms have `empty_responses=0`; every prompt hash,
  dataset index and request parameter matches across A/B/A.

The resolved GSM8K evaluator is 3,736 bytes with SHA256
`1e0aa672602faca66bf2d93aba5fb7801b2d1960b7492a7e88cba845698275f1`.
The resolved chat sampler is 16,630 bytes with SHA256
`f239730cc8dfd46045ba1233dd1cc76780a448a91faa554f7c3c7245f29ecd87`.
Each arm's result freezes the absolute paths and hashes.

## Result

| arm | correct | accuracy | empty responses | elapsed |
|---|---:|---:|---:|---:|
| winners before | 49/50 | 98.0% | 0 | 10.366 s |
| grid-stride candidate | 48/50 | 96.0% | 0 | 7.101 s |
| grid-stride candidate repeat | 48/50 | 96.0% | 0 | 6.054 s |
| winners after | 49/50 | 98.0% | 0 | 7.282 s |

The two baseline starts have different full response text on 32/50 questions,
but their extracted answers and per-question correctness agree on all 50. The
candidate differs in extracted answer on one question, dataset index 37: both
baselines answer 2 (correct), while the candidate answers 0. The candidate is
therefore 2 percentage points below both baseline brackets and this quality
gate is classified `metric_shift_outside_baseline_restart_bracket`.

An independently restarted candidate-only diagnostic reproduces the same
48/50 score. Its extracted answers match the first candidate on all 50
questions, including the same incorrect answer 0 at index 37, although only
15/50 complete response strings match. The semantic regression is therefore
repeatable across candidate starts and is not one textual-sampling outlier.

The candidate header and Python wrapper tested remotely match the local source:
SHA256 `192c742735216262156dcc1890bb3bcb9fde03ee1d22f7349bfca4549af1485e`
and `c1b0d2cac0c1f3babe29498852211e3e37ee0f2bee915bcbd48e7b0cd75e6794`.

## Verdict

Do not promote the candidate into `combined_winners`. The 32K fixed-KV
performance gain remains valid diagnostic evidence, but this labeled subset
does not match the baseline metric. The second candidate start confirms that
question 37 is repeatable candidate-associated behavior under the 50-request
protocol. A separate single-request A/B/A replay answers 2 correctly in all
three arms, proving the difference needs concurrent dynamic batching/shape
evolution and does not persist when M=1 throughout. The 50-example sample is
too small to establish a population accuracy loss, but it is not an exact
metric match and therefore does not clear promotion.

An earlier default-template attempt was discarded before comparison: 19/50
responses exhausted the 512-token reasoning budget without final content. The
runner now pins both thinking states explicitly and fails closed on any empty
response.
