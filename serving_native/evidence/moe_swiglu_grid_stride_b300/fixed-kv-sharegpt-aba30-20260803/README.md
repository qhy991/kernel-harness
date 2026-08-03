# Fixed-KV ShareGPT A/B/A diagnostic

This run addresses the concern that one synthetic request batch may repeatedly
exercise only a small expert subset. It uses a deterministic token plan built
from the 94,145-record ShareGPT file with the GLM-5.2 tokenizer:

- 8,192 records reservoir-sampled with seed 42; 3,869 tokenized to form the plan;
- 128 independent streams, each with a 32,704-token natural prefix;
- two excluded warmup suffixes, thirty measured suffixes and one correctness
  suffix, each 64 tokens and each with a distinct first token per stream;
- plan SHA256
  `a4e1b1668ef1121242492439094c8c53fc72aef97e6aff213339fdfa6abc0fea`.

The B300-M2 service contract is TP8/DP8/EP8, S=32768, global BS=128 (local
M16), output length 48, FP8 KV and CUDA graph max BS16. Every measured request
reports the exact 32704/32768 = 0.998046875 cache-hit ratio. Both baseline
services and the candidate use server random seed 42.

## Performance-only result

| arm | median ITL |
|---|---:|
| winners-before | 33.302566 ms |
| `cuda_grid_stride` | 30.747176 ms |
| winners-after | 33.290016 ms |

The A/B/A baseline-midpoint reduction is 2.549115 ms (7.6559%). The paired
median bootstrap CI95 is [2.549494, 2.563912] ms, so the timing signal is much
larger than baseline drift. Natural tokens are materially heavier than the
earlier random-ID baseline (about 33.30 versus 31.44 ms), confirming that one
synthetic content pattern is not representative.

## Correctness status

This evidence is **not sufficient for production promotion** because the exact
output gate failed. The two unmodified baseline launches are themselves
nondeterministic: their 6,144-token probes differ at 4,584 positions. Candidate
pairwise distances are 4,551 tokens to winners-before and 4,697 to
winners-after, the same scale as baseline self-drift. First-token mismatch
counts are 14 and 17 for candidate-to-baseline versus 18 baseline-to-baseline.

Therefore aggregate hash mismatch cannot be attributed to the kernel, but it
also cannot be called an exact end-to-end pass. Leaf FP8/packed-scale results
remain byte-exact. `OUTPUT_ID_DIFF_bs128.json` contains request- and
position-level localization; the bootstrap file is explicitly named
`performance_only_output_gate_failed` to prevent accidental promotion.

The traffic generator is the project-local fixed-KV audit runner, not the
upstream benchmark. It drives the real `sglang serve` endpoints and uses the
same timing formula as SGLang's built-in `one_batch_server`; a separate built-in
one-batch result is retained only as a provenance cross-check.
