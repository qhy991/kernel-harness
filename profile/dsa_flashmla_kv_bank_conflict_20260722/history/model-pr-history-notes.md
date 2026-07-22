# Model PR history notes

Exact history read before selecting the source path:

- `model-pr-optimization-history/sglang/glm5-glm51/README.en.md` (complete, 1,600 lines)
- The DeepSeek-V3.2 history was queried as shared-DSA background, but it was not
  used to choose or justify this GLM-5.2 patch.

Decisions carried into this experiment:

- PR #18521 established `GlmMoeDsaForCausalLM` on the DeepSeek-style DSA model
  path, so validation must use the GLM production backend rather than a generic
  attention microbenchmark.
- PR #20062 made dense/sparse selection threshold-sensitive.  The focused
  workload therefore fixes the sparse top-k decode bucket instead of assuming
  that every decode request reaches the same kernel.
- PR #22285 added eight-GPU GLM DSA gates.  A one-GPU leaf result cannot replace
  the production eight-rank acceptance requirement.
- PR #25821 renamed NSA to DSA across the user-facing and implementation paths;
  current DSA names and aliases are used throughout the evidence.
- PR #27053 added GLM-5 piecewise CUDA-graph coverage.  Candidate timing must
  include capture/replay correctness and repeated graph A/B measurements.
- PRs #28437 and #28448 document GLM-5.2 production recipes and measured
  sensitivity to decode configuration.  This experiment retains the explicit
  FlashMLA-KV backend and exact M=16/M=32 local buckets rather than extrapolating
  from another backend or model-wide aggregate.

Resulting validation lanes: exact backend-method oracle and invalid-index tests,
fresh-input CUDA-graph replay, alternating same-GPU eager and graph timing,
kernel profiling, then the unchanged eight-rank server gate if and only if the
leaf candidate clears the local performance bar.
