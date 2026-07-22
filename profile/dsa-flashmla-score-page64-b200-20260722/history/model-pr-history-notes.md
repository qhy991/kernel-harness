# GLM-5/5.1 PR-history notes

Source read: `model-pr-optimization-history/sglang/glm5-glm51/README.en.md`.

- PR #25821 renamed the NSA user-facing/runtime surfaces to DSA. This is why
  the current `DeepseekSparseAttnBackend` path, rather than an older NSA class
  name, is the authoritative reachability target.
- PR #27053 added an explicit GLM-5 FP8 TP8 piecewise CUDA Graph test. It
  reinforces that graph capture plus replay with changed inputs is a promotion
  requirement, not an eager-only benchmark detail.
- PR #22285 added eight-GPU GLM-5 DSA model tests. A one-GPU production-ABI
  replay or a four-GPU diagnostic cannot be relabeled as that acceptance lane.

Audit decision: keep stock dispatch because the candidate has no valid bucket
win; preserve the eight-rank gate as an external validation boundary.
