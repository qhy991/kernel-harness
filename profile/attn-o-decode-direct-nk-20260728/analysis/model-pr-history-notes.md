# GLM-5.2 model-history notes

Source reviewed: `AI-Infra-Auto-Driven-SKILLS/model-pr-optimization-history/sglang/glm5-glm51/README.en.md`.

- PR #18521 established `GlmMoeDsaForCausalLM` through the DeepSeek-v2-derived
  GLM DSA model path.  Task 27 therefore marks the actual
  `DeepseekV2AttentionMLA.o_proj`, not `Glm4MoeAttention`.
- PR #22543 documents how model support and quantization changes depend on the
  checkpoint weight-loading lifecycle.  Task 27 preserves UE8M0 post-load
  packing when its private O-projection dispatcher is installed.
- PRs #22285, #22399, and #27053 treat eight-GPU GLM accuracy and CUDA-graph
  behavior as explicit acceptance lanes.  Local single-B200 evidence cannot be
  relabeled as TP8/checkpoint acceptance.
- PRs #28437, #28448, #28460, and #29313 show EAGLE/MTP as a production GLM
  deployment mode.  `TARGET_VERIFY` is nevertheless outside task 27's frozen
  named DECODE M16/M32 workload matrix, so the initial dispatcher fails closed
  to stock for verification mode until it receives its own full V2 evidence.

Implementation consequence: production enablement remains default-off and is
restricted to the stable GLM-5.2 config fingerprint, attention-TP size 1,
local K=16384, exact `ForwardMode.DECODE`, and local M in `{16, 32}`.
