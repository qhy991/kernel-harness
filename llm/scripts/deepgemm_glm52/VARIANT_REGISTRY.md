# Shared GLM-5.2 DeepGEMM variant registry

Only fork commits that pass the owning campaign's correctness + authoritative
gates are listed. Other campaigns must opt in explicitly by commit SHA.

## Registered variants

| Variant ID | Commit | Campaign | Notes |
|---|---|---|---|
| `glm52-qb-sm100-sms-clamp` | `0b39e972a2b5e3bc196df2a435eb6a4f5310ea75` | `glm52_harness_q_b_decode_deepgemm_fork` | Single-wave SM clamp; 3-gate >25% HBM |

## Opt-in

Point `llm/scripts/deepgemm_glm52/manifest.json` at the desired overlay
(rebuild with `build_overlay.sh` after `git checkout <commit>`), then load via
`deep_gemm_experimental`. Never silently swap stock `import deep_gemm`.
