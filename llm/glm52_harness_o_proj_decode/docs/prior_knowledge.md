# Prior knowledge digest — glm52/o_proj_decode (B200)

Source: `Kernel-Harness/testbench/knowledge/entries/glm52--o_proj_decode--b200--20260714a.json`

## Headline

- Status: **no-win** (geomean ≈ 1.0; conservative min speedup ~0.987 at M=16)
- Bound: **memory-bandwidth** (small-M FP8 GEMM dominated by reading large weight)
- Lesson: production DeepGEMM wrapper is already the safe path; CUPTI device-kernel
  timing does **not** reward Python-wrapper bypasses.

## Dead ends already tried

| Approach | Outcome |
|---|---|
| Call lower-level `deep_gemm_fp8_fp8_bf16_nt` packing | slower |
| Raw `deep_gemm.fp8_gemm_nt` | error (scale layout) |
| Force Triton w8a8 block fp8 | incorrect |
| `num_sms` sweep | abandoned (no dual-shape win) |
| Restore production wrapper | correct, not faster on every shape |

Refresh live with:

```bash
cd /home/qinhaiyan/Kernel-Harness
.venv/bin/python testbench/bin/knowledge.py query --task glm52/o_proj_decode
```
