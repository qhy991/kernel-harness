# Seed Provenance (AC-1)

Source (hbm35 completed campaign candidate):
  /home/qinhaiyan/KDA-Pilot-Exp-worktrees/glm52_harness_o_proj_decode_hbm35-decode-hbm35-20260718/llm/glm52_harness_o_proj_decode_hbm35/candidate

Copied byte-for-byte into: /home/qinhaiyan/KDA-Pilot-Exp-worktrees/glm52_harness_o_proj_decode_hbm40_extreme-o-proj-decode-hbm40-extreme-20260718/llm/glm52_harness_o_proj_decode_hbm40_extreme/candidate/

| file | sha256 | cmp -s |
|------|--------|--------|
| candidate.py | 054cf91a7cf5beaa886f5c6c34ed60a36afd7a0f6db30048aa3d64196c258551 | identical |
| scale_pack.cu | c8106d4227a351c9341f74b5b9acf9f1e3ebc9c7da340de6ce1dcc1d78bef821 | identical |

## Round 3 — submitted candidate vs preserved seed

Per the campaign requirement to "preserve the best correct candidate", the submitted `candidate/` was
promoted from the pristine seed to the campaign's best correct configuration (best-knob: same fused
pack + per-shape DeepGEMM public launch knobs). Provenance is preserved as follows:

- **`variants/seed/`** — the pristine hbm35 seed, byte-identical to the source above
  (`candidate.py` sha256 `054cf91a…`, `scale_pack.cu` sha256 `c8106d42…`; `cmp -s` identical). This is
  the exact proven seed the campaign started from.
- **`candidate/scale_pack.cu`** — unchanged, still byte-identical to the seed
  (sha256 `c8106d42…`), so the **packed UE8M0 output bytes are byte-identical to the seed** (verified
  by `torch.equal` on both shapes each round).
- **`candidate/candidate.py`** — the promoted best-knob logic (adds per-shape PDL/compiled_dims/
  num_sms/tc_util with save/restore; no change to packing or math). It is intentionally NOT
  byte-identical to the seed's `candidate.py` — the campaign optimizes the seed, and only the packed
  *bytes* (not the driver `.py`) are required to match. The pristine seed `.py` is retained at
  `variants/seed/candidate.py`.

Byte-identity of the packed scales (submitted candidate vs seed) re-verified Round 3: M=16 and M=32
both `x_identical=True, w_identical=True`.
