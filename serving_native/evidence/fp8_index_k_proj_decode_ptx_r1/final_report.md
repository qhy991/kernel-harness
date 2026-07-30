# fp8_index_k_proj_decode_ptx_r1 — FINAL REPORT

**Disposition: `no-replacement` (production default OFF; nothing changed).**

Grounded in the plan's fail-closed Frozen-ABI CPU audit (`cpu_audit.md`). No
source change, no candidate build, no GPU lease.

## One-line result

GLM-5.2 decode **`index_k_proj` FP8 GEMM does not exist on the production path**:
the DSA indexer fuses the key projection into a single **BF16** `wk_weights_proj`
`[K=6144 → N=160]` (`key[128] + weights[32]`, `UnquantizedLinearMethod →
torch.nn.functional.linear`). There is no FP8 stock to beat, no
`try_dispatch_fp8_gemm` to intercept graph-only, and no `compiled_dims="nk"`
lever on a BF16 cuBLAS linear. The plan's Frozen-ABI lock therefore **fails
closed** before any build → `no-replacement`.

## Why (audited, CPU-only)

- Production decode path: `GlmMoeDsaForCausalLM` → deepseek_v2 `Indexer` with
  `is_neox_style=False` (interleaved indexer rope) → `use_dsa_indexer_fusion=True`
  on CUDA (`dsa_indexer.py:393-397`) → key from `self.wk_weights_proj` (BF16),
  and `self.wk` (the FP8-capable standalone K proj) **is not constructed**
  (`dsa_indexer.py:422-444, 667`).
- The registry deliberately routes the fused module to a distinct tag
  `index_wk_weights_proj` and leaves it **unswapped**:
  `lookup("index_wk_weights_proj","decode") is None`
  (`test_glm52_opt_registry.py:45`). `_E2E_DECODE` holds only `o_proj` and
  `index_q_upproj` — `index_k_proj` was never an E2E candidate here.
- Six independent on-host authorities agree (see `cpu_audit.md` §4), including
  `glm52_opt/history/model-pr-history-notes.md:15`: after SGLang **PR #22850**,
  "isolated `index_k_proj` … [is] not the default serving call site."
- The plan's named negative evidence — archive `best/index_k_proj_decode`
  (~2.67× isolated, `bw_util ~1%`) — is the **standalone prefill** micro-op
  (`self.wk`, non-fusion), not the decode serving path. Confirmed non-production.

## Hypotheses (both disposed)

1. Stock vs `compiled_dims="nk"` + `graph_only` for FP8 `index_k_proj`:
   **not applicable** — no production FP8 `index_k_proj`; production key proj is
   BF16 cuBLAS (`compiled_dims`/DeepGEMM cannot bind).
2. One epilogue/schedule identity if #1 nearly clears region: **moot** — #1 has no
   production op or region.

## Why not `external-acceptance-candidate`, why default OFF

An `external-acceptance-candidate` requires a bit-exact, region-clearing,
production-faithful candidate to hand off. None exists: the only FP8 index-key
GEMM (`self.wk`, non-default `SGLANG_DISABLE_DSA_INDEXER_FUSION=1` / indexer-LoRA
path) is a tiny launch-bound `[6144→128]` op (`AGENTS.md:122-123` "its leverage is
fusion") off the serving path, already covered by the negative archive. No SGLang
default is changed; `serving_safe` stays empty for this op. As with the sibling
indexer tasks, checkpoint-backed TP8/DP8/EP8 acceptance is unreachable on this
4-GPU host with an empty GLM-5.2 model dir — but that is not the binding
constraint here; the ABI audit is.

## Honest limitations

- The GLM-5.2 checkpoint `config.json` is not materialized on this host, so
  `indexer_rope_interleave=True` (→ fusion ON) is established from the source
  branch plus six converging prior-validated authorities, not read directly. If a
  future deployment ran with `SGLANG_DISABLE_DSA_INDEXER_FUSION=1` (non-default,
  indexer-LoRA), a standalone FP8 `self.wk` would appear — but it is a launch-bound
  micro-op that cannot clear the ≥1.03 containing-region gate, and it is not the
  default serving configuration.
- Optimizing the fused BF16 `wk_weights_proj` is a different op
  (`index_wk_weights_proj`, `bf16_gemm`) with no `compiled_dims="nk"` lever and is
  out of this plan's FP8 `index_k_proj` scope; not attempted.

## Validation (CPU-only, no lease)

- `serving_native/selftest.py`: OK, 46 fixed workloads.
- SGLang `test/registered/kernels/test_glm52_opt_registry.py` (worktree via
  PYTHONPATH): **14 passed** — encodes the fused-key ABI and the
  `index_wk_weights_proj` no-swap invariant this disposition relies on.
- CPU-empirical `ast` confirmation of the fusion-ON/OFF construction branches and
  the fusion predicate truth table (`cpu_audit.md` §1).
- No source modified; all three worktrees remain clean on
  `goal/glm52-hotspot-index-k-proj`. `with_hotspot_gpu.sh` never invoked; disk
  held at 9.9 GiB free (no builds). Evidence committed locally; no push, no remote
  state, no installed-package or historical-worktree edits.
