# fp8_index_k_proj_decode_ptx_r1 — CPU audit, frozen ABI (fail-closed), negative evidence

Round 1 (Fable-5). All facts below derived **CPU-only** (`CUDA_VISIBLE_DEVICES=""`,
no GPU lease held, `with_hotspot_gpu.sh` never invoked). Sources cited by absolute
path and line. This audit **fails closed before any candidate build**, exactly as
the plan's Frozen-ABI section mandates.

## 0. Environment / isolation (audited)

- Worktrees, all on branch `goal/glm52-hotspot-index-k-proj`, all clean:
  - kernel-harness `.../worktrees/index-k-proj-decode/kernel-harness` @ `fc641e2`
  - sglang `.../worktrees/index-k-proj-decode/sglang` @ `aee347c02`
  - deepgemm `.../worktrees/index-k-proj-decode/deepgemm` @ `e29df03`
  - Branch was cut from the W13 lineage; it does **not** carry the o_proj
    graph-only machinery (see §6). No historical worktree or installed package
    was modified.
- Concurrency: no competing worker on this worktree. The one `claude` process
  matching the tree is this session itself (its `--add-dir` args and
  `logs/fp8_index_k_proj_decode_ptx_r1.claude.log`).
- Disk: `/` (vda4) **9.9 GiB free / 98%** — above the 8 GiB plan floor. This
  round performs **no** JIT/candidate/DeepGEMM builds (fail-closed), so free
  space does not shrink.
- Python `/home/qinhaiyan/miniconda3/envs/sglang/bin/python` 3.12. The installed
  site-packages `sglang 0.5.15` (2026-07-14) is **stale** and was not used for any
  ABI claim; all source facts and tests use the worktree via
  `PYTHONPATH=.../index-k-proj-decode/sglang/python`.
- Task-local cache `cache/fp8_index_k_proj_decode_ptx_r1/` present (60 KiB), unused.

## 1. Production reachability (frozen) — the decisive finding

GLM-5.2 is `GlmMoeDsaForCausalLM(DeepseekV2ForCausalLM)`
(`models/glm4_moe.py:1466`), so the DSA indexer is the **deepseek_v2** `Indexer`
(`models/deepseek_v2.py:1652`), constructed with
`is_neox_style = not getattr(config, "indexer_rope_interleave", False)`
(`deepseek_v2.py:1651`).

The indexer key projection is chosen **once at construction** by the fusion gate
(`dsa_indexer.py:393-397`):

```
self.use_dsa_indexer_fusion = (
    _is_cuda
    and not envs.SGLANG_DISABLE_DSA_INDEXER_FUSION.get()   # default False (environ.py:689)
    and not is_neox_style                                  # False for GLM-5.2 (interleaved rope)
)
```

- **fusion ON** (`dsa_indexer.py:422-429`) builds **only** `self.wk_weights_proj`
  — a **BF16** `ReplicatedLinear(hidden=6144 → head_dim+n_heads = 128+32 = 160)`,
  `params_dtype=torch.bfloat16`, **no `quant_config`**.
- **fusion OFF** (`dsa_indexer.py:430-444`) builds `self.wk` (fp8-capable,
  `quant_config=quant_config`, `6144 → 128`) **plus** `self.weights_proj` (bf16).

Decode forward (`_get_q_k_bf16`, `dsa_indexer.py:587-591 / 606-610`) takes
`key, weights_raw = self._fused_k_weights(x)` under fusion (→ `self.wk_weights_proj(x)`,
`dsa_indexer.py:544-546`, a BF16 GEMM), else `key, _ = self.wk(x)`. The function
family is literally named `_get_q_k_bf16` / `_get_k_bf16`, and the source states
`# Non-fusion path only; self.wk does not exist when fusion is on.`
(`dsa_indexer.py:667`).

**CPU-empirical confirmation** (parsing the installed worktree bytes with `ast`,
no CUDA): the fusion-ON branch constructs `['wk_weights_proj']`; the fusion-OFF
branch constructs `['weights_proj', 'wk']`; the predicate evaluates **True** for
production B200 + GLM-5.2 (`indexer_rope_interleave=True`, env default) and False
for the non-default cases.

> `use_dsa_indexer_fusion` is gated on `_is_cuda`, so it is a **CUDA-runtime**
> property — it is always False on a CPU host and cannot be reproduced by CPU
> instantiation. The determination therefore rests on (a) the source branch above
> and (b) `indexer_rope_interleave=True` for GLM-5.2, which is corroborated by six
> independent prior-validated artifacts (§4). The GLM-5.2 checkpoint `config.json`
> is not materialized on this host (empty model dir), so the config flag is not
> read directly; every on-host authority that records the production path agrees
> it is the fused BF16 path.

## 2. Frozen ABI (lock — fail-closed)

**GLM-5.2 production decode index key projection:**

| Property | Value |
|---|---|
| Module | `indexer.wk_weights_proj` (fused key + head-gate) |
| Op | **BF16** GEMM via `UnquantizedLinearMethod.apply → torch.nn.functional.linear` (cuBLAS) |
| Shape | `out[M, 160] = x[M, 6144] @ w[160, 6144].T`, N=160 = key[128] + weights[32], K=6144 |
| dtype | bf16 in / bf16 out, **no FP8, no DeepGEMM, no block scales** |
| Stream | current stream (indexer `wq_b` runs on the alt_stream) |
| M | {16, 32} decode |
| Registry op name | `index_wk_weights_proj` (`context.py`), **no registered swap**: `lookup("index_wk_weights_proj","decode") is None` (`test_glm52_opt_registry.py:45`) |

**There is no FP8 `index_k_proj` GEMM on the production decode path.** The FP8
decode GEMMs that *do* exist (harness `workloads.py:102-149`, all
`packed_fp8_gemm`) are `fused_qkv_a` (N2624/K6144), `q_b` (N16384/K2048),
`o_proj` (N6144/K16384) and indexer **`wq_b`** = `index_q_upproj` (N4096/K2048).
The index **key** path appears only as the BF16 `indexer_wk_weights_decode`
(N160/K6144) — "Default fused BF16 wk_weights_proj: key[128] + weights[32]".

`context.py` deliberately routes the fused module to a **distinct** tag
(`wk_weights_proj → index_wk_weights_proj`) and keeps it separate from the legacy
standalone `wk → index_k_proj`, precisely so the fused BF16 op is never mistaken
for the FP8 standalone one.

**Fail-closed consequence:** the plan's hypothesis targets a *production stock
DeepGEMM FP8 `index_k_proj`* that does not exist in decode. `compiled_dims="nk"`
is a DeepGEMM **FP8** JIT feature; it cannot bind to a BF16 cuBLAS linear. The FP8
dispatch hook (`try_dispatch_fp8_gemm`, reached from `op_context` in
`quantization/fp8.py:971`) never fires for the key path, because the key path is
not an FP8 linear. No production-faithful candidate can be constructed → **stop
before any build.**

## 3. Stock vs candidate — what the plan assumed vs reality

- Plan hypothesis #1: *Stock `deep_gemm.fp8_gemm_nt` vs `compiled_dims="nk"` +
  `KernelSpec.graph_only` for `index_k_proj`.* This presumes a production FP8
  `index_k_proj` GEMM whose stock denominator is DeepGEMM.
- Reality: production decode key proj is **BF16 `wk_weights_proj`** (cuBLAS).
  There is no FP8 stock to beat, no `try_dispatch_fp8_gemm` to intercept
  graph-only, and no `compiled_dims="nk"` lever on a BF16 GEMM. The only FP8
  `self.wk` [6144→128] exists **only when fusion is OFF**
  (`SGLANG_DISABLE_DSA_INDEXER_FUSION=1`, used for indexer-LoRA per
  `lora_manager.py:621`, or non-interleaved rope) — a **non-default, non-serving**
  configuration, not "production stock".

## 4. Negative evidence (prior — corroborates, do not re-tread)

Six independent on-host authorities agree the production key path is the fused
BF16 op and that isolated FP8 `index_k_proj` is **not** a serving call site:

1. `serving_native/workloads.py:137-149` — records `indexer_wk_weights_decode`
   BF16 `n=160,k=6144`; no FP8 index_k workload; `wq_b` is a separate FP8 op.
2. `layers/glm52_opt/context.py` — "Default CUDA fusion is one BF16 [hidden,
   head_dim + n_heads] linear"; routes `wk_weights_proj → index_wk_weights_proj`.
3. `test_glm52_opt_registry.py:42-51` — asserts the fused mapping **and**
   `lookup("index_wk_weights_proj","decode") is None` (stays stock BF16).
4. `sglang-infini-kernel-e2e/glm52_opt/default_path_ops_and_shares.md:71` —
   "index_k / index_weights: 常 fusion 为一条 bf16 `wk_weights_proj`；否则 k 走 FP8
   contiguous、weights 走 bf16".
5. `.../glm52_opt/operator_swap_ablation.md:53` — "融合 `wk_weights_proj` →
   `index_wk_weights_proj`；它是 BF16 `[6144,160]`".
6. `.../glm52_opt/history/model-pr-history-notes.md:15` — "SGLang PR #22850
   reduced indexer kernel count by fusing `weights_proj` and K-cache-store work…
   CUDA uses `wk_weights_proj`… by default. **Consequently, isolated
   `index_k_proj` and `index_weights_proj` harness tasks are not the default
   serving call sites.**"

Plus:
- Archive `best/index_k_proj_decode` (`archive/0720-Best-GLM-52/…/candidate.py`)
  is the **standalone prefill** shape `out[65536,6144]@[128,6144].T` FP8 with a
  fused Triton UE8M0 repack: "geomean ~2.67× vs stock … bw_util still tiny (~1%)".
  It is a **non-production micro-op** (isolated `self.wk`, prefill), which is why
  the plan names it negative evidence.
- Sibling `glm52-goal-runs/15-indexer_wq_b_decode` (memory
  `index-q-upproj-prior-evidence`, and
  `.../glm52_opt/.../_negative/15_indexer_wq_b_FINAL_REPORT.md:26`): "`wq_b` is
  issued on `alt_stream` while BF16 `wk_weights_proj` runs on the current stream".
- Harness `AGENTS.md:122-123`: "`index_k_proj_decode` … AI 28 calls it
  memory-bound, but BW 0.12% says the time isn't going into moving data at all,
  so **its leverage is fusion**."

## 5. Roofline / bounded-hypothesis screen

Even the *non-default* standalone FP8 `self.wk` is `out[M,128] = x[M,6144] @
w[128,6144].T`: weight ≈ 6144·128·1 B ≈ 0.79 MB, output M·128·2 B ≤ 8 KB. At
M∈{16,32} this is a **tiny, launch-bound** GEMM (archive `bw_util ~1%`; sibling
`wq_b` measured ~10.5 µs, SM 3–7 %, DRAM ~10 %). `compiled_dims="nk"` reduces
GEMM instruction count; on a launch-bound op it cannot move a containing region to
≥1.03 (the region is dominated by launch + `k_norm` + rope, not GEMM math), and it
is not on the default serving path regardless.

- **Hypothesis #1 (fixed-N/K + graph-only): not applicable** — no production FP8
  `index_k_proj` to bind to; the production key path is BF16 cuBLAS.
- **Hypothesis #2 (one epilogue/schedule identity if #1 nearly clears region):
  moot** — #1 has no production op to nearly-clear a region on.

## 6. Decision (fail-closed → no-replacement, no GPU lease)

- **No source change, no candidate build, no GPU lease.** The Frozen-ABI audit
  fails closed: the plan's FP8 `index_k_proj` decode GEMM is not a GLM-5.2 serving
  call site; the production key projection is the fused BF16 `wk_weights_proj`
  `[6144→160]`, which the registry intentionally leaves unswapped.
- Spending a lease could only measure the isolated FP8 `self.wk` (the archive's
  non-production micro-op). The goal prompt forbids labelling non-production stock
  as a candidate and requires production-faithful measurement; re-benchmarking a
  known ~2.67×-but-fused-away micro-op would be measuring the wrong thing.
- Note (scope): optimizing the fused BF16 `wk_weights_proj` itself is a
  **different op** (`index_wk_weights_proj`, kind `bf16_gemm`), has no
  `compiled_dims="nk"`/DeepGEMM lever, is a tiny launch-bound projection, and is
  explicitly out of this plan's two-identity FP8 `index_k_proj` scope.
- Terminal disposition: **no-replacement**, default off (nothing changed). See
  `final_report.md`.
