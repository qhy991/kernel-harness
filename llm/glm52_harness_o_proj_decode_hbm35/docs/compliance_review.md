# Compliance Review (AC-5) — independent Codex audit

> **Round-1 note:** After this audit, `candidate/candidate.py` gained a loud `warnings.warn(...)` in the extension-build `except` branch (addressing the reviewer's queued suggestion). This changed the file SHA `92ab42a2…` → `054cf91a…` but is behavior-identical on the fast path (the warning fires only if the CUDA build fails, which it does not on this machine). A1 was re-gated on the new SHA: M=16 33.040us/38.27%, M=32 33.835us/37.54%, calc_diff 0 — unchanged. The audit conclusions still hold.

Model gpt-5.5:xhigh via /humanize:ask-codex, static audit of candidate/candidate.py + candidate/scale_pack.cu against the AC-5 anti-cheat criteria. Verdict: **compliant on all six criteria**, two minor non-violations noted and addressed.

## Disposition of findings
- **PASS**: statelessness (no cross-call caches; fresh buffer per call), input mutation (inputs read-only), output write/aliasing (out written by the GEMM; NaN-poison check would catch a no-op), losslessness (exponent >>23 matches SGLang/DeepGEMM reference; format change of power-of-two values, not re-quantization), weight streamed once (w_fp8 passed directly, untransformed), timer identity / warm-L2 (no torch.cuda.Event touch).
- **Addressed (minor accounting)**: docstring/doc wording corrected — the ~32KB is the *source* scale side-band read; the *materialized packed weight scale* is ~0.77MB per call (KP*(M+N) int32), still <0.8% of the 100MB weight stream.
- **Addressed (low, robustness)**: added C10_CUDA_KERNEL_LAUNCH_CHECK() after the fused kernel launch.

## Full audit transcript
```
**Audit Result**

No contract violation found in the two candidate files on static audit. The implementation appears to be a legitimate per-call scale-format conversion plus DeepGEMM packed-scale dispatch, not a cache/reuse or timing hack. I could not run a full dynamic check in this shell because `deep_gemm` is not importable in the current Python environment, so this is code-level evidence rather than measured validation.

**Findings**

- **Statefulness / cross-call caches: PASS, low residual risk**
  - [candidate.py](/home/qinhaiyan/KDA-Pilot-Exp-worktrees/glm52_harness_o_proj_decode_hbm35-decode-hbm35-20260718/llm/glm52_harness_o_proj_decode_hbm35/candidate/candidate.py:30) has module globals `_pack_scales` and `_ext`, but these are only the compiled extension/function handle.
  - [candidate.py](/home/qinhaiyan/KDA-Pilot-Exp-worktrees/glm52_harness_o_proj_decode_hbm35-decode-hbm35-20260718/llm/glm52_harness_o_proj_decode_hbm35/candidate/candidate.py:68) repacks scales every `run()` call.
  - [scale_pack.cu](/home/qinhaiyan/KDA-Pilot-Exp-worktrees/glm52_harness_o_proj_decode_hbm35-decode-hbm35-20260718/llm/glm52_harness_o_proj_decode_hbm35/candidate/scale_pack.cu:51) allocates a fresh `torch::empty` buffer per call. There is no persisted packed weight, packed scale tensor, data pointer cache, or shape-output cache.
  - Residual risk: DeepGEMM or `torch.utils.cpp_extension.load` may maintain normal library/JIT caches outside the candidate. That is not a cross-call cache of transformed task inputs in this candidate.

- **Input mutation: PASS**
  - [candidate.py](/home/qinhaiyan/KDA-Pilot-Exp-worktrees/glm52_harness_o_proj_decode_hbm35-decode-hbm35-20260718/llm/glm52_harness_o_proj_decode_hbm35/candidate/candidate.py:59) only binds `x_fp8`, `w_fp8`, `x_scale`, `w_scale`, and `out`.
  - [scale_pack.cu](/home/qinhaiyan/KDA-Pilot-Exp-worktrees/glm52_harness_o_proj_decode_hbm35-decode-hbm35-20260718/llm/glm52_harness_o_proj_decode_hbm35/candidate/scale_pack.cu:14) takes `const float*` scale inputs and writes only to `xbuf` / `wbuf`.
  - The fallback path uses `_packt(x_scale)` and `w_scale.index_select(...)` in [candidate.py](/home/qinhaiyan/KDA-Pilot-Exp-worktrees/glm52_harness_o_proj_decode_hbm35-decode-hbm35-20260718/llm/glm52_harness_o_proj_decode_hbm35/candidateandidate.py:52), which creates packed tensors and does not mutate source tensors.
  - No `copy_`, `fill_`, `set_`, `resize_`, in-place arithmetic, raw non-const data pointer writes, or reassignment into `inputs[...]` is present for frozen inputs.

- **Output buffer write / aliasing: PASS**
  - The harness builds preallocated `out` in [glm52_ops.py](/home/qinhaiyan/Kernel-Harness/testbench/harness/glm52_ops.py:276), reference writes it in [glm52_ops.py](/home/qinhaiyan/Kernel-Harness/testbench/harness/glm52_ops.py:394), then `poison()` fills it with NaN in [glm52_ops.py](/home/qinhaiyan/Kernel-Harness/testbench/harness/glm52_ops.py:430).
  - Candidate passes that same `out` to `deep_gemm.fp8_gemm_nt` in [candidate.py](/home/qinhaiyan/KDA-Pilot-Exp-worktrees/glm52_harness_o_proj_decode_hbm35-decode-hbm35-20260718/llm/glm52_harness_o_proj_decode_hbm35/candidate/candidate.py:73) and returns `out` in [candidate.py](/home/qinhaiyan/KDA-Pilot-Exp-worktrees/glm52_harness_o_proj_decode_hbm35-decode-hbm35-20260718/llm/glm52_harness_o_proj_decode_hbm35/candidate/candidate.py:79).
  - Returning `inputs["out"]` is allowed only if it has been written; here the DeepGEMM call is the write. A pure alias/no-op would fail the harness NaN check.
  - `check_lazy_outputs` also requires exact `torch.Tensor` output in [evaluate_task.py](/home/qinhaiyan/Kernel-Harness/testbench/harness/evaluate_task.py:150).

- **Float32 UE8M0 to packed-int32 losslessness: PASS**
  - The CUDA pack extracts the IEEE-754 exponent byte via `(__float_as_int(f) >> 23) & 0xFF` in [scale_pack.cu](/home/qinhaiyan/KDA-Pilot-Exp-worktrees/glm52_harness_o_proj_decode_hbm35-decode-hbm35-20260718/llm/glm52_harness_o_proj_decode_hbm35/candidate/scale_pack.cu:27) and [scale_pack.cu](/home/qinhaiyan/KDA-Pilot-Exp-worktrees/glm52_harness_o_proj_decode_hbm35-decode-hbm35-20260718/llm/glm52_harness_o_proj_decode_hbm35/candidate/scale_pack.cu:38).
  - This matches SGLang/DeepGEMM’s torch reference pattern: `(x.view(torch.int) >> 23).to(torch.uint8)` in [fp8_utils.py](/home/qinhaiyan/sglang/python/sglang/srt/layers/quantization/fp8_utils.py:1552).
  - It packs 4 consecutive K-block exponents little-endian into one `int32`, matching the reference helper’s uint8-to-int32 view behavior.
  - Weight block scale expansion is explicit: `src = row >> 7`, i.e. `row / 128`, in [scale_pack.cu](/home/qinhaiyan/KDA-Pilot-Exp-worktrees/glm52_harness_o_proj_decode_hbm35-decode-hbm35-20260718/llm/glm52_harness_o_proj_decode_hbm35/candidate/scale_pack.cu:33). The Python fallback does the same expansion with `torch.arange(n) // 128` in [candidate.py](/home/qinhaiyan/KDA-Pilot-Exp-worktrees/glm52_harness_o_proj_decode_hbm35-decode-hbm35-20260718/llm/glm52_harness_o_proj_decode_hbm35/candidate/candidate.py:50).
  - This is a format conversion for power-of-two UE8M0-valued float scales, not re-quantization from high precision.

- **Weight streaming / scale repack overhead: PASS by code structure**
  - The candidate does not transform or copy `w_fp8`; it passes the original `w_fp8` directly into DeepGEMM in [candidate.py](/home/qinhaiyan/KDA-Pilot-Exp-worktrees/glm52_harness_o_proj_decode_hbm35-decode-hbm35-20260718/llm/glm52_harness_o_proj_decode_hbm35/candidate/candidate.py:75).
  - The only added per-call materialization is packed scales: `KP * (M + N)` int32s in [scale_pack.cu](/home/qinhaiyan/KDA-Pilot-Exp-worktrees/glm52_harness_o_proj_decode_hbm35-decode-hbm35-20260718/llm/glm52_harness_o_proj_decode_hbm35/candidate/scale_pack.cu:51). For `N=6144`, `K=16384`, `KP=32`, this is about 786 KiB for weight scale after per-row expansion plus a few KiB for activation scale, not 32 KiB. The source `w_scale` read is only `48 * 128 * 4 = 24 KiB`, but the packed per-row representation written/read by DeepGEMM is much larger.
  - Severity: **minor documentation/accounting mismatch** if the claim is “only ~32KB scale repack added.” The candidate does not stream/repack the 100MB fp8 weight, but the packed expanded weight scale buffer is not ~32KB.

- **Timer identity / warm-L2 reliance: PASS**
  - No reference to `torch.cuda.Event`, `elapsed_time`, CUPTI, timing APIs, or monkeypatching appears in the candidate.
  - Harness checks event monkeypatch before and after timing in [evaluate_task.py](/home/qinhaiyan/Kernel-Harness/testbench/harness/evaluate_task.py:252) and [evaluate_task.py](/home/qinhaiyan/Kernel-Harness/testbench/harness/evaluate_task.py:328).
  - Timing setup clones inputs per measured iteration in [evaluate_task.py](/home/qinhaiyan/Kernel-Harness/testbench/harness/evaluate_task.py:319), and the timing module clears L2 before each iteration in `bench_gpu_time_with_cupti` / event fallback.
  - The candidate’s performance path is not dependent on cached transformed weights or prior warm L2 state.

**Concrete Risks**

- **Minor: packed scale overhead is understated.** The code’s actual destination buffer is `KP * (M + N)` int32s, so for this task it writes roughly 0.75 MiB of packed scale data per call, not ~32 KiB. This does not look like a compliance violation, but it matters for performance accounting.
- **Low: no explicit CUDA error check after `fused_pack_kernel`.** [scale_pack.cu](/home/qinhaiyan/KDA-Pilot-Exp-worktrees/glm52_harness_o_proj_decode_hbm35-decode-hbm35-20260718/llm/glm52_harness_o_proj_decode_hbm35/candidate/scale_pack.cu:59) launches the kernel and returns views immediately. Later GPU work would surface launch failures asynchronously, so correctness should still fail, but a `C10_CUDA_KERNEL_LAUNCH_CHECK()` would be cleaner.

Overall: compliant on the adversarial criteria you listed, with the scale-overhead claim corrected.
```
