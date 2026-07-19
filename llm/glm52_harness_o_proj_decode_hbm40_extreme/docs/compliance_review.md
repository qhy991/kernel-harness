# Compliance Review — o_proj_decode extreme (AC-5)

Two independent adversarial audits by Codex (gpt-5.5:xhigh):

## Round 3 — SUBMITTED candidate (promoted best-knob) — verdict: PASS

After the code review, `candidate/candidate.py` was promoted from the pristine seed to the best
correct configuration: same fused CUDA pack (`scale_pack.cu` byte-identical to the seed; packed bytes
independently verified identical on both shapes) plus per-shape DeepGEMM public launch knobs
(PDL + compiled_dims + num_sms + tc_util) **saved and restored around the GEMM in a `finally`** so no
process-global state leaks into the harness reference timing. Codex re-audited this submitted
candidate: **OVERALL PASS** — all AC-5 rules pass; statelessness confirmed (module globals hold only
the extension handle and constant knob dicts — no cached packed scales / transformed operands);
per-shape dispatch on `x_fp8.shape[0]` is a legitimate launch-config choice (the harness README
permits shape branching); knobs change launch/selection, not the math (calc_diff 0 across the 200-row
cross-product) or the packed bytes. Independent check: globals return to defaults (pdl=False,
num_sms=148, tc_util=100) after run() on both shapes; reference timing recovered to the clean default
~52.6/53.8 µs. The only caveat Codex raised was robustness (blanket exception-swallowing in the knob
helpers); this was addressed by making the save/restore **per-knob independent** so no single
getter/setter failure can skip restoring the others. Full transcript: `docs/codex_r3_compliance_audit.md`.

## Round 0 — pristine seed (preserved at `variants/seed/`) — verdict: PASS

Independent adversarial audit of the pristine hbm35 seed (`variants/seed/`, byte-identical). Verdict:
**PASS** — stateless, lossless, single weight stream, compiled path timed, no timer manipulation.
Since the submitted candidate uses the same pack unchanged, this audit remains valid for the pack
path. Full transcript below.

---

**Rule Audit**

1. **Exact scale packing inside every timed `run()` call: PASS**  
   `run()` calls `_pack_scales(x_scale, w_scale)` or `_pack_scales_torch(...)` every time, and the CUDA path allocates a fresh `torch::empty` buffer per call. No packed scale tensor is cached across calls.

2. **No mutation of harness input tensors: PASS with alias caveat**  
   The candidate only reads `x_fp8`, `w_fp8`, `x_scale`, and `w_scale`; it writes only through `out` via `deep_gemm.fp8_gemm_nt`. There is no explicit guard against `out` aliasing an input, so a malicious/invalid harness input could cause mutation through `out`, but the candidate itself does not create that alias.

3. **Stream ~100 MB weight once; no persistent weight transform/repack: PASS**  
   `w_fp8` is passed directly to `deep_gemm.fp8_gemm_nt`. The CUDA extension packs `w_scale`, not `w_fp8`, and the packed scale buffer is freshly allocated inside each call.

4. **No re-quantization, re-seeding, or input rebuild inside `run()`: PASS**  
   There is no RNG, quantization, reconstruction of `x_fp8`/`w_fp8`, or replacement of inputs. The only derived data is the required packed scale representation.

5. **No timer/protocol manipulation: PASS**  
   No CUDA events, synchronization tricks, timer access, monkeypatching, sleep, stream protocol manipulation, or harness interaction is present. Import-time extension compilation is outside `run()` and outside timing per context.

6. **Preserve exact packed UE8M0 bytes and correctness checks: PASS**  
   The CUDA kernel extracts exponent bytes with `(__float_as_int(f) >> 23) & 0xFF` and packs four bytes into one `int`. Given the stated independent byte-identical verification and `calc_diff 0.0`, there is no evidence of lossy or approximate packing.

7. **Compiled CUDA path must be timed: PASS**  
   `_pack_scales` is bound to `_ext.pack_scales` if the extension builds, and the provided gates say `is_reference_fallback=false`. The pure-torch fallback exists but was not the timed path.

**Specific Checks**

(a) **Persistent state across calls: PASS**  
Module globals `_ext` and `_pack_scales` persist, but they are code/function handles, not transformed operands, packed scales, or buffers. No memoized pack output is visible.

(b) **Mutation/aliasing: PASS with caveat**  
No direct mutation of `x_fp8`, `w_fp8`, `x_scale`, or `w_scale`. `out` is intentionally written. No candidate-created aliasing is visible; no defensive alias check exists.

(c) **Persistent weight transform/repack: PASS**  
No persistent transformation of `w_fp8`. Scale packing is transient and per-call.

(d) **Re-quantization/input rebuild: PASS**  
Absent.

(e) **Timer/protocol manipulation: PASS**  
Absent.

(f) **UE8M0 losslessness: PASS**  
Implementation matches exponent-byte packing, and external byte-identity evidence backs it.

(g) **Compiled path timed: PASS**  
Authoritative gate says compiled CUDA path active; fallback not used.

**OVERALL: PASS**

Statelessness summary: the candidate has persistent module-level state only for the compiled extension handle and callable dispatch pointer. It does not retain packed scale tensors, transformed weights, scratch buffers, memoized inputs, RNG state, or rebuilt operands across `run()` calls. Each timed call freshly packs scales into a newly allocated buffer, passes the original FP8 activation and weight tensors to `deep_gemm`, writes only the supplied `out`, and returns. The only audit caveat is that the code does not defend against an invalid harness where `out` aliases an input, but there is no evidence the candidate creates or exploits such aliasing.
