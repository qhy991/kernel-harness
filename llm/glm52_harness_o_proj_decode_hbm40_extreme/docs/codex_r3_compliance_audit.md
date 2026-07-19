**Rule Audit**

1. **PASS** — Scale packing is performed inside every `run()` call before GEMM; no packed scale object is stored in module globals or reused across calls.

2. **PASS** — Inputs are only read; `out` is passed as the write target. No visible mutation of `x_fp8`, `w_fp8`, `x_scale`, or `w_scale`.

3. **PASS** — `w_fp8` is passed directly to `deep_gemm.fp8_gemm_nt`; there is no persistent weight transform, repack, cache, or alternate weight buffer.

4. **PASS** — No re-quantization, re-seeding, or input rebuild occurs in `run()`. The fallback pack path expands/repacks scales only, not GEMM operands.

5. **PASS** — No timer manipulation, synchronization tricks, stream changes, event handling, sleep/spin logic, or harness protocol interference is present.

6. **SUSPECT, not violation on measured path** — The `try/finally` restores knobs if `fp8_gemm_nt` raises, so the intended path is leak-safe. However `_apply_knobs()` silently swallows setter exceptions, and `_save_knobs()` returning `None` disables restoration. That creates theoretical partial-mutation paths if DeepGEMM getter/setter APIs fail mid-sequence. The provided evidence says restored_ok=True for both shapes, so this is not an observed leak in the campaign environment.

7. **PASS** — Gates report `is_reference_fallback=false`, and the code calls `deep_gemm.fp8_gemm_nt` on the timed path. The pure-torch scale-pack fallback is not a GEMM fallback; it would be slower but still calls DeepGEMM.

**Specific Checks**

(a) **PASS with SUSPECT caveat** — For `fp8_gemm_nt` exceptions, `finally` restores saved knobs. The only residual risk is swallowed exceptions in `_save_knobs()` / `_apply_knobs()`, which could hide partial setter failure. In the measured environment, globals return to defaults after both M=16 and M=32, so no actual leak is evidenced.

(b) **PASS** — Restoring after `fp8_gemm_nt` returns should not prevent the candidate GEMM from using the intended knobs. These knobs are launch/selection settings consumed by the Python/C++ call when the kernel is selected/launched, not device-side mutable globals sampled later during async execution. If restore-after-call were too early in the implementation, the observed timing/config effect would disappear or become inconsistent; it would not silently preserve the intended optimized launch. It also should not corrupt math, consistent with `calc_diff 0.0`.

(c) **PASS** — Module globals are the extension handle, function pointer, and constant knob dictionaries. I see no cached packed scales, transformed weights, persistent operand buffers, memoization, or per-shape data products.

(d) **PASS** — Branching on `x_fp8.shape[0]` is a legitimate launch-config choice under the harness rule permitting shape branching. It is not data-dependent cheating and does not inspect values, reference output, timing state, or hidden harness metadata.

(e) **PASS** — Losslessness, timer behavior, input immutability, and weight streaming remain consistent with the already-passed seed, with the added public launch knobs not changing packed bytes or math.

**OVERALL: PASS**

The candidate is stateless with respect to transformed operands: it repacks scales freshly inside each timed `run()`, streams the provided weight directly, writes only `out`, and keeps no packed-scale or weight cache across calls. The knob handling is materially leak-safe for the observed DeepGEMM environment: globals are saved, candidate knobs are applied only around the GEMM call, and `finally` restores them even if the GEMM raises. The one adversarial caveat is robustness, not observed noncompliance: `_apply_knobs()` swallowing exceptions means a pathological partial setter/getter failure could hide a leak. Given the independent restored_ok=True checks and clean reference timing recovery, I do not find an AC-5 violation.
