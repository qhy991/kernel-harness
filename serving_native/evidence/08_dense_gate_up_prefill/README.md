# GLM-5.2 Task 08 evidence

Terminal disposition: **`no-replacement`**. Production remains stock and
default off.

Task 08 covers only the standalone sparse-layer shared expert at
`M=4096`, physical gate-up `N=4096`, `K=6144`, and the fair fused boundary
that emits BF16 SwiGLU `N=2048`.

Authoritative records:

- `TERMINAL_DISPOSITION.json`: machine-readable disposition and staged-gate
  rationale;
- `results/performance_core.json`: raw same-process AB/BA samples;
- `results/performance_core.audit.json`: independent recomputation;
- `results/fault_matrix.json`: adversarial packed-ABI, semantic, graph,
  downstream, and fail-closed checks;
- `binary_audit/`: stock and candidate PTX/SASS/ELF/resource evidence;
- `SOURCE_PROVENANCE.json`: exact-base and committed-source audit;
- `FINAL_MANIFEST.json` and `SHA256SUMS`: content manifest.

The first measurement pass accidentally retained the standalone DeepGEMM
library default `PDL=false`. It is preserved under `attempts/pdl_false/` and
is explicitly non-production evidence. Every authoritative final result
initializes SGLang's production `PDL=true` once before work; PDL is never a
candidate sweep.

No production dispatch or default was added. The dedicated Task 08 SGLang
symbol is unreachable from stock APIs unless explicitly called by these
experiments. No branch was pushed.
