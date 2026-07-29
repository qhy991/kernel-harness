# Task 02 evidence manifest

The complete mutable build/JIT cache is intentionally not committed. The
selected source, NCU reports and analysis are tracked in Git; raw timing,
correctness, graph, code-generation and build artifacts remain under the
task-local cache:

```text
/home/qinhaiyan/glm52-v2-goal-runs/cache/02-attn_fused_qkv_a_prefill
```

`RAW_SHA256SUMS` authenticates every result used in the attempt ledger, both
adversarial-probe revisions, stock/A1/A2/A3/B1 device code, the CUTLASS build,
and the tracked NCU evidence. Verify from the Kernel-Harness root:

```bash
sha256sum -c \
  serving_native/evidence/glm52_prod_02_attn_fused_qkv_a_prefill/RAW_SHA256SUMS
```

The final six schema-v2 result artifacts were independently re-audited with
file verification:

```bash
for f in \
  clean_leaf_eager.json clean_apply_eager.json clean_region_eager.json \
  clean_leaf_graph.json clean_apply_graph.json clean_region_graph.json
do
  python3 serving_native/audit_result.py \
    "/home/qinhaiyan/glm52-v2-goal-runs/cache/02-attn_fused_qkv_a_prefill/integration/${f}" \
    --json
done
```

All six returned `valid=true`, no errors and no warnings. The eager artifacts
returned `performance_gate_passed=true`; the graph artifacts returned
`performance_gate_passed=false` and are valid diagnostic non-wins because the
frozen production prefill route is eager.

## Retained source identities

| Artifact | SHA256 |
|---|---|
| final integration candidate | `99e509e0755734f0391986b4f2262546d1feb23c3b334049d7cfcbc57a0d249d` |
| adversarial integration probe v2 | `dc1ce1568521776418d47def77ee7e65cc6d00f6b0621b530ab215583ae88336` |
| A1 direct-N/K candidate | `1837d9d7785e0c7f00286015a526ddcfba11ee9acf626cf9795d0cae5ce6f0c6` |
| A2 direct-M/N/K candidate | `32a431b6ed9ed340393e363bf4d64c40375b72d97d1750dc29257d7d6ee1b1ce` |
| A3 128-SM candidate | `ed244d40e14bdca4b76e07e90da5c3ad83dd1b5a14b1a59649979350116a60d1` |
| B1 CUTLASS CUDA source | `943d543db26cc9c0f7d0464919fa063e0d00e405d285f5be841ae4101d947320` |
| SGLang `environ.py` | `36a857a88e9c42b7d59dd832ed899744a815627724fb60bcecf2b822be290094` |
| SGLang `context.py` | `3d27f6fc5a2b825d25adbc377791a1d8db58f4bfd9121ecfd322b6e3ae060a82` |
| SGLang `fp8.py` | `8a640b1916cdf1bd04b6f7f2953b6e61f55633542d9710855973deecd7ebd257` |
| SGLang `fp8_utils.py` | `58657c2cfa1281dd6fac489791950b54586a868c51fbc9ba69b4621894e0f4ad` |
| SGLang `deepseek_v2.py` | `6e9a8c85396e496da379f997875ff795fd25d817b84496180c44dd223d5b7b0b` |
| focused SGLang test | `6a03469e58aeb3164267c8e7fd81159dbed0293d41ae1b4d2d01f92eaae11b15` |

## Provenance cautions

Final results record clean implementation heads, physical GPU UUID, clocks,
toolchain, imports, artifact hashes, raw ordered samples, identities, graph
nodes, hit/fallback accounting and fresh-input correctness. Evidence-only
commits necessarily move repository HEAD after measurement; they do not alter
the measured source hashes above.

The preliminary integration artifacts are preserved because they explain each
optimization and failed gate. Only files prefixed `clean_` support the final
performance claim. `adversarial_correctness.json` is the disclosed v1
probe-design failure; `adversarial_correctness_v2.json` is the passing
adversarial result.
