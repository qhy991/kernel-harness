# Task-27 harness identity audit

This is a focused correction audit, not a new performance measurement.

The discarded untracked `validation_driver.py` used one stock
`Fp8LinearMethod` for both labels and is not valid evidence. The file is
absent, and no benchmark command, artifact provenance, or result document in
the cache inventory uses it or either retired custom schema. Any future result
that names the file, its removed route helper, or either custom schema is
rejected by `audit_harness_identity.py`.

The accepted `gpu-bundle-20260728-v3` is retained because its recorded command
and hashed artifacts point to the later canonical serving-native V2 harness at
Kernel-Harness commit `30c5ad24...`, not the discarded driver. Git-bound source
inspection proves two method/layer instances, candidate production
configuration, shared tensors, the stock layer on the reference side, and the
private exact-DECODE context on the candidate side. Its eager and graph
profiles independently distinguish dynamic stock N/K from candidate fixed
N6144/K16384.

After the CPU gates passed, one minimal scheduler-wrapped B200 audit exercised
the stronger runtime assertions at Kernel-Harness commit `c5d74015...` and
unchanged SGLang commit `e57b4048...`. For M16 and M32 it proved:

- distinct stock/candidate layers, methods, and runner callables;
- identical input, weight, and weight-scale tensor objects;
- the exact stock function pointer and a separately bound private candidate;
- exact private `DECODE` mode/M at the compiled-NK leaf while legacy mode/M
  remained untouched;
- one real `w8a8_block_fp8_matmul_deepgemm_compiled_nk` call;
- zero `TARGET_VERIFY` and prefill hits; and
- exact output, stream/allocation parity, and context restoration.

The command used the task-local caches through
`/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh -- ...` on physical GPU
0 (`GPU-30b619de-87f2-1862-0d07-a595da8fe417`). `environment.txt` records the
repository heads, flags, cache paths, clocks, and disk state.

Files:

- `bundle_identity.json`: CPU-only Git/provenance/schema/kernel-identity audit
  of accepted bundle v3 plus the task-cache stale-driver inventory;
- `runtime_contract.json`: live detailed pointer/tensor/context/leaf audit;
- `environment.txt`: exact runtime environment and source heads;
- `wrapper.log`: scheduler allocation and pass result; and
- `SHA256SUMS`: hashes for this directory.
