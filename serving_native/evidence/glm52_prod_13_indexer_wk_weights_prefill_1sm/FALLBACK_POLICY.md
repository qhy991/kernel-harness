# Task 13 fallback policy

Terminal disposition is `no-replacement`.

- SGLang remains unchanged at
  `c7565dba14221c900df749af18a74052aee91158`.
- No production registry entry, environment switch, model-wide enable, or
  candidate dispatch was added.
- Stock `UnquantizedLinearMethod.apply -> torch.nn.functional.linear` remains
  active for prefill M4096 and every other M, dtype, layout, model, layer,
  prefix, topology, stream mode, and graph mode.
- The CUTLASS extensions are task-local measured artifacts. They are not
  importable from the production SGLang path and must never be labeled as a
  production candidate.
- Unsupported candidate ABI probes fail before extension launch; there is no
  candidate-to-stock fallback after candidate invocation begins.

The only safe rollback is the state already present: keep stock enabled and do
not install either Task 13 extension.
