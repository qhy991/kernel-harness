# EP4 reduction recovery

The 30 paired timing commands completed successfully from clean
Kernel-Harness commit `68226fb81950d6c8b6dacc485fe9c0b75a4f2906` and clean
SGLang commit `f93f8867b4bc124c9809c9110ec7361ed11b6b4a`. The first
post-processing pass then exited 2 before profiling because the reducer
incorrectly required DeepGEMM PDL to resolve true for the dispatch-only and
combine-only workloads.

Those 12 component records correctly report `deep_gemm_pdl.applicable=false`;
only the 18 full MoE-region records execute DeepGEMM, and all 18 report both
`applicable=true` and `resolved=true`. Commit
`2bdf28f0fee2cc2faf73f7a4c62a4297b25f21e8` scopes the reducer check to that
contract and adds a profile-only recovery command. Re-running only the CPU
reducer against the preserved JSON records produced 10 expected groups, zero
strict errors, and `passed=true`. No timing command or raw timing JSON was
rerun, edited, or replaced.

The preserved timing manifest contains 30/30 PASS rows and has SHA-256
`cb1af8331f268f3c8daaaa36630497bc2bbb1d5cee20562ed79204f9106e4681`.
The corrected `campaign_summary.json` has SHA-256
`56530b1b37543bf1a8ca2be365662da9768762531d68696e47261d12ecb843bb`.
