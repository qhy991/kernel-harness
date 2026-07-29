# Task 08 source and build provenance

Exact campaign bases:

- Kernel-Harness `6b9b44b7667f2cd7132144869075d0477e45e012`;
- SGLang `32165c92ec2a80e46db99e27430c4b7554379d9a`.

Implementation revisions:

- SGLang `4024710430a696b93f0d8347a2b484425aa091a7`: dedicated,
  default-off two-SM gated-dual API and epilogue;
- Kernel-Harness `1c80686374577b3c773bcd8cffc24de4b4c4f14a`:
  candidates and exact probes;
- Kernel-Harness `4be148bcab06738877a4f1c1bffc314cd3d7c4ed`:
  production-PDL correction and CUTLASS PDL launch.

The initial PDL-false diagnostic bundle was preserved by
`b20d0bd` and explicitly superseded. The final evidence commit descends from
the implementation revisions above. `SOURCE_PROVENANCE.json` rehashes every
build-recorded candidate file against the exact committed blob and records
clean packaging worktrees.

Primary binary identities:

| Artifact | SHA256 |
| --- | --- |
| current-source stock `_C.so` | `ff0c4707948ba260826499514e505634eb0f081de89b8fd280139687667ee6a5` |
| staged Task 08 `_C.so` | `cb4d25eaa662581a170a5d22410f4866196e3f1331d9dda4f26579ed11fea0fd` |
| stock compiled-NK cubin | `f3a323ade4c7a17fc905fe58c723c44a63ac24bb3e8613e140ace92f151bb3ce` |
| B1 CUTLASS PDL module | `2d7981463e1db5368443c6bf7788a955a5e499391a449a25715932626436bdb7` |
| B2 gated-dual cubin | `aecbab1be902e274a32a5584cdb446b365e86dbd90a5bee0e37d30e741cae39a` |

`FINAL_MANIFEST.json` and `SHA256SUMS` are the authoritative file-level
closure. No source or evidence was pushed.
