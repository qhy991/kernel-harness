# Task 09 source and build provenance

Required starting heads:

- Kernel-Harness `621ae756daf7335aa5d2677872357c67721ece4c`;
- SGLang `4024710430a696b93f0d8347a2b484425aa091a7`.

Task 09 added only Kernel-Harness probes, tests, candidates, and evidence:

| Commit | Purpose |
| --- | --- |
| `fb54340` | A0/A1 probe and contract tests |
| `ffa463d` | nested DeepGEMM cache resolution |
| `ed3386d` | fail-closed SGLang JIT cache rebinding |
| `dbef393` | bounded CUTLASS B1 source, builder, probe, and tests |
| `5ebca72` | A0 boundary controls |
| `a997dca` | explicit dynamic-cubin reuse audit |
| `3e11689` | adversarial correctness |
| `f2ebbe2` | stock leaf graph binding |
| `09193d1` | exact binary audit |
| `05c8a83` | Blackwell CLC/barrier SASS recognition |
| `55924f3` | qualitative same-lock Nsys capture |
| `6c1e584` | independent raw-pair performance auditor and tamper tests |
| `cae80d4` | terminal documentation and evidence packager |
| `cd15399` | fail-closed graph-cluster packaging correction |

Clean measurement commits are recorded per result:

- A1 NK/MNK: `ed3386dbc8e0798ecef618cad17a5051423210e0`;
- A0 boundaries: `a997dcac56886c84fee39e8abd94cdb8291fa46a`;
- authoritative B1 plus Nsys source:
  `55924f3cc6807a370c93a8d592e47c1d0c53863b`.

SGLang remained clean at its required head throughout and has no Task 09
production dispatch. `SOURCE_PROVENANCE.json` rehashes every measured or
packaging source against its committed blob and binds the exact B1 module.

Primary artifact identities:

| Artifact | SHA256 |
| --- | --- |
| installed DeepGEMM `_C.so` | `0901459aa5687df50b030f1516d1de38afb24ed920d060583d932fb465f70a07` |
| B1 CUTLASS module | `f7ef56c4aa0987fc98deeb25d86f730502fdafc0c7d98a86dcd71978d4a61681` |
| B1 CUDA source | `df65ff4189f161de01cd24451799bf67cc1312711a34375563e09dd42bd6115b` |
| authoritative B1 stock cubin | `44868f3894e1ee506daa9e26b17e3c06e4c82e15f92eae026e078bc9dd5994b0` |

No commit was pushed and no remote state was modified.
