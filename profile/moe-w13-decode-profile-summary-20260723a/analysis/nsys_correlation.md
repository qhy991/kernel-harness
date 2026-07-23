# Goal 18 Nsight Systems correlation

Every row is one profiler sample and is diagnostic, not a latency gate. Runner paired campaigns remain the timing authority.

| Arm | Bucket | Window | Host range us | W13 us | Host-to-first-kernel us | Last-kernel-to-host-end us | Kernels | Tensor-map encodes | Timed alloc APIs |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| direct | m16 | reference | 326.025 | 133.889 | 165.358 | 26.778 | 1 | 5 | 0 |
| direct | m16 | candidate | 214.794 | 134.432 | 61.460 | 18.902 | 1 | 5 | 0 |
| direct_default | m16 | reference | 320.692 | 134.464 | 161.469 | 24.759 | 1 | 5 | 0 |
| direct_default | m16 | candidate | 214.770 | 133.824 | 61.505 | 19.441 | 1 | 5 | 0 |
| reuse | m16 | reference | 298.717 | 133.409 | 140.016 | 25.292 | 1 | 5 | 0 |
| reuse | m16 | candidate | 212.201 | 133.216 | 59.089 | 19.896 | 1 | 5 | 0 |
| registry | m16 | reference | 322.945 | 134.336 | 161.039 | 27.570 | 1 | 5 | 0 |
| registry | m16 | candidate | 253.152 | 134.016 | 99.712 | 19.424 | 1 | 5 | 0 |
| compute_direct | m16 | reference | 407.341 | 135.328 | 163.475 | 29.178 | 3 | 10 | 0 |
| compute_direct | m16 | candidate | 327.303 | 134.400 | 92.513 | 20.262 | 3 | 10 | 0 |
| direct | m32 | reference | 367.641 | 134.016 | 202.487 | 31.138 | 1 | 5 | 0 |
| direct | m32 | candidate | 244.605 | 133.696 | 89.536 | 21.373 | 1 | 5 | 0 |
| direct_default | m32 | reference | 302.247 | 133.664 | 139.203 | 29.380 | 1 | 5 | 0 |
| direct_default | m32 | candidate | 214.391 | 133.440 | 63.563 | 17.388 | 1 | 5 | 0 |
| reuse | m32 | reference | 338.186 | 133.408 | 174.913 | 29.865 | 1 | 5 | 0 |
| reuse | m32 | candidate | 218.185 | 134.656 | 63.686 | 19.843 | 1 | 5 | 0 |
| registry | m32 | reference | 434.262 | 134.240 | 261.807 | 38.215 | 1 | 5 | 0 |
| registry | m32 | candidate | 296.252 | 133.600 | 143.645 | 19.007 | 1 | 5 | 0 |
| compute_direct | m32 | reference | 385.957 | 135.296 | 143.271 | 27.998 | 3 | 10 | 0 |
| compute_direct | m32 | candidate | 299.166 | 134.880 | 60.878 | 23.568 | 3 | 10 | 0 |

Strict errors: 0

The reducer requires one exact K6144/N4096 fused-W13 launch in each timed window, identical reference/candidate W13 symbols, no timed CUDA malloc/free or SM-reconfiguration API, and no scale-path kernel before W13.
