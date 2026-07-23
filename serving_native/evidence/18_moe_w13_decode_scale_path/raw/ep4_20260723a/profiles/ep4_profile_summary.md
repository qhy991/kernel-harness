# Goal 18 EP4 full-region Nsys reduction

These single eager EP4 traces are structural diagnostics, not latency or EP8 promotion evidence. The host NVTX range includes the pre-event rank barrier and post-event rank-max reduction; the device-region span below starts at the first DeepEP dispatch kernel and ends at the last DeepEP combine kernel.

| Bucket | Arm | Host NVTX us, rank range | Device region us, rank range | Dispatch-to-W13 gap us | W13 us | W2 us | W2-to-combine gap us |
|---|---|---:|---:|---:|---:|---:|---:|
| M16 | reference | 1106.742--1133.730 | 481.118--529.630 | -0.384--70.815 | 227.487--242.144 | 121.088--128.767 | 2.432--3.168 |
| M16 | candidate | 1054.170--1075.306 | 493.566--520.317 | 29.376--71.264 | 227.359--242.175 | 122.879--128.288 | 1.376--3.232 |
| M32 | reference | 1551.633--1560.155 | 562.589--598.461 | 54.304--89.887 | 259.743--264.255 | 138.304--141.215 | 1.440--2.784 |
| M32 | candidate | 1217.499--1256.966 | 564.765--575.167 | 72.160--100.447 | 259.327--265.279 | 136.800--142.271 | 1.408--3.008 |

All 16 rank-windows contain the exact sequence:

`DeepEP dispatch x2 -> W13 -> SwiGLU+quant -> W2 -> DeepEP combine x2`

Each window performs ten tensor-map encodes for W13 plus W2 and has zero timed scale-path kernels, CUDA allocation/free calls, SM reconfiguration calls, or material adjacent-kernel overlap.

Strict errors: 0
