**Decision: all shapes are `NO_GO` for the hard 65% MFU target.**

The NCU evidence does **not** show recoverable headroom that justifies a custom CUDA/CuTe device-kernel escalation under DEC-2. The dominant residual idle is long-scoreboard TMA latency plus producer-consumer barrier sync in a warp-specialized tcgen05 kernel already using ~209 KB shared memory, 8 stages, and 1 CTA/SM. DRAM is idle, math pipe throttle is negligible, and tensor activity rises monotonically with M, so the remaining loss looks like fixed pipeline fill/drain and latency amortization for this K=2048 geometry, not a removable hotspot.

The arithmetic ceiling is the decisive part: even deleting the identified scheduling waste only gets roughly **51% / 58% / 58% MFU**, still below 65%. A custom kernel attempt would need to find additional, unobserved headroom beyond the measured waste and beat DeepGEMM’s hand-tuned SM100 path by **~1.34x / 1.16x / 1.12x**. The supplied NCU data does not support that.

One nuance: I would not phrase the body as “tensor-pipe-bound” in the usual sense, because tensor pipe active is only 66-75% and `math_pipe_throttle` is ~0.02. The better diagnosis is **tcgen05/TMA pipeline-latency limited with intrinsic synchronization idle**, while still being compute-side rather than DRAM-bandwidth limited. That nuance does not change the verdict.

Per-shape final verdicts:

| Shape | Verdict | One-line justification |
|---|---:|---|
| `M=1024` | `NO_GO` | Current MFU ~48.5% needs ~1.34x, but even perfect removal of measured scheduling waste caps near ~51%; NCU idle is fixed pipeline latency, not recoverable custom-kernel headroom. |
| `M=2048` | `NO_GO` | Current MFU ~56.0% needs ~1.16x, while the verified scheduling-waste ceiling is only ~58%; long-scoreboard/barrier stalls remain intrinsic to the stage/smem-limited pipeline. |
| `M=4096` | `NO_GO` | Current MFU ~58.0% needs ~1.12x, and scheduling waste is already tiny; tensor duty improves with M but plateaus below target due to pipeline latency rather than a correctable bottleneck. |

So the honest DEC-2 decision is: preserve the confirmed **PARTIAL WIN** candidate and NCU reports, do **not** escalate any of the three shapes to a targeted custom CUDA/CuTe kernel campaign for the hard 65% target.
