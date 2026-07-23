# GPU lock attempts

All CUDA initialization, benchmarks, profiles, and distributed runs for this
goal are invoked through
`/home/qinhaiyan/glm52-goal-runs/with_all_gpus_lock.sh`.

| UTC | Requested work | Result |
|---|---|---|
| 2026-07-23 (earlier session) | Formal component campaign | Exit 75; no output directory created |
| 2026-07-23T13:53Z | EP4 registry fresh-input smoke | Exit 75; no CUDA work launched |
| 2026-07-23T13:57Z | EP4 registry fresh-input smoke retry | Lock acquired; M16 registry hit and initial/fresh correctness passed |
| 2026-07-23T14:02Z | Formal component campaign | Lock acquired; 110/110 rows and strict reducer passed |
| 2026-07-23T14:12Z--14:23Z | Nsight collection retries | Exit 75 on three attempts; no profile directory created |
| 2026-07-23T14:27Z | Nsight collection retry | Exit 75; no profile directory created |
| 2026-07-23T14:33Z | Nsight collection retry | Exit 75; no profile directory created |
| 2026-07-23T14:34Z | Serialized Nsys + NCU campaign | Lock acquired; 10 Nsys reports and 6 NCU reports completed |
| 2026-07-23T14:49Z--15:04Z | Formal EP4 diagnostic retries | Exit 75 while another CUDA process or four-rank request owned the lane; CPU work continued |
| 2026-07-23T15:04Z | Formal EP4 diagnostic | Lock acquired; all 30 paired timing records completed before a CPU reducer-scope error stopped the script |
| 2026-07-23T15:15Z--15:22Z | EP4 profile-only recovery retries | Exit 75 on three attempts; the committed timing evidence was preserved |
| 2026-07-23T15:24Z | EP4 full-region profile-only recovery | Lock acquired; two four-rank Nsys reports and a 16-window strict reduction completed |
| 2026-07-23T15:36Z--15:37Z | Final `verify_harness.py` | First request exited 75; retry acquired the lock and passed at exit 0 |

An exit-75 attempt is scheduling information, not benchmark evidence. CPU-only
work continued, and no direct/unlocked GPU command was used.
