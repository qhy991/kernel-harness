# GLM-5.2 MoE W2 decode pack/launch evidence

This directory is the evidence index for goal 06. It separates facts proved by
source inspection from measurements produced under the four-GPU lock. The
local disposition is no replacement with stock fallback; the original EP8
production acceptance remains externally blocked.

## Scope

The production acceptance target is GLM-5.2 on B200 with TP8/DP8/EP8, local
decode buckets M16 and M32, 32 local experts, and the full
`dispatch -> W13 -> SwiGLU+quant -> W2 -> combine` region. This host exposes
four GPUs. Consequently:

- the single-GPU component and handoff workloads preserve the EP8-local W2
  tensor shapes, but they are not EP8 communication or end-to-end evidence;
- the four-rank DeepEP workloads are explicitly EP4 diagnostics and may not be
  relabelled as EP8; the composed region is specifically a lower-level eager,
  no-overlap EP4 diagnostic using raw dispatch/combine buffer calls; and
- stock SGLang remains enabled until the unchanged eight-rank correctness,
  graph-replay, full-region, and end-to-end acceptance gates pass externally.

The plan catalogue fixes DeepGEMM `expected_m=4/8`, while the current SGLang
checkout's source formula computes 5/9. Both are retained under distinct
workload names. The 4/8 rows are plan-catalogue probes and 5/9 is source-derived,
not a deployed-runtime fact; an external EP8 trace must resolve the difference.

## Evidence map

- `reachability_and_contract.md` records the exact source path, packed-scale
  ABI, allocations, overlap contract, and the local DeepGEMM ABI caveat.
- `hypotheses_and_attempts.md` is the append-only-in-spirit experiment ledger
  for this session, including the direct/reuse/registry negative-result record.
- `measurement_status.md` contains the completed locked RESULT_JSON tables,
  profiler decomposition, acceptance matrix, and exact stock policy.
- `final_report.md` gives the concise no-replacement disposition, binding limit,
  source/test outcome, immutable artifact hashes, and external EP8 blocker.
- `deepep_overlay_provenance.json` identifies the CPU-copied, pinned stock
  DeepEP EP4 dependency by source commit, wheel hash, extension hash, and the
  completed campaign runtime-probe hash.
- `deepep_stock_build_record.md` makes the upstream, base commit, build command,
  artifact chain, isolation, and completed locked import resolution
  self-contained.
- `cpu_validation.md` records structural checks, the completed locked campaign,
  and the still-pending wrapped repository-verifier retry.
- `gpu_lock_attempts.md` records both exit-75 scheduler refusals and the one
  admitted serialized campaign without confusing the two.
- `ep8_external_acceptance_runbook.md` freezes the unchanged eight-rank
  production gates and fail-closed policy for the external validation lane.
- `testbench/knowledge/entries/glm52--moe_down_proj_decode--b200--20260722a.json`
  records the production-serving no-win lesson with frozen-task performance
  fields left null; it does not recast serving-native data as a task-gate run.
- `serving_native/tools/run_moe_w2_decode_pack_launch_campaign.sh` serializes
  the available single-GPU and EP4 measurements under one outer lock.
- `serving_native/tools/summarize_moe_w2_decode_pack_launch.py` validates the
  exact campaign inventory and raw samples, reduces paired trials without
  averaging medians, correlates profiler exports, and always retains the EP8
  promotion boundary.
- `serving_native/tools/moe_w2_graph_replay_check.py` alternates graph-static
  inputs, uses a fresh stock eager oracle, poisons captured output before every
  replay, and can check either stock or a named candidate. It explicitly refuses
  DeepEP workloads, whose graph contract belongs to the SGLang decode adapter.
- `serving_native/tools/check_moe_overlap_abi.py` executes the SGLang mocked
  plain-call routing and overlap/recipe/signal/tuple-return tests without
  relying on pytest being installed in the serving environment. Runtime probes,
  not these mocks, establish packed dtype/layout.

## Locked campaign

The completed authoritative campaign is:

```text
/home/qinhaiyan/glm52-goal-runs/06-moe_w2_decode_pack_launch/artifacts/moe_w2_decode_pack_launch_20260722_a
```

It passed 215/215 manifest rows and strict reduction with zero errors. The
manifest/summary JSON/summary Markdown SHA256 values are respectively
`d66b5268db5887a15d92cde9cfc658c0aafcb9a2004e72de29767d5c069aa42e`,
`e1ec90368230b9dd2a5c5f271a4f23e164db757f86b43e50bc2a519cd13bc9e4`, and
`a84e56d9ed2fd39f433e31f55e435d9809b3c0082953174933d263b1909d3ccb`.
The results directory contains 176 strict inventory JSON artifacts plus the
separately validated auxiliary `overlap_abi_check.json`.

For a fresh campaign, use a new output directory and run only as follows.

Run the campaign only as the direct command owned by the all-GPU wrapper:

```bash
/home/qinhaiyan/glm52-goal-runs/with_all_gpus_lock.sh \
  serving_native/tools/run_moe_w2_decode_pack_launch_campaign.sh \
  <new-output-directory-outside-both-worktrees> [stock-deepep-overlay]
```

The script verifies the wrapper-provided `CUDA_VISIBLE_DEVICES=0,1,2,3` and all
five inherited lock descriptors, refuses to overwrite an output directory,
refuses output inside either source worktree,
never acquires a second lock, and continues after individual failures so the
manifest retains every command status (except a failed `check_env`, which
aborts before measurements). Command artifacts are marked unsafe to
replay bare. If no stock DeepEP overlay is available, it
records all EP4 runtime/communication commands as skipped and still runs the
single-GPU plan-catalogue and current-source compute lanes.

The paired arms include two deliberately non-promotable floors (direct launch
and process-global output reuse) plus the reached SGLang registry integration
under the exact down-projection allowlist and M filter. A registry row is valid
only when its log proves the `moe_masked:moe_down_proj:decode:m16|m32` hit;
silent stock fallback is not counted as a candidate result.

The output manifest carries a topology and evidence-scope label for every row.
Only values copied from generated runner JSON are latency claims; terminal
impressions and profiler cursors are not accepted as benchmark numbers.
