#!/usr/bin/env python3
"""Audit Task 04 after the complete evidence bundle has been committed."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
KH_ROOT = HERE.parents[2]
SGLANG_ROOT = KH_ROOT.parent / "sglang"
KH_BASE = "c153bced679f4e502792890557bfaa89ade31453"
SGLANG_BASE = "7ab48410199c87abd78bc6761d495bcc835069c9"
SGLANG_EVIDENCE_COMMIT = (
    "e32a87e1949cf38db0b4be0fa6e34779a3a8f224"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    kh_head = _git(KH_ROOT, "rev-parse", "HEAD")
    kh_status_before = _git(
        KH_ROOT, "status", "--short", "--untracked-files=all"
    )
    kh_merge_base = _git(KH_ROOT, "merge-base", kh_head, KH_BASE)
    kh_changed = _git(
        KH_ROOT, "diff", "--name-only", f"{KH_BASE}..{kh_head}"
    ).splitlines()

    sglang_head = _git(SGLANG_ROOT, "rev-parse", "HEAD")
    sglang_status = _git(
        SGLANG_ROOT, "status", "--short", "--untracked-files=all"
    )
    sglang_changed = _git(
        SGLANG_ROOT,
        "diff",
        "--name-only",
        f"{SGLANG_BASE}..{sglang_head}",
    ).splitlines()

    manifest = _load(HERE / "FINAL_MANIFEST.json")
    validation = _load(HERE / "VALIDATION.json")
    result_audit = _load(HERE / "RESULT_AUDIT.json")
    disposition = _load(HERE / "DISPOSITION.json")
    dispatch = _load(HERE / "dispatch_contract.json")
    stock = _load(
        HERE
        / "a0_leaf_identity_20260729a/stock_reproducibility_audit.json"
    )
    a1 = _load(HERE / "a1_deepgemm_20260729/terminal_audit.json")
    b1 = _load(HERE / "b1_cutlass_20260729/terminal_audit.json")
    b1_topology = _load(
        HERE / "b1_cutlass_20260729/topology_audit.json"
    )

    runner_exit_codes = (
        HERE
        / "b1_cutlass_20260729/timings/runner_exit_codes.tsv"
    ).read_text().splitlines()
    ncu_artifacts = sorted(
        str(path.relative_to(HERE))
        for path in HERE.rglob("*")
        if path.is_file()
        and (
            path.suffix.lower() == ".ncu-rep"
            or "ncu" in path.name.lower()
        )
    )
    forbidden_kh_changes = [
        path
        for path in kh_changed
        if path.startswith(
            (
                "legacy/",
                "testbench/harness/",
                "testbench/tasks/glm52/",
            )
        )
    ]
    required_reports = [
        "README.md",
        "REPORT.md",
        "DISPOSITION.json",
        "ATTEMPT_LEDGER.md",
        "SOURCE.md",
        "VALIDATION.md",
        "VALIDATION.json",
        "FINAL_MANIFEST.json",
        "RESULT_AUDIT.json",
        "knowledge_entry.json",
        "SHA256SUMS",
    ]

    checks = {
        "kernel_harness_evidence_tree_clean_before_audit": (
            kh_status_before == ""
        ),
        "kernel_harness_descends_from_exact_base": (
            kh_head != KH_BASE and kh_merge_base == KH_BASE
        ),
        "kernel_harness_forbidden_paths_unchanged": (
            not forbidden_kh_changes
        ),
        "sglang_exact_evidence_commit": (
            sglang_head == SGLANG_EVIDENCE_COMMIT
        ),
        "sglang_tree_clean": sglang_status == "",
        "sglang_only_documentation_changed": sglang_changed
        == ["docs/glm52_task04_attn_q_b_prefill_2sm.md"],
        "environment_source_binary_cache_manifest_passed": (
            manifest["passed"] is True
            and manifest[
                "exact_requested_base_heads_before_campaign_commit"
            ]
            is True
        ),
        "disk_threshold_passed": (
            manifest["disk"]["threshold_passed"] is True
        ),
        "task_local_cache_paths_passed": (
            manifest["cache"]["all_environment_paths_task_local"] is True
        ),
        "exact_q_b_reachability_not_indexer": (
            stock["exact_attention_q_b_prefill_route"] is True
        ),
        "stock_same_source_reproducibility": (
            stock["same_source_reproducible"] is True
        ),
        "stock_packed_abi_and_graph_liveness": (
            stock["packed_production_abi"] is True
            and stock["semantic_graph_liveness"] is True
        ),
        "stock_genuine_two_sm": (
            stock["stock_is_genuine_two_sm"] is True
            and stock["topology"]["utcqmma_2cta_count"] > 0
            and stock["topology"]["utcqmma_1cta_count"] == 0
            and stock["actual_captured_cluster_2x1x1"] is True
        ),
        "a1_terminal_audit_passed": a1["passed"] is True,
        "a1_direct_specialization_controls_all_fail": all(
            item["all_series_pass"] is False
            for item in a1[
                "same_process_specialization_comparisons"
            ].values()
        ),
        "a1_all_production_graph_boundaries_fail": all(
            a1["selected_mnk_boundaries"][name]["all_series_pass"]
            is False
            for name in ("leaf_graph", "apply_graph", "region_graph")
        ),
        "a1_graph_semantics_and_two_sm_pass": all(
            a1["selected_mnk_boundaries"][name][
                "all_candidate_captures_live_and_two_sm"
            ]
            is True
            for name in ("leaf_graph", "apply_graph", "region_graph")
        ),
        "b1_terminal_audit_passed": b1["passed"] is True,
        "b1_all_three_runner_processes_exit_zero": (
            len(runner_exit_codes) == 3
            and all(line.endswith("\t0") for line in runner_exit_codes)
        ),
        "b1_all_three_performance_series_fail": all(
            item["performance_gate_passed"] is False
            for item in b1["timings"].values()
        ),
        "b1_correctness_graph_topology_pass": all(
            b1[name]["passed"] is True
            for name in ("correctness", "graph", "topology")
        ),
        "b1_all_three_genuine_two_sm": all(
            item["proved_two_sm"] is True
            for item in b1_topology["variants"].values()
        ),
        "profile_gated_stop_applied": (
            b1["stop_rule"]["all_variants_trigger_stop"] is True
            and b1["stop_rule"]["refinement_eligible"] is False
            and b1["stop_rule"]["focused_refinements_run"] == 0
        ),
        "ncu_not_invoked_without_concrete_question": (
            b1["stop_rule"]["ncu_invoked"] is False
            and b1["stop_rule"]["concrete_profiler_question"] is None
            and not ncu_artifacts
        ),
        "dispatch_contract_passed": dispatch["passed"] is True,
        "explicit_candidate_never_silently_stock": (
            dispatch["exact_armed"]["counts"]["stock_invocations"] == 0
            and dispatch["explicit_selected_unsupported"][
                "stock_calls_after_explicit_selection"
            ]
            == 0
            and dispatch["intentional_post_selection_failure"][
                "stock_retry_after_failure"
            ]
            is False
        ),
        "production_default_off": (
            disposition["production_default"] == "stock"
            and disposition["candidate_enabled"] is False
            and disposition["runtime_integration_changed"] is False
        ),
        "all_citable_results_validate": (
            result_audit["passed"] is True
            and result_audit["citable_result_count"] == 17
            and result_audit["superseded_result_count"] == 1
        ),
        "final_validation_passed": validation["passed"] is True,
        "checkpoint_tp8_unavailable_but_not_candidate": (
            manifest["external_acceptance"][
                "checkpoint_weights_available"
            ]
            is False
            and manifest["external_acceptance"]["tp8_available"] is False
            and disposition["external_acceptance"]["eligible"] is False
        ),
        "terminal_disposition_no_replacement": (
            disposition["disposition"] == "no-replacement"
        ),
        "all_required_reports_present": all(
            (HERE / name).is_file() for name in required_reports
        ),
    }
    passed = all(checks.values())
    document = {
        "schema": "task04_completion_audit_v1",
        "passed": passed,
        "disposition": "no-replacement",
        "kernel_harness_evidence_commit": kh_head,
        "kernel_harness_base": KH_BASE,
        "sglang_evidence_commit": sglang_head,
        "sglang_base": SGLANG_BASE,
        "checks": checks,
        "kernel_harness_changed_paths": kh_changed,
        "kernel_harness_forbidden_changes": forbidden_kh_changes,
        "sglang_changed_paths": sglang_changed,
        "ncu_artifacts": ncu_artifacts,
        "required_reports": {
            name: (
                {
                    "path": str((HERE / name).resolve()),
                    "self_referential_manifest": True,
                }
                if name == "SHA256SUMS"
                else {
                    "path": str((HERE / name).resolve()),
                    "sha256": _sha256(HERE / name),
                }
            )
            for name in required_reports
        },
        "note": (
            "This audit is written after checking that the evidence commit "
            "and SGLang evidence commit are clean. The audit itself and the "
            "regenerated SHA256SUMS are committed in the terminal follow-up "
            "commit."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "passed": passed,
                "checks": len(checks),
                "failed": [
                    name for name, value in checks.items() if not value
                ],
                "kernel_harness_evidence_commit": kh_head,
                "sglang_evidence_commit": sglang_head,
            },
            sort_keys=True,
        )
    )
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
