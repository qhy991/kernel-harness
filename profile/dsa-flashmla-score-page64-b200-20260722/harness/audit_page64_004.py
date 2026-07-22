#!/usr/bin/env python3
"""CPU-only integrity audit for the authoritative goal04 campaign."""

from __future__ import annotations

import hashlib
import json
import statistics
import subprocess
from pathlib import Path


RUN_ROOT = Path(__file__).resolve().parents[1]
ATTEMPT = RUN_ROOT / "attempts" / "page64-004"
ANALYSIS = ATTEMPT / "analysis"
ARTIFACT = RUN_ROOT / "artifacts" / "flashmla_goal04_page64_ops.so"
SGLANG_ROOT = RUN_ROOT.parents[2] / "sglang"
EXPECTED_SHA256 = "063882d2195c0b454523184ab0d98808e5acfc6ddfef6b8618a53f83d421c853"


def load(name: str) -> dict:
    return json.loads((ANALYSIS / name).read_text())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    assert (ANALYSIS / "campaign.complete").is_file()
    assert sha256(ARTIFACT) == EXPECTED_SHA256
    dynamic = subprocess.check_output(["readelf", "-dW", ARTIFACT], text=True)
    relocations = subprocess.check_output(["readelf", "-rW", ARTIFACT], text=True)
    assert "SYMBOLIC" in dynamic
    assert "run_flash_splitkv_mla_fp8_sparse_kernel" not in relocations

    before = load("identity_before.json")
    after = load("identity_after.json")
    assert before["physical_gpu"] == after["physical_gpu"]
    before_query = before["nvidia_smi_query"].split(", ")
    after_query = after["nvidia_smi_query"].split(", ")
    assert before_query[1] == after_query[1]
    assert before["environment"]["SGLANG_GLM52_OPT"] == "0"
    assert after["environment"]["SGLANG_GLM52_OPT"] == "0"
    custom_dispatch = subprocess.run(
        ["git", "-C", SGLANG_ROOT, "grep", "-n", "sgl_kernel_goal04_page64", "--", "."],
        text=True,
        capture_output=True,
        check=False,
    )
    assert custom_dispatch.returncode == 1, custom_dispatch.stdout

    eager_speedups: dict[str, list[float]] = {}
    graph_speedups: dict[str, list[float]] = {}
    for m in (16, 32):
        eager_speedups[str(m)] = []
        graph_speedups[str(m)] = []
        for run in (1, 2, 3):
            eager = load(f"paired_m{m}_run{run}.json")
            pairs = eager["paired_samples"]
            assert len(pairs) == 100
            for index, pair in enumerate(pairs):
                expected = ["reference", "candidate"] if index % 2 == 0 else ["candidate", "reference"]
                assert pair["order"] == expected
                assert pair["reference_ms"] == eager["reference"]["samples_ms"][index]
                assert pair["candidate_ms"] == eager["candidate"]["samples_ms"][index]
            paired_median = statistics.median(pair["speedup"] for pair in pairs)
            assert paired_median == eager["candidate"]["speedup"]
            assert not eager["candidate"]["passes_3pct_median_gate"]
            eager_speedups[str(m)].append(paired_median)

            graph = load(f"graph_m{m}_run{run}.json")
            pairs = graph["pairs"]
            assert len(pairs) == 100
            for index, pair in enumerate(pairs):
                expected = ["reference", "candidate"] if index % 2 == 0 else ["candidate", "reference"]
                assert pair["order"] == expected
                assert pair["reference_ms"] == graph["reference_ms"][index]
                assert pair["candidate_ms"] == graph["candidate_ms"][index]
            assert graph["correctness"] == "pass"
            assert graph["max_abs_diff"] == 0.0
            assert graph["input_mutation_max_output_change"] > 0.0
            assert not graph["passes_3pct_median_gate"]
            graph_speedups[str(m)].append(graph["speedup_summary"]["p50"])

        validation = load(f"candidate_validation_m{m}.json")
        assert validation["correctness"] == "pass"
        assert validation["base_matches_stock"]
        assert validation["interspersed_minus_one_matches_stock"]
        assert validation["nondefault_stream_matches_stock"]
        assert validation["unsupported_scale_falls_back_to_stock"]
        assert validation["candidate"]["library_sha256"] == EXPECTED_SHA256

    result = {
        "status": "PASS",
        "artifact_sha256": EXPECTED_SHA256,
        "physical_gpu": before["physical_gpu"],
        "gpu_uuid": before_query[1],
        "eager_paired_speedup_medians": eager_speedups,
        "graph_paired_speedup_medians": graph_speedups,
        "stock_fallback_active": True,
        "stock_fallback_source_check": "no custom operator namespace in tracked SGLang source",
    }
    output = ANALYSIS / "audit_result.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
