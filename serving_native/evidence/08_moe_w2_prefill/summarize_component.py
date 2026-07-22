#!/usr/bin/env python3
"""Validate the locked paired W2 JSON files and render their table rows."""

from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROWS = (
    ("identity pair 1", HERE / "baselines/identity_pair_1.json", False),
    ("identity pair 2", HERE / "baselines/identity_pair_2.json", False),
    ("identity pair 3", HERE / "baselines/identity_pair_3.json", False),
    (
        "PSUM, expected M 1024, no output-gap zeroing",
        HERE / "experiments/moe_w2_contig_psum_probe.json",
        True,
    ),
    (
        "PSUM, no expected-M hint",
        HERE / "experiments/moe_w2_contig_psum_expected_none_probe.json",
        True,
    ),
    (
        "PSUM, expected M 1024, zero output gaps",
        HERE / "experiments/moe_w2_contig_psum_zero_padding_probe.json",
        True,
    ),
    (
        "PSUM, compiled_dims=mnk diagnostic",
        HERE / "experiments/moe_w2_contig_psum_mnk_probe.json",
        True,
    ),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= max(1e-12, abs(expected) * 1e-12)


def load_and_validate(path: Path, require_active_preflight: bool) -> dict:
    data = json.loads(path.read_text())
    assert data["schema_version"] == 1
    assert data["workload"]["name"] == "moe_w2_grouped_prefill_m4096"
    assert data["workload"]["family"] == "moe_grouped_contig"
    assert data["workload"]["world_size"] == 1
    assert data["workload"]["params"]["capture_status"].endswith("not_live")
    assert data["correctness"]["status"] == "passed"
    assert data["correctness"]["checked_before_timing"] is True
    assert data["execution_mode"] == "eager_cuda_event"
    assert data["environment"]["gpu_name"] == "NVIDIA B200"
    assert data["environment"]["compute_capability"] == [10, 0]
    assert data["environment"]["multiprocessor_count"] == 148
    config = data["runtime_config"]["deep_gemm"]
    assert config == {
        "mk_alignment": 128,
        "num_sms": 148,
        "pdl": True,
        "supports_psum_layout": True,
        "tc_util": 100.0,
    }

    reference = data["reference"]
    candidate = data["candidate"]
    assert len(reference["samples_ms"]) == len(candidate["samples_ms"]) == 10
    ratios = [
        ref_ms / cand_ms
        for ref_ms, cand_ms in zip(
            reference["samples_ms"], candidate["samples_ms"]
        )
    ]
    assert all(close(a, b) for a, b in zip(ratios, candidate["paired_speedups"]))
    assert close(statistics.median(ratios), candidate["speedup"])
    assert candidate["passes_3pct_median_gate"] == (candidate["speedup"] >= 1.03)

    candidate_path = Path(candidate["path"])
    assert candidate_path.is_file()
    assert candidate["sha256"] == sha256(candidate_path)
    for source_path, expected_sha in candidate["source_sha256"].items():
        assert sha256(Path(source_path)) == expected_sha

    if require_active_preflight:
        assert candidate["preflight"]["active"] is True
        assert candidate["preflight"]["fallback"] is False
        assert candidate["preflight"]["mk_alignment"] == 128
        assert candidate["preflight"]["layout_elements"] == 32
    else:
        assert candidate["preflight"] is None
    return data


def main() -> int:
    rendered = []
    for label, path, require_active in ROWS:
        data = load_and_validate(path, require_active)
        reference = data["reference"]
        candidate = data["candidate"]
        decision = (
            "component gate passed; production gate still blocked"
            if candidate["passes_3pct_median_gate"]
            else "reject: below 3% component gate"
        )
        rendered.append(
            "| {label} | [{name}]({link}) | yes | {ref:.6f} ms | "
            "{cand:.6f} ms | {speedup:.6f}x | {p10:.6f}x–{p90:.6f}x | "
            "{gate} | {decision} |".format(
                label=label,
                name=path.name,
                link=path.relative_to(HERE).as_posix(),
                ref=reference["median_ms"],
                cand=candidate["median_ms"],
                speedup=candidate["speedup"],
                p10=candidate["paired_p10_speedup"],
                p90=candidate["paired_p90_speedup"],
                gate="yes" if candidate["passes_3pct_median_gate"] else "no",
                decision=decision,
            )
        )
    print("\n".join(rendered))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
