"""CPU-only contracts for the MoE W2 decode round-2 region-rescue analysis.

Round-2 asked whether a region-rescue / schedule identity can lift the graph
containing-region ratio to >= 1.03.  The answer came from two tools, and these
contracts pin the properties that make their answer trustworthy:

* `moe_w2_region_overlap_probe` must key on `demangledName` (CUPTI's
  `shortName` drops template arguments, so stock W13 and stock W2 -- one
  template at two compiled N/K -- collide) and must restrict its statistics to
  genuine back-to-back W13 -> act -> W2 replays (an nsys trace of a lane is
  dominated by warmup / correctness / edge-mask calls of the same kernels with
  near-empty masks, whose durations are an order of magnitude shorter).

* `summarize_moe_w2_r2_region_rescue` must take its bandwidth ceiling from a
  measurement *independent* of the candidate.  Round-1 derived the candidate's
  "achievable floor" from the candidate's own achieved bandwidth, which can
  only ever conclude "the kernel is bandwidth-bound" and can never be
  falsified.
"""

from __future__ import annotations

import ast
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
PROBE = HERE / "moe_w2_region_overlap_probe.py"
SUMMARIZER = HERE / "summarize_moe_w2_r2_region_rescue.py"
LANE_DRIVER = HERE / "run_moe_w2_r2_region_rescue_lanes.sh"

W13_NAME = (
    "void deep_gemm::sm100_fp8_fp4_gemm_1d1d_impl<(cute::UMMA::Major)0, "
    "(unsigned int)0, (unsigned int)4096, (unsigned int)6144, ...>(int *)"
)
W2_STOCK_NAME = (
    "void deep_gemm::sm100_fp8_fp4_gemm_1d1d_impl<(cute::UMMA::Major)0, "
    "(unsigned int)0, (unsigned int)6144, (unsigned int)2048, ...>(int *)"
)
W2_CAND_NAME = "infini_kernel_glm52_moe_w2_decode_bm16_auto"
ACT_NAME = (
    "void <unnamed>::silu_mul_quant_varlen_kernel<(bool)1>"
    "(<unnamed>::SiluMulQuantVarlenParams)"
)
# The short name both templated GEMMs collapse to in CUPTI.
SHARED_SHORT_NAME = "sm100_fp8_fp4_gemm_1d1d_impl"

US = 1000  # nanoseconds per microsecond


def _build_trace(path: Path, *, replays: int = 5, pollute: bool = True) -> None:
    """Synthesize an nsys-shaped sqlite with the region's real proportions."""
    conn = sqlite3.connect(path)
    conn.execute("create table StringIds (id integer primary key, value text)")
    conn.execute(
        "create table CUPTI_ACTIVITY_KIND_KERNEL ("
        " start integer, end integer, demangledName integer,"
        " shortName integer, mangledName integer,"
        " gridX integer, blockX integer, dynamicSharedMemory integer,"
        " staticSharedMemory integer, registersPerThread integer)"
    )
    strings = {
        1: W13_NAME,
        2: ACT_NAME,
        3: W2_CAND_NAME,
        4: W2_STOCK_NAME,
        5: SHARED_SHORT_NAME,
        6: "silu_mul_quant_varlen_kernel",
    }
    conn.executemany("insert into StringIds values (?,?)", strings.items())

    # demangled id -> (shortName id, grid, block, dyn_smem, static, regs)
    shape = {
        1: (5, 148, 256, 213804, 0, 36),
        2: (6, 8192, 256, 0, 144, 30),
        3: (3, 148, 256, 230188, 0, 43),
        4: (5, 148, 256, 213804, 0, 36),
    }
    rows = []
    t = 10_000_000

    def emit(name_id: int, dur_ns: int, gap_ns: int) -> None:
        nonlocal t
        t += gap_ns
        short, grid, block, dyn, stat, regs = shape[name_id]
        rows.append((t, t + dur_ns, name_id, short, short,
                     grid, block, dyn, stat, regs))
        t += dur_ns

    for i in range(replays):
        w2 = 3 if i % 2 == 0 else 4
        w2_dur = 67 * US if w2 == 3 else 73 * US
        emit(1, 133 * US, 5000 * US)          # W13
        emit(2, 7 * US, -288)                 # act, starts 0.288us early
        emit(w2, w2_dur, -192)                # W2, starts 0.192us early
        if pollute:
            # Warmup / correctness / edge-mask calls: same kernels, near-empty
            # masks, an order of magnitude shorter, and NOT back-to-back.
            for _ in range(6):
                emit(1, 5 * US, 900 * US)
                emit(3, 5 * US, 900 * US)
                emit(4, 5 * US, 900 * US)
    conn.executemany(
        "insert into CUPTI_ACTIVITY_KIND_KERNEL values (?,?,?,?,?,?,?,?,?,?)",
        rows,
    )
    conn.commit()
    conn.close()


def _run_probe(trace: Path, out: Path) -> dict:
    subprocess.run(
        [sys.executable, str(PROBE), str(trace), "--output", str(out)],
        check=True, capture_output=True,
    )
    return json.loads(out.read_text())


@pytest.fixture(scope="module")
def probe_report(tmp_path_factory) -> dict:
    d = tmp_path_factory.mktemp("w2r2")
    trace = d / "trace.sqlite"
    _build_trace(trace)
    return _run_probe(trace, d / "overlap.json")


def test_probe_separates_w13_from_stock_w2(probe_report):
    """shortName collapses both GEMMs; only demangledName tells them apart."""
    nodes = probe_report["nodes"]
    assert {"w13_stock", "w2_stock", "w2_candidate", "act_silu_mul_quant"} <= set(nodes)
    assert nodes["w13_stock"]["median_us"] == pytest.approx(133.0, abs=0.5)
    assert nodes["w2_stock"]["median_us"] == pytest.approx(73.0, abs=0.5)
    assert nodes["w2_candidate"]["median_us"] == pytest.approx(67.0, abs=0.5)


def test_probe_reads_demangled_name_not_short_name():
    source = PROBE.read_text()
    select = source.split("CUPTI_ACTIVITY_KIND_KERNEL")[0]
    assert "demangledName" in select, "probe must select demangledName"
    assert "shortName" not in select.split("select")[-1], (
        "selecting shortName would merge stock W13 and stock W2"
    )


def test_probe_excludes_non_region_calls(probe_report):
    """Warmup/correctness calls must not pollute the region medians."""
    assert probe_report["region_replays"] == 5
    # 30 polluting calls per replay exist in the trace; if they were counted the
    # W13 median would collapse from 133us toward 5us.
    assert probe_report["nodes"]["w13_stock"]["instances"] == 5
    assert probe_report["nodes"]["w13_stock"]["median_us"] > 100.0


def test_probe_reports_realized_pdl_overlap_and_producer_occupancy(probe_report):
    budget = probe_report["pdl_overlap_budget"]
    # PDL is genuinely on: W2 starts before its producer finishes.
    assert budget["realized_overlap_us"] == pytest.approx(0.192, abs=1e-3)
    # ...but almost the whole producer window stays unexploited.
    assert budget["unexploited_producer_window_us"] > 6.0
    # The mechanism that blocks it: the producer saturates every SM while a W2
    # CTA needs essentially a whole SM's shared memory.
    assert budget["producer_grid_ctas"] == 8192
    assert budget["w2_dynamic_smem_bytes"] == 230188
    assert budget["w2_grid_ctas"] == 148


def test_probe_bandwidth_is_computed_from_irreducible_weights(probe_report):
    w13 = probe_report["nodes"]["w13_stock"]
    assert w13["irreducible_weight_mb"] == pytest.approx(805.306368)
    # MB per microsecond is already TB per second (1e6 B / 1e-6 s = 1e12 B/s).
    assert w13["achieved_weight_tb_s"] == pytest.approx(
        805.306368 / w13["median_us"], rel=1e-6
    )
    # Sanity: the region's stock W13 must land in the same ~6 TB/s band the
    # W2 candidate reaches, which is what makes it a usable ceiling reference.
    assert 5.0 < w13["achieved_weight_tb_s"] < 7.0


def test_probe_refuses_a_trace_with_no_region_replays(tmp_path):
    trace = tmp_path / "empty.sqlite"
    _build_trace(trace, replays=0, pollute=False)
    proc = subprocess.run(
        [sys.executable, str(PROBE), str(trace)], capture_output=True, text=True
    )
    assert proc.returncode != 0
    assert "region" in (proc.stderr + proc.stdout).lower()


def test_summarizer_ceiling_is_independent_of_the_candidate():
    """The anti-circularity contract that round-1's roofline argument lacked."""
    tree = ast.parse(SUMMARIZER.read_text())
    rates = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(getattr(t, "id", "") == "ceiling_rates" for t in node.targets)
    )
    keys = {k.value for k in rates.value.keys if isinstance(k, ast.Constant)}
    assert "w13_stock_same_region" in keys, (
        "the ceiling must include a rate measured independently of the candidate"
    )
    assert len(keys) >= 2


def test_summarizer_irreducible_bytes_match_the_frozen_abi():
    ns: dict = {}
    exec(  # noqa: S102 - reading module constants without importing torch
        "\n".join(
            line for line in SUMMARIZER.read_text().splitlines()
            if line.startswith(("WEIGHT_MB", "B_SCALE_MB", "A_MB",
                                "OUTPUT_FLOOR_MB", "IRREDUCIBLE_MB"))
        ),
        ns,
    )
    # E32 x N6144 x K2048 FP8 weights, read exactly once.
    assert ns["WEIGHT_MB"] == pytest.approx(32 * 6144 * 2048 / 1e6)
    # packed int32 UE8M0 [32, 6144, 4].
    assert ns["B_SCALE_MB"] == pytest.approx(32 * 6144 * 4 * 4 / 1e6)
    # 128 valid rows x N6144 BF16 at expected-M 4.
    assert ns["OUTPUT_FLOOR_MB"] == pytest.approx(128 * 6144 * 2 / 1e6)
    assert ns["IRREDUCIBLE_MB"] > ns["WEIGHT_MB"]


def _fake_lane(path: Path, workload: str, expected_m: int, ratios: list[float]) -> None:
    """Minimal schema-v2 result carrying the four gate estimators."""
    series = []
    for i, ratio in enumerate(ratios):
        series.append({
            "series_index": i,
            "start_order": "AB" if i % 2 == 0 else "BA",
            "performance_estimates": {
                "pair_count": 50,
                "pooled_speedup": ratio + 0.004,
                "order_balanced_speedup": ratio + 0.003,
                "ab_median_speedup": ratio,
                "ba_median_speedup": ratio + 0.006,
            },
            "reference": {"median_ms": 0.2137},
            "candidate": {"median_ms": 0.2074},
        })
    path.write_text(json.dumps({
        "workload": {"name": workload, "params": {"expected_m": expected_m}},
        "self_audit": {"execution_mode": "cuda_graph", "valid": True},
        "series": series,
    }))


def test_summarizer_bandwidths_land_in_a_physical_band(tmp_path):
    """End-to-end guard against MB/us <-> TB/s conversion slips.

    A 1e6 unit slip still produces a plausible-looking JSON, so assert the
    rates land in a band a B200 can actually reach.
    """
    trace = tmp_path / "trace.sqlite"
    _build_trace(trace)
    overlap = tmp_path / "overlap.json"
    _run_probe(trace, overlap)

    results = tmp_path / "results"
    results.mkdir()
    _fake_lane(results / "graph_leaf_em4.json",
               "moe_w2_hotspot_decode_em4", 4, [1.09, 1.09, 1.09])
    _fake_lane(results / "graph_region_em4.json",
               "moe_w2_hotspot_region_decode_em4", 4, [1.030, 1.026, 1.028])

    out = tmp_path / "summary.json"
    subprocess.run(
        [sys.executable, str(SUMMARIZER),
         "--results-dir", str(results), "--overlap", str(overlap),
         "--output", str(out)],
        check=True, capture_output=True,
    )
    summary = json.loads(out.read_text())

    for name, rate in summary["bandwidth_ceiling_tb_s"].items():
        assert 1.0 < rate < 10.0, f"{name}={rate} is not a physical B200 rate"
    assert 1.0 < summary["ceiling_used_tb_s"] < 10.0
    # The W2 floor must be a sane fraction of the measured 67 us, not 1e6x off.
    assert 30.0 < summary["w2_floor_us"] < 80.0
    assert summary["w2_headroom_us"] < 5.0

    # Leaf clears, region does not -- the round-2 outcome.
    assert summary["graph_leaf_gate_passes"] is True
    assert summary["graph_region_gate_passes"] is False
    assert summary["identities_built"] == 0
    assert summary["disposition"] == "no-replacement"

    # And the region still fails after being handed its full remaining headroom.
    ceiling = summary["region_gate_at_physical_ceiling"]
    assert ceiling and all(not row["passes_at_physical_ceiling"] for row in ceiling)


def test_lane_driver_keeps_one_lease_and_pins_graph_only_diagnostic():
    source = LANE_DRIVER.read_text()
    # All eight lanes in one lease: the four B200s on this host are not
    # interchangeable, so a leaf lane and its region lane must share a GPU.
    assert source.count("runner.py") == 1
    assert "for expected_m in 4 5 8 9" in source
    assert "SGLANG_GLM52_W2_GRAPH_ONLY=0" in source
    assert "--execution-mode cuda_graph" in source
    assert "--series 3 --repeat 50" in source
