#!/usr/bin/env python3
"""Build a fail-closed stock-vs-BM16 production-W2 profile comparison.

This is an offline reader.  It imports existing NCU reports, reads existing
Nsys SQLite-derived CSVs, and inspects cached code objects; it never launches
CUDA work.  Profiled one-shot latency is diagnostic only.  The canonical
paired campaign remains the source of performance claims.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EVIDENCE = ROOT / "evidence" / "glm52_prod_07_moe_w2_decode_kernel"
if str(EVIDENCE) not in sys.path:
    sys.path.insert(0, str(EVIDENCE))
import summarize_paired as campaign  # noqa: E402
import validate_profile_evidence as validator  # noqa: E402


STOCK_ALIGNMENT = 128
CANDIDATE_ALIGNMENT = 16
TARGET_KERNEL = validator.TARGET_KERNEL
BUCKETS = validator.BUCKETS
BUCKET_TAGS = {
    "m16": "m16",
    "m32": "m32",
    "m16_current_source_m5": "m16_source_m5",
    "m32_current_source_m9": "m32_source_m9",
}
PM_METRICS = (
    "pmsampling:smsp__warps_issue_stalled_long_scoreboard.avg",
    "pmsampling:smsp__warps_issue_stalled_short_scoreboard.avg",
    "pmsampling:smsp__warps_issue_stalled_wait.avg",
    "pmsampling:smsp__warps_issue_stalled_barrier.avg",
)
PTX_CATEGORIES = {
    "tcgen05_mma": ("prefix", ("tcgen05.mma",)),
    "tcgen05_tmem_load": ("prefix", ("tcgen05.ld",)),
    "tcgen05_tmem_copy": ("prefix", ("tcgen05.cp",)),
    "tcgen05_alloc_dealloc": ("prefix", ("tcgen05.alloc", "tcgen05.dealloc")),
    "tcgen05_fence_commit_wait": (
        "prefix",
        ("tcgen05.fence", "tcgen05.commit", "tcgen05.wait"),
    ),
    "tma_global_to_shared": ("contains", ("cp.async.bulk.tensor", ".shared::cluster.global")),
    "tma_shared_to_global": ("contains", ("cp.async.bulk.tensor", ".global.shared::cta")),
    "async_wait_commit": ("prefix", ("cp.async.bulk.wait", "cp.async.bulk.commit")),
    "mbarrier_all": ("prefix", ("mbarrier",)),
    "mbarrier_init": ("prefix", ("mbarrier.init",)),
    "mbarrier_wait": ("prefix", ("mbarrier.try_wait",)),
    "global_load": ("prefix", ("ld.global",)),
    "global_store": ("prefix", ("st.global",)),
    "shared_load": ("prefix", ("ld.shared",)),
    "shared_store_or_stmatrix": ("prefix", ("st.shared", "stmatrix")),
    "barrier": ("prefix", ("bar.", "barrier.")),
    "shuffle_elect": ("prefix", ("shfl.", "elect.")),
    "branch": ("prefix", ("bra",)),
}
SASS_CATEGORIES = {
    "tensor_mma_utcqmma": ("UTCQMMA",),
    "tmem_load_ldtm": ("LDTM",),
    "tma_load_utmaldg": ("UTMALDG",),
    "tma_store_utmastg": ("UTMASTG",),
    "tma_control_utmac": ("UTMAC",),
    "global_load": ("LDG",),
    "global_store": ("STG",),
    "local_load": ("LDL",),
    "local_store": ("STL",),
    "shared_load": ("LDS",),
    "shared_store_sts_stsm": ("STS", "STSM"),
    "epilogue_convert_f2fp": ("F2FP",),
    "sync_barrier": ("BAR", "SYNCS", "DEPBAR", "MEMBAR", "WARPSYNC"),
    "branch_control": ("BRA", "BRX", "BSSY", "BSYNC"),
    "integer_address": (
        "IMAD",
        "IADD",
        "UIADD",
        "VIADD",
        "LEA",
        "ULEA",
        "SHF",
        "USHF",
        "LOP3",
        "ULOP3",
    ),
}


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    expect(path.is_file() and not path.is_symlink(), f"missing or linked JSON: {path}")
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"invalid JSON: {path}") from exc


def require_child(path: Path, parent: Path, *, directory: bool = False) -> Path:
    resolved_parent = parent.resolve(strict=True)
    resolved = path.resolve(strict=True)
    expect(resolved.parent == resolved_parent, f"path escaped expected parent: {path}")
    expect(not path.is_symlink(), f"linked path rejected: {path}")
    expect(resolved.is_dir() if directory else resolved.is_file(), f"wrong path type: {path}")
    if not directory:
        expect(resolved.stat().st_size > 0, f"empty artifact: {path}")
    return resolved


def atomic_write(path: Path, text: str) -> None:
    expect(path.parent.resolve() == HERE.resolve(), f"comparison output escaped analysis dir: {path}")
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(text)
    os.replace(temporary, path)


def numeric(value: Any, where: str) -> int | float:
    expect(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value)),
        f"{where}: expected finite numeric value; got {value!r}",
    )
    return value


def delta(stock: int | float, candidate_value: int | float) -> dict[str, Any]:
    difference = candidate_value - stock
    return {
        "stock": stock,
        "candidate": candidate_value,
        "candidate_minus_stock": difference,
        "candidate_minus_stock_percent": None if stock == 0 else 100.0 * difference / stock,
    }


def optional_delta(stock: Any, candidate_value: Any) -> dict[str, Any]:
    if (
        isinstance(stock, (int, float))
        and not isinstance(stock, bool)
        and isinstance(candidate_value, (int, float))
        and not isinstance(candidate_value, bool)
    ):
        return delta(stock, candidate_value)
    return {
        "stock": stock,
        "candidate": candidate_value,
        "candidate_minus_stock": None,
        "candidate_minus_stock_percent": None,
    }


def metric_value(action: Any, name: str, where: str) -> int | float:
    metric = action.metric_by_name(name)
    expect(metric is not None, f"{where}: missing metric {name}")
    return numeric(metric.value(), f"{where}:{name}")


def metric_instance_value(metric: Any, index: int) -> int | float:
    kind = metric.kind()
    if kind == metric.ValueKind_UINT64:
        return metric.as_uint64(index)
    if kind in (metric.ValueKind_DOUBLE, metric.ValueKind_FLOAT):
        return metric.as_double(index)
    raise RuntimeError(f"unexpected PM metric value kind: {kind}")


def timeline_stats(action: Any, name: str, where: str) -> dict[str, Any]:
    metric = action.metric_by_name(name)
    expect(metric is not None, f"{where}: missing PM metric {name}")
    count = metric.num_instances()
    if count == 0:
        return {
            "available": False,
            "instances": 0,
            "active_instances": None,
            "leading_zero_instances": None,
            "trailing_zero_instances": None,
            "active_mean": None,
            "active_median": None,
            "active_p90": None,
            "active_max": None,
        }
    values = [float(metric_instance_value(metric, index)) for index in range(count)]
    expect(all(math.isfinite(value) and value >= 0 for value in values), f"{where}: invalid PM series {name}")
    leading = 0
    for value in values:
        if value != 0:
            break
        leading += 1
    trailing = 0
    for value in reversed(values):
        if value != 0:
            break
        trailing += 1
    active = values[leading : len(values) - trailing if trailing else len(values)]
    expect(active and any(value > 0 for value in active), f"{where}: PM series is all zero: {name}")
    ordered = sorted(active)
    return {
        "available": True,
        "instances": len(values),
        "active_instances": len(active),
        "leading_zero_instances": leading,
        "trailing_zero_instances": trailing,
        "active_mean": statistics.fmean(active),
        "active_median": statistics.median(active),
        "active_p90": ordered[min(len(ordered) - 1, int(0.90 * len(ordered)))],
        "active_max": max(active),
    }


def source_hotspots(action: Any, where: str) -> list[dict[str, Any]]:
    totals: dict[tuple[str, int], Counter[str]] = defaultdict(Counter)
    names = sorted(
        name
        for name in action.metric_names()
        if name.startswith("smsp__pcsamp_warps_issue_stalled_")
    )
    expect(names, f"{where}: no source stall metrics")
    for name in names:
        metric = action.metric_by_name(name)
        if metric is None or metric.num_instances() == 0 or not metric.has_correlation_ids():
            continue
        correlations = metric.correlation_ids()
        reason = name.removeprefix("smsp__pcsamp_warps_issue_stalled_")
        for index in range(metric.num_instances()):
            count = int(metric_instance_value(metric, index))
            if count <= 0:
                continue
            source = action.source_info(correlations.as_uint64(index))
            if source is None or not source.file_name() or int(source.line()) <= 0:
                key = ("?", 0)
            else:
                key = (Path(source.file_name()).name, int(source.line()))
            totals[key][reason] += count
    expect(totals, f"{where}: source counters produced no hotspot rows")
    rows = []
    for (file_name, line), reasons in totals.items():
        rows.append(
            {
                "file": file_name,
                "line": line,
                "total_samples": sum(reasons.values()),
                "reasons": dict(sorted(reasons.items())),
            }
        )
    return sorted(rows, key=lambda row: (-row["total_samples"], row["file"], row["line"]))[:10]


def collect_ncu(report_dir: Path, bucket: str, ncu_report: Any) -> dict[str, Any]:
    full_path = require_child(report_dir / f"full_{bucket}.ncu-rep", report_dir)
    source_path = require_child(report_dir / f"source_{bucket}.ncu-rep", report_dir)
    full, _ = validator.one_target_action(ncu_report, full_path)
    source, _ = validator.one_target_action(ncu_report, source_path)
    where = str(full_path.relative_to(ROOT))
    dimensions: dict[str, Any] = {}
    for dimension, names in validator.REQUIRED_FULL_METRICS.items():
        dimensions[dimension] = {
            "metrics": {name: metric_value(full, name, where) for name in names}
        }

    scheduler = dimensions["scheduler_stalls"]["metrics"]
    sample_count = scheduler["smsp__pcsamp_sample_count"]
    expect(sample_count > 0, f"{where}: PC sample count is zero")
    scheduler.update(
        {
            "derived__pcsamp_long_scoreboard_percent": 100.0
            * scheduler["smsp__pcsamp_warps_issue_stalled_long_scoreboard"]
            / sample_count,
            "derived__pcsamp_barrier_percent": 100.0
            * scheduler["smsp__pcsamp_warps_issue_stalled_barrier"]
            / sample_count,
            "derived__pcsamp_selected_percent": 100.0
            * scheduler["smsp__pcsamp_warps_issue_stalled_selected"]
            / sample_count,
        }
    )
    balance = dimensions["block_balance"]["metrics"]
    active_average = balance["sm__cycles_active.avg"]
    expect(active_average > 0, f"{where}: average active cycles is zero")
    balance.update(
        {
            "derived__max_percent_above_average": 100.0
            * (balance["sm__cycles_active.max"] / active_average - 1.0),
            "derived__min_percent_below_average": 100.0
            * (1.0 - balance["sm__cycles_active.min"] / active_average),
        }
    )
    memory = dimensions["memory_access"]["metrics"]
    requests = memory["l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum"]
    expect(requests > 0, f"{where}: global load request count is zero")
    memory["derived__global_load_sectors_per_request"] = (
        memory["l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"] / requests
    )
    dimensions["pm_timeline"]["series"] = {
        name: timeline_stats(full, name, where) for name in PM_METRICS
    }
    expect(
        any(value["available"] for value in dimensions["pm_timeline"]["series"].values()),
        f"{where}: no PM time-series metric has instances",
    )
    return {
        "profiled_one_shot_duration_ns": metric_value(full, "gpu__time_duration.sum", where),
        "dimensions": dimensions,
        "source_stall_hotspots": source_hotspots(source, str(source_path.relative_to(ROOT))),
        "reports": {
            "full": str(full_path.relative_to(ROOT)),
            "full_sha256": sha256(full_path),
            "source": str(source_path.relative_to(ROOT)),
            "source_sha256": sha256(source_path),
        },
    }


def compare_ncu(stock: dict[str, Any], candidate_data: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "latency_interpretation": (
            "Diagnostic single profiled launches; instrumentation perturbs execution. "
            "Use canonical_paired for performance claims."
        ),
        "profiled_one_shot_duration_ns": delta(
            stock["profiled_one_shot_duration_ns"],
            candidate_data["profiled_one_shot_duration_ns"],
        ),
        "dimensions": {},
        "source_stall_hotspots": {
            "stock": stock["source_stall_hotspots"],
            "candidate": candidate_data["source_stall_hotspots"],
        },
        "reports": {"stock": stock["reports"], "candidate": candidate_data["reports"]},
    }
    expect(stock["dimensions"].keys() == candidate_data["dimensions"].keys(), "NCU dimension mismatch")
    for dimension in stock["dimensions"]:
        stock_metrics = stock["dimensions"][dimension]["metrics"]
        candidate_metrics = candidate_data["dimensions"][dimension]["metrics"]
        expect(stock_metrics.keys() == candidate_metrics.keys(), f"{dimension}: metric mismatch")
        comparison: dict[str, Any] = {
            "metrics": {
                name: delta(stock_metrics[name], candidate_metrics[name])
                for name in stock_metrics
            }
        }
        if dimension == "pm_timeline":
            stock_series = stock["dimensions"][dimension]["series"]
            candidate_series = candidate_data["dimensions"][dimension]["series"]
            expect(stock_series.keys() == candidate_series.keys(), "PM series metric mismatch")
            comparison["series"] = {
                name: {
                    field: optional_delta(stock_series[name][field], candidate_series[name][field])
                    for field in stock_series[name]
                }
                for name in stock_series
            }
        result["dimensions"][dimension] = comparison
    return result


def parse_ptx(path: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    for line in path.read_text(errors="strict").splitlines():
        source = line.split("//", 1)[0].strip()
        if not source or source[0] in ".$}{" or source.endswith(":"):
            continue
        if source.startswith("@"):
            pieces = source.split(None, 1)
            if len(pieces) != 2:
                continue
            source = pieces[1]
        match = re.match(r"([A-Za-z][A-Za-z0-9_.:]*)", source)
        if match is None:
            continue
        opcode = match.group(1)
        remainder = source[match.end() :]
        if not remainder or remainder[0] not in " \t{":
            continue
        if remainder.lstrip().startswith("="):
            continue
        counts[opcode] += 1
    expect(counts, f"no PTX instructions parsed: {path}")
    return counts


def parse_sass(path: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    pattern = re.compile(
        r"^\s*/\*[0-9a-fA-F]+\*/\s+(?:@[!A-Za-z0-9_.]+\s+)?([A-Z][A-Z0-9_.]*)\b"
    )
    for line in path.read_text(errors="strict").splitlines():
        match = pattern.match(line)
        if match is not None:
            counts[match.group(1)] += 1
    expect(counts, f"no SASS instructions parsed: {path}")
    return counts


def count_codegen_categories(
    counts: Counter[str], categories: dict[str, Any], *, ptx: bool
) -> dict[str, int]:
    output = {"instructions_total": sum(counts.values())}
    for category, rule in categories.items():
        if ptx:
            mode, patterns = rule
            if mode == "prefix":
                output[category] = sum(
                    value for opcode, value in counts.items() if opcode.startswith(patterns)
                )
            else:
                output[category] = sum(
                    value
                    for opcode, value in counts.items()
                    if all(pattern in opcode for pattern in patterns)
                )
        else:
            output[category] = sum(
                value for opcode, value in counts.items() if opcode.startswith(rule)
            )
    return output


def parse_config(signature: str, alignment: int, where: str) -> dict[str, int]:
    fields = (
        "block_m",
        "block_n",
        "block_k",
        "load_block_m",
        "store_block_m",
        "smem_size",
        "num_stages",
        "num_sms",
        "num_threads",
        "num_tma_threads",
        "num_math_threads",
        "num_non_epilogue_threads",
        "num_epilogue_threads",
        "num_waves",
        "last_wave_util",
    )
    parsed: dict[str, int] = {}
    for field in fields:
        matches = re.findall(rf"\b{re.escape(field)}=(\d+)\b", signature)
        expect(len(set(matches)) == 1 and matches, f"{where}: config field {field} is missing or ambiguous")
        parsed[field] = int(matches[0])
    expect(parsed["block_m"] == alignment, f"{where}: selected block_m is not alignment {alignment}")
    expect(parsed["num_sms"] == 148, f"{where}: selected config is not the 148-SM lane")
    return parsed


def cuobjdump_resources(cubin: Path) -> tuple[dict[str, int], str]:
    executable = Path("/usr/local/cuda/bin/cuobjdump")
    expect(executable.is_file(), f"cuobjdump missing: {executable}")
    process = subprocess.run(
        [str(executable), "--dump-resource-usage", str(cubin)],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "LC_ALL": "C"},
    )
    blocks = re.findall(
        rf"Function ([^\n]*{re.escape(TARGET_KERNEL)}[^\n]*):\n\s+"
        r"REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+) "
        r"CONSTANT\[2\]:(\d+) CONSTANT\[0\]:(\d+) TEXTURE:(\d+) SURFACE:(\d+) SAMPLER:(\d+)",
        process.stdout,
    )
    expect(len(blocks) == 1, f"{cubin}: expected one target cuobjdump resource block; got {len(blocks)}")
    symbol, *numbers = blocks[0]
    names = (
        "registers",
        "stack_bytes",
        "static_shared_bytes",
        "local_bytes",
        "constant_2_bytes",
        "constant_0_bytes",
        "textures",
        "surfaces",
        "samplers",
    )
    return dict(zip(names, (int(number) for number in numbers), strict=True)), symbol


def ptxas_resources(run_dir: Path, alignment: int, symbol: str) -> dict[str, Any]:
    logs = sorted((run_dir / "reports").glob(f"config_*_alignment{alignment}.*.log"))
    expect(len(logs) == len(BUCKETS), f"{run_dir}: expected four canonical config logs; got {len(logs)}")
    observations: list[tuple[dict[str, int], Path]] = []
    marker = f"Compiling entry function '{symbol}'"
    for log in logs:
        text = log.read_text(errors="replace")
        start = text.find(marker)
        if start < 0:
            continue
        end = text.find("ptxas info    : Compile time", start)
        expect(end >= 0, f"{log}: target ptxas block is truncated")
        block = text[start:end]
        properties = re.search(
            r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",
            block,
        )
        usage = re.search(r"Used (\d+) registers, used (\d+) barriers", block)
        expect(properties is not None and usage is not None, f"{log}: target ptxas resources missing")
        observations.append(
            (
                {
                    "stack_frame_bytes": int(properties.group(1)),
                    "spill_store_bytes": int(properties.group(2)),
                    "spill_load_bytes": int(properties.group(3)),
                    "registers": int(usage.group(1)),
                    "barriers": int(usage.group(2)),
                },
                log,
            )
        )
    expect(observations, f"{run_dir}: no ptxas resource block for selected target")
    unique = {tuple(sorted(resources.items())) for resources, _ in observations}
    expect(len(unique) == 1, f"{run_dir}: inconsistent target ptxas resources")
    resources = observations[0][0]
    return {
        **resources,
        "evidence_logs": [
            {
                "path": str(log.relative_to(ROOT)),
                "sha256": sha256(log),
            }
            for _, log in observations
        ],
    }


def selected_jit(run_dir: Path, alignment: int) -> dict[str, Any]:
    inventory_path = require_child(run_dir / "analysis" / "jit_inventory.json", run_dir / "analysis")
    inventory = load_json(inventory_path)
    expect(inventory.get("schema_version") == 2, f"{inventory_path}: wrong inventory schema")
    expect(inventory.get("expected_alignment") == alignment, f"{inventory_path}: alignment mismatch")
    candidate_keys = inventory.get("candidate_cache_keys")
    expect(isinstance(candidate_keys, list) and len(candidate_keys) == 1, f"{inventory_path}: ambiguous candidate keys")
    selected = [kernel for kernel in inventory.get("kernels", []) if kernel.get("cache_key") == candidate_keys[0]]
    expect(len(selected) == 1, f"{inventory_path}: selected cache key missing or duplicated")
    kernel = selected[0]
    config = kernel.get("config", {})
    expect(config.get("gemm_type") == "GemmType::MGroupedMasked", f"{inventory_path}: wrong GEMM type")
    expect(int(config.get("block_m", -1)) == alignment, f"{inventory_path}: wrong selected block_m")
    cache_root = (run_dir / "cache" / "cache").resolve(strict=True)
    raw_kernel_dir = Path(kernel["directory"])
    kernel_dir = (raw_kernel_dir if raw_kernel_dir.is_absolute() else ROOT / raw_kernel_dir).resolve(strict=True)
    expect(kernel_dir.parent == cache_root and not kernel_dir.is_symlink(), f"{inventory_path}: cache directory escaped")
    expected_artifacts = {"kernel.cu", "kernel.cubin", "kernel.ptx", "kernel.sass"}
    expect(set(kernel.get("artifacts", {})) == expected_artifacts, f"{inventory_path}: artifact set drifted")
    artifacts: dict[str, Any] = {}
    for name in sorted(expected_artifacts):
        path = require_child(kernel_dir / name, kernel_dir)
        recorded = kernel["artifacts"][name]
        expect(path.stat().st_size == recorded["bytes"], f"{path}: byte count drifted")
        digest = sha256(path)
        expect(digest == recorded["sha256"], f"{path}: SHA256 drifted")
        artifacts[name] = {
            "path": str(path.relative_to(ROOT)),
            "bytes": path.stat().st_size,
            "sha256": digest,
        }

    cubin = ROOT / artifacts["kernel.cubin"]["path"]
    cuobjdump, symbol = cuobjdump_resources(cubin)
    ptxas = ptxas_resources(run_dir, alignment, symbol)
    expect(cuobjdump["registers"] == ptxas["registers"], f"{cubin}: ptxas/cuobjdump register mismatch")
    expect(cuobjdump["stack_bytes"] == ptxas["stack_frame_bytes"], f"{cubin}: stack resource mismatch")
    expect(cuobjdump["local_bytes"] == 0, f"{cubin}: local memory introduced")
    expect(ptxas["spill_store_bytes"] == ptxas["spill_load_bytes"] == 0, f"{cubin}: ptxas spills introduced")
    ptx_counts = count_codegen_categories(parse_ptx(ROOT / artifacts["kernel.ptx"]["path"]), PTX_CATEGORIES, ptx=True)
    sass_counts = count_codegen_categories(parse_sass(ROOT / artifacts["kernel.sass"]["path"]), SASS_CATEGORIES, ptx=False)
    return {
        "inventory": str(inventory_path.relative_to(ROOT)),
        "inventory_sha256": sha256(inventory_path),
        "cache_key": kernel["cache_key"],
        "config": config,
        "artifacts": artifacts,
        "resources": {"cuobjdump": cuobjdump, "ptxas": ptxas},
        "instruction_counts": {"ptx": ptx_counts, "sass": sass_counts},
    }


def compare_codegen(stock: dict[str, Any], candidate_data: dict[str, Any]) -> dict[str, Any]:
    comparisons: dict[str, Any] = {}
    for language in ("ptx", "sass"):
        stock_counts = stock["instruction_counts"][language]
        candidate_counts = candidate_data["instruction_counts"][language]
        expect(stock_counts.keys() == candidate_counts.keys(), f"{language}: instruction category mismatch")
        comparisons[language] = {
            name: delta(stock_counts[name], candidate_counts[name]) for name in stock_counts
        }
    return {
        "stock": stock,
        "candidate": candidate_data,
        "instruction_count_deltas": comparisons,
    }


def verify_validated_summary(
    run_dir: Path, attempt: str, alignment: int, campaign_id: str
) -> tuple[Path, Path, dict[str, Any]]:
    pattern = re.compile(rf"profile_{re.escape(campaign_id)}_\d{{8}}T\d{{6}}Z_\d+_\d+")
    expect(Path(attempt).name == attempt and pattern.fullmatch(attempt), f"invalid attempt: {attempt}")
    report_root = require_child(run_dir / "reports", run_dir, directory=True)
    analysis_root = require_child(run_dir / "analysis", run_dir, directory=True)
    profiles_root = require_child(analysis_root / "profiles", analysis_root, directory=True)
    report_dir = require_child(report_root / attempt, report_root, directory=True)
    attempt_dir = require_child(profiles_root / attempt, profiles_root, directory=True)
    summary_path = require_child(attempt_dir / "validated_summary.json", attempt_dir)
    summary = load_json(summary_path)
    expect(summary.get("schema_version") == 2 and summary.get("validation") == "PASS", f"{summary_path}: not strict PASS")
    selection = summary.get("selection", {})
    expect(selection.get("alignment") == alignment, f"{summary_path}: wrong alignment")
    expect(selection.get("attempt") == attempt, f"{summary_path}: wrong attempt")
    expect(summary.get("campaign_id") == campaign_id, f"{summary_path}: campaign mismatch")
    expected_role = "stock" if alignment == STOCK_ALIGNMENT else "candidate"
    expect(selection.get("role") == expected_role, f"{summary_path}: wrong role")
    for group in ("artifact_sha256", "jit_cache_sha256"):
        hashes = summary.get(group)
        expect(isinstance(hashes, dict) and hashes, f"{summary_path}: missing {group}")
        for raw_path, expected_hash in hashes.items():
            path = Path(raw_path)
            if not path.is_absolute():
                path = ROOT / path
            resolved = path.resolve(strict=True)
            expect(
                resolved.is_relative_to(ROOT) or resolved == (EVIDENCE / "alignment_campaign_manifest.json").resolve(),
                f"{summary_path}: hashed artifact escaped repository: {path}",
            )
            expect(resolved.is_file() and not path.is_symlink(), f"{summary_path}: unsafe hashed artifact {path}")
            expect(sha256(resolved) == expected_hash, f"{summary_path}: hashed artifact drifted: {path}")
    return report_dir, attempt_dir, summary


def dtype_bytes(dtype: str) -> int:
    sizes = {"torch.float8_e4m3fn": 1, "torch.bfloat16": 2, "torch.int32": 4}
    expect(dtype in sizes, f"unsupported tensor dtype in captured ABI: {dtype}")
    return sizes[dtype]


def tensor_bytes(tensor: dict[str, Any]) -> int:
    shape = tensor.get("shape")
    expect(isinstance(shape, list) and shape and all(isinstance(dim, int) and dim > 0 for dim in shape), "invalid tensor shape")
    elements = math.prod(shape)
    return elements * dtype_bytes(tensor.get("dtype"))


def mask_tile_model(metadata: dict[str, Any], config: dict[str, int]) -> dict[str, Any]:
    masks = metadata.get("masked_m")
    expect(isinstance(masks, list) and len(masks) == 32, "captured masked_m must have 32 experts")
    expect(all(isinstance(value, int) and value > 0 for value in masks), "captured masked_m values must be positive integers")
    block_m = config["block_m"]
    block_n = config["block_n"]
    n = int(metadata["params"]["n"])
    num_sms = config["num_sms"]
    m_tiles = sum((value + block_m - 1) // block_m for value in masks)
    n_tiles = (n + block_n - 1) // block_n
    logical_tiles = m_tiles * n_tiles
    logical_waves = (logical_tiles + num_sms - 1) // num_sms
    logical_last_wave = logical_tiles - (logical_waves - 1) * num_sms
    expect(logical_waves == config["num_waves"], "derived logical wave count disagrees with selected config")
    expect(logical_last_wave == config["last_wave_util"], "derived final logical wave disagrees with selected config")
    scheduled_rows = sum(((value + block_m - 1) // block_m) * block_m for value in masks)
    useful_rows = sum(masks)
    output_element_bytes = dtype_bytes(metadata["tensor_abi"]["out"]["dtype"])
    return {
        "masked_m": masks,
        "experts": len(masks),
        "useful_rows": useful_rows,
        "maximum_masked_m": max(masks),
        "block_m": block_m,
        "scheduled_rows": scheduled_rows,
        "padding_rows": scheduled_rows - useful_rows,
        "useful_row_fraction": useful_rows / scheduled_rows,
        "n_tiles_per_m_tile": n_tiles,
        "logical_tiles": logical_tiles,
        "logical_scheduler_waves": logical_waves,
        "logical_last_wave_ctas": logical_last_wave,
        "logical_last_wave_fraction": logical_last_wave / num_sms,
        "useful_output_bytes": useful_rows * n * output_element_bytes,
        "scheduled_output_bytes": scheduled_rows * n * output_element_bytes,
        "captured_weight_fp8_bytes": tensor_bytes(metadata["tensor_abi"]["weight_fp8"]),
        "captured_weight_scale_bytes": tensor_bytes(metadata["tensor_abi"]["weight_scale"]),
    }


def collect_attempt_inputs(
    report_dir: Path,
    attempt_dir: Path,
    alignment: int,
    manifest: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    metadata_by_workload: dict[str, Any] = {}
    signatures: set[str] = set()
    for bucket, workload in BUCKETS.items():
        metadata_path = require_child(attempt_dir / f"ncu_full_metadata_{bucket}.json", attempt_dir)
        metadata = campaign.validate_config_metadata(
            metadata_path,
            manifest,
            workload=workload,
            alignment=alignment,
            num_sms=None,
        )
        log = require_child(report_dir / f"full_{bucket}.log", report_dir)
        expect(Path(metadata["config_log_path"]).resolve() == log, f"{metadata_path}: wrong config log")
        signatures.add(validator.config_signature(log))
        metadata_by_workload[workload] = metadata
    expect(len(signatures) == 1, f"{report_dir}: selected config differs across workloads")
    signature = next(iter(signatures))
    parsed = parse_config(signature, alignment, str(report_dir.relative_to(ROOT)))
    return metadata_by_workload, {
        "signature": signature,
        "signature_sha256": hashlib.sha256(signature.encode()).hexdigest(),
        "parsed": parsed,
    }


def collect_nsys(attempt_dir: Path, bucket: str) -> dict[str, Any]:
    nsys_dir = require_child(attempt_dir / "analysis" / "nsys", attempt_dir / "analysis", directory=True)
    paths = {
        kind: require_child(nsys_dir / f"{stem}_{bucket}.csv", nsys_dir)
        for kind, stem in validator.NSYS_TRACES.items()
    }
    facts = validator.audit_nsys_trace_exports(paths["api"], paths["gpu"], paths["kernel_exec"])
    facts["exports"] = {
        kind: {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)}
        for kind, path in paths.items()
    }
    return facts


def compare_nsys(stock: dict[str, Any], candidate_data: dict[str, Any]) -> dict[str, Any]:
    fields = (
        "api_duration_ns",
        "kernel_duration_ns",
        "total_duration_ns",
        "registers_per_thread",
        "dynamic_shared_memory_mb",
        "device_synchronize_total_ns",
    )
    return {
        "latency_interpretation": (
            "One Nsys capture per configuration; diagnostic launch/synchronization facts, "
            "not a latency distribution or performance gate."
        ),
        "stock": stock,
        "candidate": candidate_data,
        "numeric_deltas": {
            field: delta(numeric(stock[field], field), numeric(candidate_data[field], field))
            for field in fields
        },
    }


def canonical_paired_rows(
    summary_path: Path, manifest_path: Path, manifest: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    summary = load_json(summary_path)
    expect(summary.get("schema_version") == 3 and summary.get("campaign") == "alignment", f"{summary_path}: wrong summary identity")
    expect(Path(summary.get("manifest", "")).resolve() == manifest_path, f"{summary_path}: manifest mismatch")
    provenance = summary.get("provenance", {})
    expect(provenance.get("campaign_id") == manifest["campaign_id"], f"{summary_path}: campaign provenance mismatch")
    expect(provenance.get("kernel_harness_head") == manifest["git_heads"]["kernel_harness"], f"{summary_path}: Kernel-Harness HEAD mismatch")
    expect(provenance.get("sglang_head") == manifest["git_heads"]["sglang"], f"{summary_path}: SGLang HEAD mismatch")
    rows = summary.get("rows")
    expect(isinstance(rows, list), f"{summary_path}: rows missing")
    expected_keys = {
        (workload, alignment, None)
        for workload in BUCKETS.values()
        for alignment in validator.ALIGNMENTS
    }
    observed_keys = {(row.get("workload"), row.get("alignment"), row.get("num_sms")) for row in rows}
    expect(len(rows) == len(expected_keys) and observed_keys == expected_keys, f"{summary_path}: incomplete canonical alignment rows")
    selected: dict[str, dict[str, Any]] = {}
    for row in rows:
        alignment = int(row["alignment"])
        workload = row["workload"]
        artifact = (ROOT / row["artifact"]).resolve(strict=True)
        expect(artifact.is_relative_to(ROOT) and artifact.is_file() and not artifact.is_symlink(), f"{summary_path}: unsafe paired artifact")
        _, reference, candidate_values, ratios = campaign.validate_result(
            artifact,
            manifest,
            expected_workload=workload,
            expected_alignment=alignment,
            expected_num_sms=None,
        )
        ordered = sorted(ratios)
        recomputed = {
            "pairs": len(ratios),
            "reference_p50_ms": statistics.median(reference),
            "candidate_p50_ms": statistics.median(candidate_values),
            "paired_p10": ordered[min(len(ordered) - 1, int(0.10 * len(ordered)))],
            "paired_p50": statistics.median(ratios),
            "paired_p90": ordered[min(len(ordered) - 1, int(0.90 * len(ordered)))],
        }
        for key, value in recomputed.items():
            if isinstance(value, int):
                expect(row.get(key) == value, f"{summary_path}: {workload}/{alignment} {key} drifted")
            else:
                expect(
                    math.isclose(float(row.get(key)), value, rel_tol=1e-12, abs_tol=1e-15),
                    f"{summary_path}: {workload}/{alignment} {key} drifted",
                )
        expect(row.get("passes_3pct") is (recomputed["paired_p50"] >= 1.03), f"{summary_path}: gate drifted")
        expect(row.get("correct_before") is True and row.get("correct_fresh") is True, f"{summary_path}: correctness drifted")
        if alignment in (STOCK_ALIGNMENT, CANDIDATE_ALIGNMENT):
            selected.setdefault(workload, {})["stock_control" if alignment == STOCK_ALIGNMENT else "bm16_candidate"] = row
    expect(
        set(selected) == set(BUCKETS.values())
        and all(set(value) == {"stock_control", "bm16_candidate"} for value in selected.values()),
        f"{summary_path}: selected canonical rows incomplete",
    )
    return selected


def compare_configs(stock: dict[str, Any], candidate_data: dict[str, Any]) -> dict[str, Any]:
    stock_parsed = stock["parsed"]
    candidate_parsed = candidate_data["parsed"]
    expect(stock_parsed.keys() == candidate_parsed.keys(), "selected config field mismatch")
    return {
        "stock": stock,
        "candidate": candidate_data,
        "numeric_deltas": {
            name: delta(stock_parsed[name], candidate_parsed[name]) for name in stock_parsed
        },
    }


def fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def render_markdown(payload: dict[str, Any]) -> str:
    attempts = payload["attempts"]
    lines = [
        "# Stock BM128 versus BM16 profile comparison",
        "",
        f"Campaign: `{payload['campaign_id']}`",
        "",
        f"Stock attempt: `{attempts['stock']['attempt']}`",
        "",
        f"BM16 attempt: `{attempts['candidate']['attempt']}`",
        "",
        "> NCU and Nsys values below are one-shot profiled launches. They diagnose the mechanism; "
        "the canonical alternating paired campaign is the only latency performance claim.",
        "",
        "## Canonical paired performance",
        "",
        "| Workload | Stock-control paired p50 | BM16 paired p10 | BM16 paired p50 | BM16 paired p90 | BM16 gate |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for workload in BUCKETS.values():
        paired = payload["workloads"][workload]["canonical_paired"]
        stock = paired["stock_control"]
        candidate = paired["bm16_candidate"]
        lines.append(
            f"| {workload} | {stock['paired_p50']:.6f}x | {candidate['paired_p10']:.6f}x | "
            f"{candidate['paired_p50']:.6f}x | {candidate['paired_p90']:.6f}x | {candidate['passes_3pct']} |"
        )

    lines.extend(["", "## Selected configs and resources", ""])
    lines.extend(
        [
            "| Field | Stock BM128 | BM16 | Delta |",
            "|---|---:|---:|---:|",
        ]
    )
    for name, comparison in payload["selected_configs"]["numeric_deltas"].items():
        lines.append(
            f"| {name} | {fmt(comparison['stock'])} | {fmt(comparison['candidate'])} | "
            f"{fmt(comparison['candidate_minus_stock'])} |"
        )
    for source, label in (("stock", "Stock BM128"), ("candidate", "BM16")):
        codegen = payload["codegen"][source]
        resource = codegen["resources"]
        lines.extend(
            [
                "",
                f"- {label} cache key: `{codegen['cache_key']}`",
                f"- {label} cuobjdump: {resource['cuobjdump']['registers']} registers, "
                f"{resource['cuobjdump']['stack_bytes']} stack bytes, "
                f"{resource['cuobjdump']['local_bytes']} local bytes",
                f"- {label} ptxas: {resource['ptxas']['spill_store_bytes']} spill-store bytes, "
                f"{resource['ptxas']['spill_load_bytes']} spill-load bytes, "
                f"{resource['ptxas']['barriers']} barriers",
            ]
        )

    lines.extend(["", "## Mask and logical-tail model", ""])
    lines.extend(
        [
            "| Workload | Variant | Useful rows | Scheduled rows | Useful fraction | Logical tiles | Logical waves | Last wave CTAs |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for workload in BUCKETS.values():
        models = payload["workloads"][workload]["mask_tile_model"]
        for source, label in (("stock", "BM128"), ("candidate", "BM16")):
            model = models[source]
            lines.append(
                f"| {workload} | {label} | {model['useful_rows']} | {model['scheduled_rows']} | "
                f"{model['useful_row_fraction']:.6f} | {model['logical_tiles']} | "
                f"{model['logical_scheduler_waves']} | {model['logical_last_wave_ctas']} |"
            )

    lines.extend(["", "## Nsys one-shot trace facts", ""])
    lines.extend(
        [
            "| Workload | Stock kernel ns | BM16 kernel ns | Delta | Stock API ns | BM16 API ns | Stock queue ns | BM16 queue ns |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for workload in BUCKETS.values():
        nsys = payload["workloads"][workload]["nsys"]
        stock = nsys["stock"]
        candidate = nsys["candidate"]
        lines.append(
            f"| {workload} | {stock['kernel_duration_ns']} | {candidate['kernel_duration_ns']} | "
            f"{nsys['numeric_deltas']['kernel_duration_ns']['candidate_minus_stock']} | "
            f"{stock['api_duration_ns']} | {candidate['api_duration_ns']} | "
            f"{fmt(stock['queue_duration_ns'])} | {fmt(candidate['queue_duration_ns'])} |"
        )

    lines.extend(["", "## Six-dimension NCU comparison", ""])
    for workload in BUCKETS.values():
        ncu = payload["workloads"][workload]["ncu"]
        lines.extend(
            [
                f"### {workload}",
                "",
                f"Profiled duration: {fmt(ncu['profiled_one_shot_duration_ns']['stock'])} ns stock, "
                f"{fmt(ncu['profiled_one_shot_duration_ns']['candidate'])} ns BM16. "
                "This is diagnostic, not the performance gate.",
                "",
            ]
        )
        for dimension, data in ncu["dimensions"].items():
            lines.extend(
                [
                    f"#### {dimension}",
                    "",
                    "| Metric | Stock | BM16 | Delta | Delta % |",
                    "|---|---:|---:|---:|---:|",
                ]
            )
            for name, comparison in data["metrics"].items():
                lines.append(
                    f"| `{name}` | {fmt(comparison['stock'])} | {fmt(comparison['candidate'])} | "
                    f"{fmt(comparison['candidate_minus_stock'])} | "
                    f"{fmt(comparison['candidate_minus_stock_percent'])} |"
                )
            if "series" in data:
                lines.extend(["", "PM time-series summary:", ""])
                for metric, fields in data["series"].items():
                    active = fields["active_mean"]
                    lines.append(
                        f"- `{metric}` active-mean: {fmt(active['stock'])} → "
                        f"{fmt(active['candidate'])}; active samples "
                        f"{fields['active_instances']['stock']} → {fields['active_instances']['candidate']}."
                    )
            lines.append("")
        lines.append("Top source-correlated stalls:")
        for source, label in (("stock", "stock"), ("candidate", "BM16")):
            hotspots = ncu["source_stall_hotspots"][source][:3]
            rendered = "; ".join(
                f"{row['file']}:{row['line']} ({row['total_samples']})" for row in hotspots
            )
            lines.append(f"- {label}: {rendered}")
        lines.append("")

    lines.extend(["## PTX/SASS instruction counts", ""])
    for language in ("ptx", "sass"):
        lines.extend(
            [
                f"### {language.upper()}",
                "",
                "| Category | Stock | BM16 | Delta | Delta % |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for name, comparison in payload["codegen"]["instruction_count_deltas"][language].items():
            lines.append(
                f"| {name} | {comparison['stock']} | {comparison['candidate']} | "
                f"{comparison['candidate_minus_stock']} | {fmt(comparison['candidate_minus_stock_percent'])} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--paired-summary", type=Path, required=True)
    parser.add_argument("--stock-attempt", required=True)
    parser.add_argument("--candidate-attempt", required=True)
    parser.add_argument(
        "--output-prefix",
        default="stock128_vs_bm16_profile_comparison",
        help="basename under this analysis directory",
    )
    args = parser.parse_args()
    expect(re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", args.output_prefix) is not None, "unsafe output prefix")

    manifest_path = args.manifest.resolve(strict=True)
    paired_summary_path = args.paired_summary.resolve(strict=True)
    expect(
        manifest_path == (EVIDENCE / "alignment_campaign_manifest.json").resolve(),
        "comparison requires the canonical alignment manifest",
    )
    expect(
        paired_summary_path == (EVIDENCE / "paired_alignment_summary.json").resolve(),
        "comparison requires the canonical paired alignment summary",
    )
    manifest = campaign._init_or_load_manifest(
        manifest_path, create=False, require_measurement_head=False
    )
    campaign_id = manifest["campaign_id"]

    stock_run = (ROOT / "profile" / "moe-w2-packed-baseline").resolve(strict=True)
    candidate_run = (ROOT / "profile" / "moe-w2-alignment16").resolve(strict=True)
    stock_report_dir, stock_attempt_dir, stock_validation = verify_validated_summary(
        stock_run, args.stock_attempt, STOCK_ALIGNMENT, campaign_id
    )
    candidate_report_dir, candidate_attempt_dir, candidate_validation = verify_validated_summary(
        candidate_run, args.candidate_attempt, CANDIDATE_ALIGNMENT, campaign_id
    )
    expect(
        stock_validation["provenance"]["gpu_uuid"]
        == candidate_validation["provenance"]["gpu_uuid"],
        "profile attempts used different physical GPUs",
    )
    expect(
        stock_validation["provenance"]["kernel_harness_head"]
        == candidate_validation["provenance"]["kernel_harness_head"]
        == manifest["git_heads"]["kernel_harness"],
        "profile attempts have mixed Kernel-Harness HEADs",
    )
    expect(
        stock_validation["provenance"]["sglang_head"]
        == candidate_validation["provenance"]["sglang_head"]
        == manifest["git_heads"]["sglang"],
        "profile attempts have mixed SGLang HEADs",
    )

    stock_metadata, stock_config = collect_attempt_inputs(
        stock_report_dir, stock_attempt_dir, STOCK_ALIGNMENT, manifest
    )
    candidate_metadata, candidate_config = collect_attempt_inputs(
        candidate_report_dir, candidate_attempt_dir, CANDIDATE_ALIGNMENT, manifest
    )
    stock_jit = selected_jit(stock_run, STOCK_ALIGNMENT)
    candidate_jit = selected_jit(candidate_run, CANDIDATE_ALIGNMENT)
    inventory_key_map = {
        "block_m": "block_m",
        "block_n": "block_n",
        "block_k": "block_k",
        "num_stages": "stages",
        "num_sms": "num_sms",
    }
    for config_data, jit, label in (
        (stock_config, stock_jit, "stock"),
        (candidate_config, candidate_jit, "candidate"),
    ):
        for parsed_key, inventory_key in inventory_key_map.items():
            expect(
                config_data["parsed"][parsed_key] == int(jit["config"][inventory_key]),
                f"{label}: config log/JIT inventory mismatch for {parsed_key}",
            )
        config_data["parsed"]["cuobjdump_registers"] = jit["resources"]["cuobjdump"]["registers"]
        config_data["parsed"]["ptxas_spill_store_bytes"] = jit["resources"]["ptxas"]["spill_store_bytes"]
        config_data["parsed"]["ptxas_spill_load_bytes"] = jit["resources"]["ptxas"]["spill_load_bytes"]

    paired = canonical_paired_rows(paired_summary_path, manifest_path, manifest)
    ncu_report = validator.load_ncu_report()
    workload_payload: dict[str, Any] = {}
    for bucket, workload in BUCKETS.items():
        stock_input = stock_metadata[workload]
        candidate_input = candidate_metadata[workload]
        expect(stock_input["params"] == candidate_input["params"], f"{workload}: profile params differ")
        expect(stock_input["masked_m"] == candidate_input["masked_m"], f"{workload}: masked_m differs")
        expect(stock_input["tensor_abi"] == candidate_input["tensor_abi"], f"{workload}: tensor ABI differs")
        stock_ncu = collect_ncu(stock_report_dir, bucket, ncu_report)
        candidate_ncu = collect_ncu(candidate_report_dir, bucket, ncu_report)
        workload_payload[workload] = {
            "bucket": bucket,
            "canonical_paired": paired[workload],
            "input_contract": {
                "params": stock_input["params"],
                "masked_m": stock_input["masked_m"],
                "tensor_abi": stock_input["tensor_abi"],
                "identical_between_profile_attempts": True,
            },
            "mask_tile_model": {
                "stock": mask_tile_model(stock_input, stock_config["parsed"]),
                "candidate": mask_tile_model(candidate_input, candidate_config["parsed"]),
            },
            "nsys": compare_nsys(
                collect_nsys(stock_attempt_dir, bucket),
                collect_nsys(candidate_attempt_dir, bucket),
            ),
            "ncu": compare_ncu(stock_ncu, candidate_ncu),
        }

    payload = {
        "schema_version": 1,
        "comparison": "glm52_production_moe_w2_stock_bm128_vs_candidate_bm16",
        "campaign_id": campaign_id,
        "interpretation": {
            "performance_claim_source": str(paired_summary_path.relative_to(ROOT)),
            "profile_latency_policy": (
                "NCU and Nsys capture one instrumented launch per configuration. "
                "They are mechanism evidence only and are not substituted for the canonical paired distribution."
            ),
            "deployment_scope": "single-GPU production-ABI W2 component; not TP8/DP8/EP8 acceptance",
        },
        "provenance": {
            "manifest": str(manifest_path.relative_to(ROOT)),
            "manifest_sha256": sha256(manifest_path),
            "paired_summary": str(paired_summary_path.relative_to(ROOT)),
            "paired_summary_sha256": sha256(paired_summary_path),
            "kernel_harness_head": manifest["git_heads"]["kernel_harness"],
            "sglang_head": manifest["git_heads"]["sglang"],
            "gpu_uuid": stock_validation["provenance"]["gpu_uuid"],
            "gpu_name": stock_validation["provenance"]["gpu_name"],
            "ncu_python_module": str(Path(ncu_report.__file__).resolve()),
            "comparison_script": str(Path(__file__).resolve().relative_to(ROOT)),
            "comparison_script_sha256": sha256(Path(__file__).resolve()),
        },
        "attempts": {
            "stock": {
                "alignment": STOCK_ALIGNMENT,
                "attempt": args.stock_attempt,
                "validated_summary": str((stock_attempt_dir / "validated_summary.json").relative_to(ROOT)),
                "validated_summary_sha256": sha256(stock_attempt_dir / "validated_summary.json"),
            },
            "candidate": {
                "alignment": CANDIDATE_ALIGNMENT,
                "attempt": args.candidate_attempt,
                "validated_summary": str((candidate_attempt_dir / "validated_summary.json").relative_to(ROOT)),
                "validated_summary_sha256": sha256(candidate_attempt_dir / "validated_summary.json"),
            },
        },
        "selected_configs": compare_configs(stock_config, candidate_config),
        "codegen": compare_codegen(stock_jit, candidate_jit),
        "workloads": workload_payload,
    }
    output_json = HERE / f"{args.output_prefix}.json"
    output_markdown = HERE / f"{args.output_prefix}.md"
    atomic_write(output_json, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    atomic_write(output_markdown, render_markdown(payload))
    print(
        json.dumps(
            {
                "validation": "PASS",
                "stock_attempt": args.stock_attempt,
                "candidate_attempt": args.candidate_attempt,
                "workloads": len(workload_payload),
                "json": str(output_json.relative_to(ROOT)),
                "markdown": str(output_markdown.relative_to(ROOT)),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
