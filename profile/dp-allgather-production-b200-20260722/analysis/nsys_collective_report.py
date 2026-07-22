#!/usr/bin/env python3
"""Extract collective, graph, NVTX, and GPU-metric evidence from Nsight SQLite."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any


def _tables(connection: sqlite3.Connection) -> list[str]:
    return [
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        )
    ]


def _columns(connection: sqlite3.Connection, table: str) -> list[str]:
    return [row[1] for row in connection.execute(f'PRAGMA table_info("{table}")')]


def _kernel_rows(connection: sqlite3.Connection) -> list[dict[str, Any]]:
    tables = set(_tables(connection))
    if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables or "StringIds" not in tables:
        return []
    query = """
        SELECT
          COALESCE(demangled.value, short.value, printf('string_id:%d', kernel.demangledName)) AS name,
          COUNT(*) AS launches,
          SUM(kernel.end - kernel.start) / 1000000.0 AS total_ms,
          AVG(kernel.end - kernel.start) / 1000.0 AS mean_us,
          MIN(kernel.end - kernel.start) / 1000.0 AS min_us,
          MAX(kernel.end - kernel.start) / 1000.0 AS max_us,
          SUM(CASE WHEN kernel.graphNodeId IS NOT NULL THEN 1 ELSE 0 END) AS graph_node_launches,
          COUNT(DISTINCT kernel.streamId) AS streams
        FROM CUPTI_ACTIVITY_KIND_KERNEL AS kernel
        LEFT JOIN StringIds AS demangled ON demangled.id = kernel.demangledName
        LEFT JOIN StringIds AS short ON short.id = kernel.shortName
        GROUP BY name
        ORDER BY total_ms DESC
    """
    names = [column[0] for column in connection.execute(query).description]
    return [dict(zip(names, row)) for row in connection.execute(query)]


def _nvtx_rows(connection: sqlite3.Connection) -> list[dict[str, Any]]:
    tables = set(_tables(connection))
    if "NVTX_EVENTS" not in tables:
        return []
    has_string_ids = "StringIds" in tables
    text = "COALESCE(event.text, strings.value)" if has_string_ids else "event.text"
    join = "LEFT JOIN StringIds AS strings ON strings.id = event.textId" if has_string_ids else ""
    query = f"""
        SELECT {text} AS text,
               COUNT(*) AS occurrences,
               SUM(CASE WHEN event.end IS NOT NULL THEN event.end - event.start ELSE 0 END)
                 / 1000000.0 AS total_ms
        FROM NVTX_EVENTS AS event
        {join}
        WHERE {text} IS NOT NULL
        GROUP BY {text}
        ORDER BY total_ms DESC
    """
    return [
        {"text": row[0], "occurrences": row[1], "total_ms": row[2]}
        for row in connection.execute(query)
    ]


def _gpu_metric_rows(connection: sqlite3.Connection) -> list[dict[str, Any]]:
    """Summarize exported NVLink utilization samples by Nsight metric type."""
    tables = set(_tables(connection))
    required = {"GPU_METRICS", "TARGET_INFO_GPU_METRICS"}
    if not required.issubset(tables):
        return []
    query = """
        SELECT definition.typeId,
               definition.metricName,
               COUNT(*) AS samples,
               MIN(metric.value) AS min_value,
               AVG(metric.value) AS mean_value,
               MAX(metric.value) AS max_value
        FROM GPU_METRICS AS metric
        JOIN TARGET_INFO_GPU_METRICS AS definition
          ON definition.metricId = metric.metricId
         AND definition.typeId = metric.typeId
        WHERE lower(definition.metricName) LIKE '%nvlink%'
        GROUP BY definition.typeId, definition.metricName
        ORDER BY definition.typeId, definition.metricName
    """
    names = [column[0] for column in connection.execute(query).description]
    return [dict(zip(names, row)) for row in connection.execute(query)]


def _gpu_metric_window(connection: sqlite3.Connection) -> dict[str, Any] | None:
    if "GPU_METRICS" not in set(_tables(connection)):
        return None
    row = connection.execute(
        "SELECT MIN(timestamp), MAX(timestamp), COUNT(*) FROM GPU_METRICS"
    ).fetchone()
    if row is None:
        return None
    return {
        "start_ns": row[0],
        "end_ns": row[1],
        "duration_ms": (
            (row[1] - row[0]) / 1_000_000.0
            if row[0] is not None and row[1] is not None
            else None
        ),
        "all_metric_samples": row[2],
    }


def build_report(database: Path) -> dict[str, Any]:
    uri = f"file:{database.resolve()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        tables = _tables(connection)
        kernels = _kernel_rows(connection)
        collective_terms = (
            "nccl",
            "allgather",
            "all_gather",
            "broadcast",
            "memcpy",
            "memset",
        )
        collective_kernels = [
            row
            for row in kernels
            if any(term in str(row["name"]).lower() for term in collective_terms)
        ]
        evidence_tables = [
            table
            for table in tables
            if any(
                term in table.upper()
                for term in ("NCCL", "NVTX", "METRIC", "GENERIC_EVENT")
            )
        ]
        return {
            "schema_version": 1,
            "database": str(database.resolve()),
            "kernel_launches": sum(int(row["launches"]) for row in kernels),
            "collective_kernels": collective_kernels,
            "top_kernels": kernels[:50],
            "nvtx_ranges": _nvtx_rows(connection),
            "gpu_metric_window": _gpu_metric_window(connection),
            "nvlink_metric_summaries": _gpu_metric_rows(connection),
            "nvlink_metric_interpretation": (
                "The gb10x fields are sampled throughput/utilization percentages "
                "of peak sustained elapsed over the full trace, grouped by Nsight "
                "typeId. They are not byte counters and are not isolated to one "
                "collective unless correlated with the exported timestamps."
            ),
            "evidence_tables": {
                table: {
                    "columns": _columns(connection, table),
                    "rows": connection.execute(
                        f'SELECT COUNT(*) FROM "{table}"'
                    ).fetchone()[0],
                }
                for table in evidence_tables
            },
            "traffic_caveat": (
                "GPU metric utilization and NCCL count*dtype do not by themselves "
                "prove physical NVLink wire bytes; report byte traffic only when an "
                "exported counter directly supplies it."
            ),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.database.is_file():
        parser.error(f"database not found: {args.database}")
    report = build_report(args.database)
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(rendered, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
