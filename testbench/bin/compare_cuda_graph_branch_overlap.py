#!/usr/bin/env python3
"""Compare two source-proven CUDA Graph branches around one producer.

Nsight SQLite exports node timestamps but not CUDA Graph dependency edges.  The
caller must first prove the anchor, main-stream consumer and parallel consumer
from source.  This tool then measures whether a candidate changes heavy-kernel
launch order or contention while deleting/fusing nodes.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class Event:
    start: int
    end: int
    stream: int
    node: int
    name_id: int


def _quantile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("quantile requires data")
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _describe(values: Iterable[float]) -> dict[str, float | int]:
    samples = [float(value) for value in values]
    if not samples:
        return {"samples": 0}
    return {
        "samples": len(samples),
        "mean": statistics.fmean(samples),
        "stdev": statistics.pstdev(samples),
        "p10": _quantile(samples, 0.10),
        "p50": _quantile(samples, 0.50),
        "p90": _quantile(samples, 0.90),
        "min": min(samples),
        "max": max(samples),
    }


def _table_columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[1]) for row in connection.execute(f"PRAGMA table_info({table})")}


def _validate(connection: sqlite3.Connection) -> None:
    required = {
        "StringIds": {"id", "value"},
        "CUPTI_ACTIVITY_KIND_KERNEL": {
            "start",
            "end",
            "deviceId",
            "streamId",
            "demangledName",
            "graphNodeId",
            "graphId",
        },
    }
    tables = {
        str(row[0])
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }
    for table, columns in required.items():
        if table not in tables:
            raise ValueError(f"missing nsys table {table}")
        missing = columns - _table_columns(connection, table)
        if missing:
            raise ValueError(f"{table} is missing columns {sorted(missing)}")


def _pick_graph(connection: sqlite3.Connection) -> int:
    row = connection.execute(
        "SELECT graphId, COUNT(DISTINCT graphNodeId) AS nodes "
        "FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE graphId IS NOT NULL "
        "GROUP BY graphId ORDER BY nodes DESC, graphId LIMIT 1"
    ).fetchone()
    if row is None:
        raise ValueError("trace contains no CUDA Graph kernel rows")
    return int(row[0])


def _matches(name: str, pattern: str) -> bool:
    return pattern.lower() in name.lower()


def _analyze(
    sqlite_path: Path,
    *,
    graph_id: int | None,
    anchor_pattern: str,
    main_pattern: str,
    branch_pattern: str,
) -> dict:
    uri = f"file:{sqlite_path.resolve()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        _validate(connection)
        selected_graph = _pick_graph(connection) if graph_id is None else graph_id
        names = {
            int(identifier): str(value)
            for identifier, value in connection.execute("SELECT id, value FROM StringIds")
        }
        occurrences: dict[tuple[int, int], list[Event]] = defaultdict(list)
        for device, stream, node, name_id, start, end in connection.execute(
            """
            SELECT deviceId, streamId, graphNodeId, demangledName, start, end
            FROM CUPTI_ACTIVITY_KIND_KERNEL
            WHERE graphId = ?
            ORDER BY deviceId, graphNodeId, start
            """,
            (selected_graph,),
        ):
            occurrences[(int(device), int(node))].append(
                Event(
                    start=int(start),
                    end=int(end),
                    stream=int(stream),
                    node=int(node),
                    name_id=int(name_id),
                )
            )

    devices = sorted({device for device, _ in occurrences})
    nodes = sorted({node for _, node in occurrences})
    if not devices or not nodes:
        raise ValueError(f"graph {selected_graph} has no complete kernel rows")
    expected = {(device, node) for device in devices for node in nodes}
    missing = expected - set(occurrences)
    if missing:
        raise ValueError(f"graph is missing {len(missing)} device/node combinations")
    replay_counts = {len(events) for events in occurrences.values()}
    if len(replay_counts) != 1:
        raise ValueError(f"incomplete graph node occurrences: {sorted(replay_counts)}")
    replay_count = next(iter(replay_counts))

    representative_device = devices[0]
    representative_replay = replay_count // 2
    # graphNodeId order follows capture submission order and remains stable even
    # when two streams overlap enough that the next layer's anchor timestamp
    # precedes the prior layer's branch timestamp.  Use it only to delimit the
    # source-proven repeated context; all reported metrics use GPU timestamps.
    topology = sorted(
        (
            occurrences[(representative_device, node)][representative_replay]
            for node in nodes
        ),
        key=lambda event: event.node,
    )
    anchor_indices = [
        index
        for index, event in enumerate(topology)
        if _matches(names[event.name_id], anchor_pattern)
    ]
    if not anchor_indices:
        raise ValueError(f"no anchor matches {anchor_pattern!r}")

    contexts: list[tuple[int, int, int]] = []
    anchors_without_branch: list[int] = []
    for ordinal, anchor_index in enumerate(anchor_indices):
        anchor = topology[anchor_index]
        next_index = (
            anchor_indices[ordinal + 1]
            if ordinal + 1 < len(anchor_indices)
            else len(topology)
        )
        window = topology[anchor_index:next_index]
        main = next(
            (
                event
                for event in window
                if _matches(names[event.name_id], main_pattern)
            ),
            None,
        )
        branch = next(
            (
                event
                for event in window
                if _matches(names[event.name_id], branch_pattern)
            ),
            None,
        )
        if main is None:
            raise ValueError(
                f"anchor ordinal {ordinal} lacks main={main_pattern!r} "
                "before the next anchor"
            )
        if branch is None:
            # Some source-level layers may intentionally reuse a prior branch
            # result (for example, skip_topk DSA layers).  They still contain
            # the anchor/main path but are outside this two-consumer analysis.
            anchors_without_branch.append(ordinal)
            continue
        contexts.append((anchor.node, main.node, branch.node))

    if not contexts:
        raise ValueError(
            f"none of the {len(anchor_indices)} anchors has a matching "
            f"branch={branch_pattern!r} before the next anchor"
        )

    metrics: dict[str, list[float]] = defaultdict(list)
    for device in devices:
        for replay in range(replay_count):
            for anchor_node, main_node, branch_node in contexts:
                anchor = occurrences[(device, anchor_node)][replay]
                main = occurrences[(device, main_node)][replay]
                branch = occurrences[(device, branch_node)][replay]
                metrics["anchor_duration_us"].append(
                    (anchor.end - anchor.start) / 1_000.0
                )
                metrics["main_start_offset_us"].append(
                    (main.start - anchor.start) / 1_000.0
                )
                metrics["main_duration_us"].append(
                    (main.end - main.start) / 1_000.0
                )
                metrics["main_end_offset_us"].append(
                    (main.end - anchor.start) / 1_000.0
                )
                metrics["branch_start_offset_us"].append(
                    (branch.start - anchor.start) / 1_000.0
                )
                metrics["branch_duration_us"].append(
                    (branch.end - branch.start) / 1_000.0
                )
                metrics["branch_end_offset_us"].append(
                    (branch.end - anchor.start) / 1_000.0
                )
                metrics["main_minus_branch_start_us"].append(
                    (main.start - branch.start) / 1_000.0
                )
                overlap = max(
                    0, min(main.end, branch.end) - max(main.start, branch.start)
                )
                metrics["main_branch_overlap_us"].append(overlap / 1_000.0)
                metrics["two_branch_tail_us"].append(
                    (max(main.end, branch.end) - anchor.start) / 1_000.0
                )

    anchor_node, main_node, branch_node = contexts[0]
    return {
        "sqlite": str(sqlite_path.resolve()),
        "graph_id": selected_graph,
        "devices": devices,
        "replay_count": replay_count,
        "nodes_per_replay": len(nodes),
        "anchors_per_replay": len(anchor_indices),
        "contexts_per_replay": len(contexts),
        "anchors_without_branch": anchors_without_branch,
        "patterns": {
            "anchor": anchor_pattern,
            "main": main_pattern,
            "branch": branch_pattern,
        },
        "example_names": {
            "anchor": names[occurrences[(representative_device, anchor_node)][0].name_id],
            "main": names[occurrences[(representative_device, main_node)][0].name_id],
            "branch": names[occurrences[(representative_device, branch_node)][0].name_id],
        },
        "example_streams": {
            "anchor": occurrences[(representative_device, anchor_node)][0].stream,
            "main": occurrences[(representative_device, main_node)][0].stream,
            "branch": occurrences[(representative_device, branch_node)][0].stream,
        },
        "metrics": {name: _describe(values) for name, values in metrics.items()},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stock_sqlite", type=Path)
    parser.add_argument("candidate_sqlite", type=Path)
    parser.add_argument("--stock-anchor", required=True)
    parser.add_argument("--candidate-anchor", required=True)
    parser.add_argument("--stock-main", required=True)
    parser.add_argument("--candidate-main", required=True)
    parser.add_argument("--stock-branch", required=True)
    parser.add_argument("--candidate-branch", required=True)
    parser.add_argument("--stock-graph-id", type=int)
    parser.add_argument("--candidate-graph-id", type=int)
    parser.add_argument("--expected-contexts", type=int)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()

    stock = _analyze(
        args.stock_sqlite,
        graph_id=args.stock_graph_id,
        anchor_pattern=args.stock_anchor,
        main_pattern=args.stock_main,
        branch_pattern=args.stock_branch,
    )
    candidate = _analyze(
        args.candidate_sqlite,
        graph_id=args.candidate_graph_id,
        anchor_pattern=args.candidate_anchor,
        main_pattern=args.candidate_main,
        branch_pattern=args.candidate_branch,
    )
    if args.expected_contexts is not None:
        observed = (stock["contexts_per_replay"], candidate["contexts_per_replay"])
        expected = (args.expected_contexts, args.expected_contexts)
        if observed != expected:
            raise ValueError(f"expected contexts {expected}; got {observed}")

    comparison = {}
    for metric in stock["metrics"]:
        if metric not in candidate["metrics"]:
            continue
        comparison[f"{metric}_candidate_minus_stock_p50"] = (
            float(candidate["metrics"][metric]["p50"])
            - float(stock["metrics"][metric]["p50"])
        )
    report = {
        "schema_version": 1,
        "stock": stock,
        "candidate": candidate,
        "comparison": comparison,
        "guards": [
            "Source inspection must prove the anchor and both consumers; timestamps are not dependency edges.",
            "A negative main-minus-branch start means the main heavy kernel starts first.",
            "Compare branch duration as well as start offset because concurrent resource contention can stretch a kernel.",
        ],
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    print(rendered, end="")
    if args.output_json is not None:
        args.output_json.write_text(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
