#!/usr/bin/env python3
"""Compare one source-proven fusion boundary across two nsys graph traces.

The SQLite export does not expose CUDA Graph dependency edges.  This tool only
matches a caller-supplied sequence of consecutive nodes on one reported stream;
source inspection must establish that the sequence is a real data dependency.
It reports both kernel durations and first-start-to-last-end boundary spans so
overlapped stock nodes are never counted as independently removable time.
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
        raise ValueError("quantile requires at least one value")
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


def _find_sequence_nodes(
    topology: Sequence[Event],
    names: dict[int, str],
    patterns: Sequence[str],
    predecessor_pattern: str | None,
) -> list[tuple[int, ...]]:
    by_stream: dict[int, list[Event]] = defaultdict(list)
    for event in topology:
        by_stream[event.stream].append(event)

    matches: list[tuple[int, ...]] = []
    width = len(patterns)
    for stream_events in by_stream.values():
        ordered = sorted(stream_events, key=lambda event: (event.start, event.end))
        for index in range(len(ordered) - width + 1):
            window = ordered[index : index + width]
            if not all(
                _matches(names[event.name_id], pattern)
                for event, pattern in zip(window, patterns, strict=True)
            ):
                continue
            if predecessor_pattern is not None:
                if index == 0 or not _matches(
                    names[ordered[index - 1].name_id], predecessor_pattern
                ):
                    continue
            matches.append(tuple(event.node for event in window))
    return matches


def _analyze_arm(
    sqlite_path: Path,
    *,
    graph_id: int | None,
    patterns: Sequence[str],
    predecessor_pattern: str | None,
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
        rows = connection.execute(
            """
            SELECT deviceId, streamId, graphNodeId, demangledName, start, end
            FROM CUPTI_ACTIVITY_KIND_KERNEL
            WHERE graphId = ?
            ORDER BY deviceId, graphNodeId, start
            """,
            (selected_graph,),
        )
        for device, stream, node, name_id, start, end in rows:
            event = Event(
                start=int(start),
                end=int(end),
                stream=int(stream),
                node=int(node),
                name_id=int(name_id),
            )
            occurrences[(int(device), int(node))].append(event)

    devices = sorted({device for device, _ in occurrences})
    nodes = sorted({node for _, node in occurrences})
    if not devices or not nodes:
        raise ValueError(f"graph {selected_graph} has no kernel rows")
    expected_keys = {(device, node) for device in devices for node in nodes}
    missing = expected_keys - set(occurrences)
    if missing:
        raise ValueError(f"graph is missing {len(missing)} device/node combinations")
    # A capture can stop after one rank has completed its final replay while
    # another rank is still inside that replay.  Require every node on any one
    # device to have the same occurrence count, then compare only the complete
    # replay prefix shared by all devices.  This keeps a valid multi-rank trace
    # usable without silently mixing an incomplete tail into the distributions.
    replay_counts_by_device: dict[int, int] = {}
    for device in devices:
        counts = {len(occurrences[(device, node)]) for node in nodes}
        if len(counts) != 1:
            raise ValueError(
                f"device {device} has incomplete graph node occurrences: "
                f"{sorted(counts)}"
            )
        replay_counts_by_device[device] = next(iter(counts))
    replay_count = min(replay_counts_by_device.values())
    if replay_count <= 0:
        raise ValueError("trace has no complete replay shared by all devices")

    representative_device = devices[0]
    representative_replay = replay_count // 2
    topology = [
        occurrences[(representative_device, node)][representative_replay]
        for node in nodes
    ]
    sequence_nodes = _find_sequence_nodes(
        topology, names, patterns, predecessor_pattern
    )
    if not sequence_nodes:
        raise ValueError(
            f"no sequence matches {patterns!r} with predecessor "
            f"{predecessor_pattern!r}"
        )

    per_kernel_durations: list[list[float]] = [[] for _ in patterns]
    inter_kernel_gaps: list[list[float]] = [[] for _ in patterns[1:]]
    boundary_spans: list[float] = []
    per_device_kernel_durations: dict[int, list[list[float]]] = {
        device: [[] for _ in patterns] for device in devices
    }
    per_device_boundary_spans: dict[int, list[float]] = {
        device: [] for device in devices
    }
    per_device_inter_kernel_gaps: dict[int, list[list[float]]] = {
        device: [[] for _ in patterns[1:]] for device in devices
    }
    for device in devices:
        for replay in range(replay_count):
            for sequence in sequence_nodes:
                events = [occurrences[(device, node)][replay] for node in sequence]
                boundary_span = (events[-1].end - events[0].start) / 1_000.0
                boundary_spans.append(boundary_span)
                per_device_boundary_spans[device].append(boundary_span)
                for index, event in enumerate(events):
                    duration = (event.end - event.start) / 1_000.0
                    per_kernel_durations[index].append(duration)
                    per_device_kernel_durations[device][index].append(duration)
                for index, (left, right) in enumerate(zip(events, events[1:])):
                    gap = (right.start - left.end) / 1_000.0
                    inter_kernel_gaps[index].append(gap)
                    per_device_inter_kernel_gaps[device][index].append(gap)

    graph_spans_by_device_replay: dict[int, list[float]] = {
        device: [] for device in devices
    }
    rank_median_spans: list[float] = []
    for replay in range(replay_count):
        replay_spans = []
        for device in devices:
            replay_events = [occurrences[(device, node)][replay] for node in nodes]
            span = (
                max(event.end for event in replay_events)
                - min(event.start for event in replay_events)
            ) / 1_000.0
            graph_spans_by_device_replay[device].append(span)
            replay_spans.append(span)
        rank_median_spans.append(statistics.median(replay_spans))

    sequence_names = [
        names[occurrences[(representative_device, node)][0].name_id]
        for node in sequence_nodes[0]
    ]
    return {
        "sqlite": str(sqlite_path.resolve()),
        "graph_id": selected_graph,
        "devices": devices,
        "replay_count": replay_count,
        "raw_replay_counts_by_device": {
            str(device): count
            for device, count in sorted(replay_counts_by_device.items())
        },
        "discarded_tail_replays_by_device": {
            str(device): count - replay_count
            for device, count in sorted(replay_counts_by_device.items())
        },
        "nodes_per_replay": len(nodes),
        "contexts_per_replay": len(sequence_nodes),
        "sequence_patterns": list(patterns),
        "sequence_names": sequence_names,
        "predecessor_pattern": predecessor_pattern,
        "kernel_duration_us": [
            {"pattern": pattern, **_describe(values)}
            for pattern, values in zip(patterns, per_kernel_durations, strict=True)
        ],
        "boundary_span_us": _describe(boundary_spans),
        "per_device_boundary_span_us": {
            str(device): _describe(values)
            for device, values in per_device_boundary_spans.items()
        },
        "per_device_kernel_duration_us": {
            str(device): [
                {"pattern": pattern, **_describe(values)}
                for pattern, values in zip(
                    patterns,
                    per_device_kernel_durations[device],
                    strict=True,
                )
            ]
            for device in devices
        },
        "inter_kernel_gap_us": [
            {
                "left_pattern": left_pattern,
                "right_pattern": right_pattern,
                **_describe(values),
            }
            for left_pattern, right_pattern, values in zip(
                patterns[:-1],
                patterns[1:],
                inter_kernel_gaps,
                strict=True,
            )
        ],
        "per_device_inter_kernel_gap_us": {
            str(device): [
                {
                    "left_pattern": left_pattern,
                    "right_pattern": right_pattern,
                    **_describe(values),
                }
                for left_pattern, right_pattern, values in zip(
                    patterns[:-1],
                    patterns[1:],
                    per_device_inter_kernel_gaps[device],
                    strict=True,
                )
            ]
            for device in devices
        },
        "full_graph_span_us": _describe(
            span
            for device_spans in graph_spans_by_device_replay.values()
            for span in device_spans
        ),
        "rank_median_full_graph_span_us": _describe(rank_median_spans),
        "rank_median_full_graph_span_samples_us": rank_median_spans,
        "rank_median_full_graph_span_us_by_replay_mod4": {
            str(remainder): _describe(
                span
                for replay, span in enumerate(rank_median_spans)
                if replay % 4 == remainder
            )
            for remainder in range(4)
        },
        "per_device_full_graph_span_us": {
            str(device): _describe(spans)
            for device, spans in graph_spans_by_device_replay.items()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stock_sqlite", type=Path)
    parser.add_argument("candidate_sqlite", type=Path)
    parser.add_argument(
        "--stock-kernel",
        action="append",
        required=True,
        help="case-insensitive substring; repeat in reported-stream sequence order",
    )
    parser.add_argument(
        "--candidate-kernel",
        action="append",
        required=True,
        help=("case-insensitive substring for the candidate reported-stream "
              "sequence; repeat to include unchanged downstream consumers"),
    )
    parser.add_argument("--stock-predecessor")
    parser.add_argument("--candidate-predecessor")
    parser.add_argument("--stock-graph-id", type=int)
    parser.add_argument("--candidate-graph-id", type=int)
    parser.add_argument("--expected-contexts", type=int)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()

    stock = _analyze_arm(
        args.stock_sqlite,
        graph_id=args.stock_graph_id,
        patterns=args.stock_kernel,
        predecessor_pattern=args.stock_predecessor,
    )
    candidate = _analyze_arm(
        args.candidate_sqlite,
        graph_id=args.candidate_graph_id,
        patterns=args.candidate_kernel,
        predecessor_pattern=args.candidate_predecessor,
    )
    if args.expected_contexts is not None:
        observed = (stock["contexts_per_replay"], candidate["contexts_per_replay"])
        if observed != (args.expected_contexts, args.expected_contexts):
            raise ValueError(
                f"expected {args.expected_contexts} contexts per replay; got {observed}"
            )

    stock_span = float(stock["boundary_span_us"]["p50"])
    candidate_span = float(candidate["boundary_span_us"]["p50"])
    stock_graph = float(stock["rank_median_full_graph_span_us"]["p50"])
    candidate_graph = float(candidate["rank_median_full_graph_span_us"]["p50"])
    contexts = int(stock["contexts_per_replay"])
    expected_removed = contexts * (
        len(args.stock_kernel) - len(args.candidate_kernel)
    )
    removed = int(stock["nodes_per_replay"]) - int(candidate["nodes_per_replay"])
    report = {
        "schema_version": 1,
        "stock": stock,
        "candidate": candidate,
        "comparison": {
            "nodes_removed_per_replay": removed,
            "expected_nodes_removed_per_replay": expected_removed,
            "node_replacement_exact": removed == expected_removed,
            "boundary_p50_saved_us_per_context": stock_span - candidate_span,
            "boundary_p50_speedup": stock_span / candidate_span,
            "rank_median_full_graph_p50_saved_us": stock_graph - candidate_graph,
            "rank_median_full_graph_p50_speedup": stock_graph / candidate_graph,
        },
        "guards": [
            "Reported-stream sequence matching is not dependency proof; source dataflow must establish the boundary.",
            "Boundary savings use first-node start to last-node end, never the sum of overlapped stock kernel durations.",
            "Inter-kernel gaps are reported-stream timestamp intervals; negative gaps can reflect PDL, while positive gaps can expose cross-stream or communication readiness rather than removable idle time.",
            "Only steady graphId rows are included; eager, capture and warmup kernels are excluded.",
        ],
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    print(rendered, end="")
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
