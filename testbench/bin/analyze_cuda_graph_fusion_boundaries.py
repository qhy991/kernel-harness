#!/usr/bin/env python3
"""Mine repeated fusion/megakernel boundaries from an nsys CUDA Graph trace.

Nsight's SQLite export does not contain CUDA Graph dependency edges.  This tool
therefore reports two different kinds of evidence without conflating them:

* same reported-stream predecessor/successor order, which is a repeated
  temporal adjacency but is not by itself a CUDA Graph dependency edge;
* latest-finishing cross-stream neighbors, which are only temporal candidates
  and must be confirmed against source dataflow before implementation.

Negative neighbor gaps are retained: persistent communication kernels,
programmatic-dependent launch, and profiler timestamp semantics can make a
later-listed node overlap its neighbor.  Such a row is still useful for source
tracing, but it must never be described as removable serialized latency.

Graph capture, warmup and eager rows are excluded by construction.  A fixed
graphNodeId is sampled at the same replay ordinal to rebuild one complete
representative replay, while per-node durations are aggregated over every rank
and replay.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class Event:
    start: int
    end: int
    stream: int
    node: int
    name_id: int


def _quantile(values: Sequence[float], fraction: float) -> float:
    if not values:
        raise ValueError("quantile requires data")
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _describe(values: Sequence[float]) -> dict[str, float | int]:
    if not values:
        return {"samples": 0}
    return {
        "samples": len(values),
        "mean": statistics.fmean(values),
        "p50": _quantile(values, 0.50),
        "p90": _quantile(values, 0.90),
        "min": min(values),
        "max": max(values),
    }


def _deepgemm_shape(name: str) -> tuple[int, int, int, str] | None:
    if "deep_gemm::sm100_fp8_fp4_gemm_1d1d_impl" not in name:
        return None
    dimensions = [int(value) for value in re.findall(r"\(unsigned int\)(\d+)", name)]
    gemm_type = re.search(r"\(deep_gemm::GemmType\)(\d+)", name)
    if len(dimensions) < 7 or gemm_type is None:
        return None
    return dimensions[4], dimensions[5], dimensions[6], gemm_type.group(1)


def _concise_name(name: str) -> str:
    shape = _deepgemm_shape(name)
    if shape is not None:
        k, n, m, gemm_type = shape
        return f"deepgemm_k{k}_n{n}_m{m}_type{gemm_type}"
    markers = (
        ("internode_ll::dispatch", "deepep_ll_dispatch"),
        ("internode_ll::combine", "deepep_ll_combine"),
        ("intranode::notify_dispatch", "deepep_notify_dispatch"),
        ("intranode::cached_notify_combine", "deepep_notify_combine"),
        ("intranode::dispatch<", "deepep_dispatch"),
        ("intranode::combine<", "deepep_combine"),
        ("nccl", "nccl"),
        ("per_token_group_quant", "per_token_group_quant"),
        ("silu_mul_quant_varlen", "moe_swiglu_quant"),
        ("fused_add_rmsnorm", "fused_add_rmsnorm"),
        ("RMSNormKernel", "rmsnorm"),
        ("_router_triton_kernel", "router_topk"),
        ("mask_topk_ids_padded_region", "mask_topk_ids"),
        ("splitKreduce_kernel", "splitk_reduce"),
        ("flashmla_sparse_decode_p1_consumer", "flashmla_p1_consumer"),
        ("flashmla_sparse_decode_combine", "flashmla_combine"),
        ("fused_rope_kernel", "fused_rope"),
        ("act_and_mul_kernel", "act_and_mul"),
    )
    for marker, label in markers:
        if marker.lower() in name.lower():
            return label
    return name[:120]


def _is_communication(name: str) -> bool:
    lowered = name.lower()
    return "deep_ep" in lowered or "deepep" in lowered or "nccl" in lowered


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


def _load_representative(
    connection: sqlite3.Connection,
    *,
    graph_id: int,
    device: int,
    requested_replay: int | None,
) -> tuple[list[Event], int, int]:
    by_node: dict[int, list[Event]] = defaultdict(list)
    query = """
        SELECT start, end, streamId, graphNodeId, demangledName
        FROM CUPTI_ACTIVITY_KIND_KERNEL
        WHERE graphId = ? AND deviceId = ?
        ORDER BY graphNodeId, start
    """
    for start, end, stream, node, name_id in connection.execute(
        query, (graph_id, device)
    ):
        by_node[int(node)].append(
            Event(int(start), int(end), int(stream), int(node), int(name_id))
        )
    if not by_node:
        raise ValueError(f"no graph {graph_id} rows on device {device}")
    replay_counts = Counter(len(events) for events in by_node.values())
    if len(replay_counts) != 1:
        raise ValueError(f"incomplete graph nodes: replay counts={dict(replay_counts)}")
    replay_count = next(iter(replay_counts))
    replay_index = replay_count // 2 if requested_replay is None else requested_replay
    if not 0 <= replay_index < replay_count:
        raise ValueError(
            f"replay index {replay_index} outside [0, {replay_count - 1}]"
        )
    events = sorted(
        (occurrences[replay_index] for occurrences in by_node.values()),
        key=lambda event: (event.start, event.end, event.node),
    )
    return events, replay_count, replay_index


def _load_node_stats(
    connection: sqlite3.Connection, *, graph_id: int
) -> dict[int, dict[str, Any]]:
    rows = connection.execute(
        """
        SELECT graphNodeId, deviceId, demangledName, COUNT(*),
               AVG(end-start), MIN(end-start), MAX(end-start)
        FROM CUPTI_ACTIVITY_KIND_KERNEL
        WHERE graphId = ?
        GROUP BY graphNodeId, deviceId, demangledName
        ORDER BY graphNodeId, deviceId
        """,
        (graph_id,),
    )
    grouped: dict[int, list[tuple[int, int, int, float, int, int]]] = defaultdict(list)
    for node, device, name_id, count, mean_ns, min_ns, max_ns in rows:
        grouped[int(node)].append(
            (
                int(device),
                int(name_id),
                int(count),
                float(mean_ns),
                int(min_ns),
                int(max_ns),
            )
        )
    result: dict[int, dict[str, Any]] = {}
    for node, device_rows in grouped.items():
        name_ids = {row[1] for row in device_rows}
        counts = {row[2] for row in device_rows}
        if len(name_ids) != 1 or len(counts) != 1:
            raise ValueError(f"node {node} changes name or replay count across devices")
        means_us = [row[3] / 1_000.0 for row in device_rows]
        result[node] = {
            "name_id": next(iter(name_ids)),
            "devices": len(device_rows),
            "replays_per_device": next(iter(counts)),
            "duration_us": _describe(means_us),
            "rank_max_over_min_mean": max(means_us) / max(min(means_us), 1e-12),
            "rank_cv_mean": (
                statistics.pstdev(means_us) / statistics.fmean(means_us)
                if statistics.fmean(means_us)
                else 0.0
            ),
        }
    return result


def analyze(
    sqlite_path: Path,
    *,
    graph_id: int | None,
    device: int,
    replay_index: int | None,
    top_n: int,
) -> dict[str, Any]:
    uri = f"file:{sqlite_path.resolve()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        _validate(connection)
        selected_graph = _pick_graph(connection) if graph_id is None else graph_id
        names = {
            int(identifier): str(value)
            for identifier, value in connection.execute("SELECT id, value FROM StringIds")
        }
        events, replay_count, selected_replay = _load_representative(
            connection,
            graph_id=selected_graph,
            device=device,
            requested_replay=replay_index,
        )
        node_stats = _load_node_stats(connection, graph_id=selected_graph)

    by_stream: dict[int, list[Event]] = defaultdict(list)
    for event in events:
        by_stream[event.stream].append(event)

    predecessor: dict[int, Event] = {}
    successor: dict[int, Event] = {}
    for stream_events in by_stream.values():
        ordered = sorted(stream_events, key=lambda event: (event.start, event.end))
        for index, event in enumerate(ordered):
            if index:
                predecessor[event.node] = ordered[index - 1]
            if index + 1 < len(ordered):
                successor[event.node] = ordered[index + 1]

    pair_groups: dict[tuple[str, str], list[dict[str, float | int]]] = defaultdict(list)
    for event in events:
        previous = predecessor.get(event.node)
        if previous is None:
            continue
        previous_name = _concise_name(names[previous.name_id])
        current_name = _concise_name(names[event.name_id])
        pair_groups[(previous_name, current_name)].append(
            {
                "upstream_node": previous.node,
                "downstream_node": event.node,
                "gap_us": (event.start - previous.end) / 1_000.0,
                "upstream_us": float(node_stats[previous.node]["duration_us"]["p50"]),
                "downstream_us": float(node_stats[event.node]["duration_us"]["p50"]),
            }
        )

    pair_rows = []
    for (upstream, downstream), instances in pair_groups.items():
        downstream_us = [float(item["downstream_us"]) for item in instances]
        upstream_us = [float(item["upstream_us"]) for item in instances]
        gaps_us = [float(item["gap_us"]) for item in instances]
        pair_rows.append(
            {
                "upstream": upstream,
                "downstream": downstream,
                "instances_per_replay": len(instances),
                "upstream_total_us_per_replay": sum(upstream_us),
                "downstream_total_us_per_replay": sum(downstream_us),
                "gap_us": _describe(gaps_us),
                "same_stream": True,
                "negative_gap_samples": sum(gap < 0 for gap in gaps_us),
                "dependency_proven_by_trace": False,
                "interpretation": (
                    "repeated temporal adjacency only; source dataflow must prove "
                    "the consumer edge, and negative gaps forbid treating the pair "
                    "as a fully serialized removable span"
                ),
            }
        )
    pair_rows.sort(
        key=lambda row: (
            -float(row["downstream_total_us_per_replay"]),
            -int(row["instances_per_replay"]),
        )
    )

    communication_nodes = []
    context_groups: Counter[tuple[str, ...]] = Counter()
    stream_position: dict[int, tuple[list[Event], int]] = {}
    for stream_events in by_stream.values():
        ordered = sorted(stream_events, key=lambda event: (event.start, event.end))
        for index, event in enumerate(ordered):
            stream_position[event.node] = (ordered, index)

    events_by_end = sorted(events, key=lambda event: event.end)
    for event in events:
        full_name = names[event.name_id]
        if not _is_communication(full_name):
            continue
        ordered, index = stream_position[event.node]
        context = ordered[max(0, index - 4) : min(len(ordered), index + 5)]
        signature = tuple(_concise_name(names[item.name_id]) for item in context)
        context_groups[signature] += 1
        latest_other = None
        for candidate in events_by_end:
            if candidate.end > event.start:
                break
            if candidate.stream != event.stream:
                latest_other = candidate
        stats = node_stats[event.node]
        row: dict[str, Any] = {
            "node": event.node,
            "name": _concise_name(full_name),
            "stream": event.stream,
            "duration_us": stats["duration_us"],
            "rank_max_over_min_mean": stats["rank_max_over_min_mean"],
            "rank_cv_mean": stats["rank_cv_mean"],
            "same_stream_predecessor": (
                _concise_name(names[predecessor[event.node].name_id])
                if event.node in predecessor
                else None
            ),
            "same_stream_successor": (
                _concise_name(names[successor[event.node].name_id])
                if event.node in successor
                else None
            ),
        }
        if latest_other is not None:
            row["latest_other_stream_finisher"] = {
                "name": _concise_name(names[latest_other.name_id]),
                "gap_us": (event.start - latest_other.end) / 1_000.0,
                "warning": "temporal neighbor only; not a proven dependency edge",
            }
        communication_nodes.append(row)
    communication_nodes.sort(
        key=lambda row: (
            -float(row["rank_max_over_min_mean"]),
            -float(row["duration_us"]["p50"]),
        )
    )

    context_rows = [
        {"instances_per_replay": count, "same_stream_context": list(signature)}
        for signature, count in context_groups.most_common(top_n)
    ]

    graph_span_us = (max(event.end for event in events) - min(event.start for event in events)) / 1_000.0
    return {
        "schema_version": 1,
        "sqlite": str(sqlite_path.resolve()),
        "graph_id": selected_graph,
        "representative_device": device,
        "replay_count": replay_count,
        "representative_replay_index": selected_replay,
        "nodes_per_replay": len(events),
        "streams_per_replay": len(by_stream),
        "representative_graph_span_us": graph_span_us,
        "same_stream_fusion_boundaries": pair_rows[:top_n],
        "communication_imbalance_nodes": communication_nodes[:top_n],
        "communication_same_stream_contexts": context_rows,
        "guards": [
            "Only graphId rows are analyzed; capture, warmup and eager kernels are excluded.",
            "Reported-stream adjacency is not a CUDA Graph dependency edge; source dataflow must prove it.",
            "Negative gaps may reflect persistent kernels, programmatic-dependent launch, or profiler timestamp semantics and are not removable idle time.",
            "Cross-stream latest-finisher rows are hypotheses, never dependency proof.",
            "DeepEP kernel duration includes resident waiting; rank imbalance is not automatically removable communication time.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("--graph-id", type=int)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--replay-index", type=int)
    parser.add_argument("--top-n", type=int, default=40)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()
    report = analyze(
        args.sqlite,
        graph_id=args.graph_id,
        device=args.device,
        replay_index=args.replay_index,
        top_n=args.top_n,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    print(rendered, end="")
    if args.output_json is not None:
        args.output_json.write_text(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
