#!/usr/bin/env python3
"""Separate DeepEP collective waiting from the post-arrival critical tail.

The input is an Nsight Systems SQLite export from an SGLang CUDA-graph decode
window.  The analysis associates each rank's DeepEP dispatch kernels with the
corresponding ``cudaGraphLaunch`` call, aligns the two dispatch phases of every
MoE layer, and reports:

* host graph-launch start/end skew;
* first-layer dispatch arrival and completion skew;
* time from the latest rank's arrival to collective completion; and
* the same measurements for all later layers.

Only complete graph replays are retained.  A partial replay at either decode
window boundary is reported and excluded rather than silently shifted into the
ordinal alignment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence


PID_MASK = ~((1 << 24) - 1)
GRAPH_LAUNCH_NAME = "cudaGraphLaunch_v10000"
DISPATCH_NAME_FRAGMENT = "internode_ll::dispatch<"


def _quantile(values: Sequence[float], fraction: float) -> float:
    """Return the R-7/NumPy-linear quantile without a third-party dependency."""

    if not values:
        raise ValueError("quantile requires at least one value")
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("quantile fraction must be in [0, 1]")
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _summary_us(values_ns: Sequence[int | float]) -> dict[str, float | int]:
    values_us = [float(value) / 1_000.0 for value in values_ns]
    if not values_us:
        return {"samples": 0}
    return {
        "samples": len(values_us),
        "mean_us": round(sum(values_us) / len(values_us), 6),
        "p50_us": round(_quantile(values_us, 0.50), 6),
        "p90_us": round(_quantile(values_us, 0.90), 6),
        "p95_us": round(_quantile(values_us, 0.95), 6),
        "p99_us": round(_quantile(values_us, 0.99), 6),
        "max_us": round(max(values_us), 6),
    }


def _pearson(xs: Sequence[int | float], ys: Sequence[int | float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    x_energy = sum((x - x_mean) ** 2 for x in xs)
    y_energy = sum((y - y_mean) ** 2 for y in ys)
    denominator = math.sqrt(x_energy * y_energy)
    if denominator == 0:
        return None
    return round(numerator / denominator, 6)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _table_columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[1]) for row in connection.execute(f"PRAGMA table_info({table})")}


def _validate_schema(connection: sqlite3.Connection) -> None:
    required = {
        "StringIds": {"id", "value"},
        "CUPTI_ACTIVITY_KIND_KERNEL": {
            "start",
            "end",
            "deviceId",
            "globalPid",
            "demangledName",
        },
        "CUPTI_ACTIVITY_KIND_RUNTIME": {
            "start",
            "end",
            "globalTid",
            "nameId",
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
            raise ValueError(f"Nsight SQLite is missing table {table}")
        missing = columns - _table_columns(connection, table)
        if missing:
            raise ValueError(f"{table} is missing columns {sorted(missing)}")


def _string_ids(
    connection: sqlite3.Connection, *, exact: str | None = None, contains: str | None = None
) -> list[int]:
    if (exact is None) == (contains is None):
        raise ValueError("select exactly one StringIds lookup mode")
    if exact is not None:
        rows = connection.execute(
            "SELECT id FROM StringIds WHERE value = ?", (exact,)
        )
    else:
        rows = connection.execute(
            "SELECT id FROM StringIds WHERE value LIKE ?", (f"%{contains}%",)
        )
    return [int(row[0]) for row in rows]


def _placeholders(values: Sequence[Any]) -> str:
    if not values:
        raise ValueError("SQL IN clause cannot be empty")
    return ",".join("?" for _ in values)


def _load_events(
    connection: sqlite3.Connection,
    *,
    decode_start_ns: int,
    decode_end_ns: int,
) -> tuple[
    dict[int, dict[str, int]],
    dict[int, list[tuple[int, int, int]]],
    dict[int, list[tuple[int, int]]],
]:
    dispatch_ids = _string_ids(connection, contains=DISPATCH_NAME_FRAGMENT)
    graph_ids = _string_ids(connection, exact=GRAPH_LAUNCH_NAME)
    if not dispatch_ids:
        raise ValueError(f"no StringIds row contains {DISPATCH_NAME_FRAGMENT!r}")
    if not graph_ids:
        raise ValueError(f"no StringIds row equals {GRAPH_LAUNCH_NAME!r}")

    kernel_query = f"""
        SELECT deviceId, globalPid, start, end, streamId
        FROM CUPTI_ACTIVITY_KIND_KERNEL
        WHERE demangledName IN ({_placeholders(dispatch_ids)})
          AND start >= ? AND end <= ?
        ORDER BY deviceId, start
    """
    kernel_rows = list(
        connection.execute(
            kernel_query, (*dispatch_ids, decode_start_ns, decode_end_ns)
        )
    )
    if not kernel_rows:
        raise ValueError("decode window contains no DeepEP dispatch kernels")

    rank_by_pid: dict[int, dict[str, int]] = {}
    dispatch_by_pid: dict[int, list[tuple[int, int, int]]] = {}
    device_to_pid: dict[int, int] = {}
    for device_id_raw, pid_raw, start_raw, end_raw, stream_raw in kernel_rows:
        device_id = int(device_id_raw)
        pid = int(pid_raw)
        stream = int(stream_raw)
        if device_id in device_to_pid and device_to_pid[device_id] != pid:
            raise ValueError(f"device {device_id} has more than one DeepEP process")
        device_to_pid[device_id] = pid
        dispatch_by_pid.setdefault(pid, []).append(
            (int(start_raw), int(end_raw), stream)
        )

    for rank, device_id in enumerate(sorted(device_to_pid)):
        pid = device_to_pid[device_id]
        rank_by_pid[pid] = {"rank": rank, "device_id": device_id, "pid": pid}

    runtime_query = f"""
        SELECT globalTid, start, end
        FROM CUPTI_ACTIVITY_KIND_RUNTIME
        WHERE nameId IN ({_placeholders(graph_ids)})
          AND start >= ? AND end <= ?
        ORDER BY start
    """
    graph_by_pid: dict[int, list[tuple[int, int]]] = {
        pid: [] for pid in rank_by_pid
    }
    for tid_raw, start_raw, end_raw in connection.execute(
        runtime_query, (*graph_ids, decode_start_ns, decode_end_ns)
    ):
        pid = int(tid_raw) & PID_MASK
        if pid in graph_by_pid:
            graph_by_pid[pid].append((int(start_raw), int(end_raw)))

    missing_graphs = [pid for pid, rows in graph_by_pid.items() if not rows]
    if missing_graphs:
        raise ValueError(f"no cudaGraphLaunch rows for DeepEP pids {missing_graphs}")
    return rank_by_pid, dispatch_by_pid, graph_by_pid


def _load_graph_boundary_events(
    sqlite_path: Path,
    *,
    ordered_pids: Sequence[int],
    graph_by_pid: dict[int, list[tuple[int, int]]],
    grouped_dispatches: dict[int, list[list[tuple[int, int, int]]]],
    complete_indices: Sequence[int],
) -> tuple[
    dict[int, dict[int, tuple[int, int, str]]],
    dict[int, dict[int, tuple[int, int, str]]],
]:
    """Load the first kernel on the dispatch stream and its pre-dispatch predecessor.

    Nsight's kernel table has no index in the exports used here.  A temporary
    boundary table makes SQLite scan the million-row kernel table once instead
    of performing two full scans for every rank/replay boundary.
    """

    entries: dict[int, dict[int, tuple[int, int, str]]] = {
        pid: {} for pid in ordered_pids
    }
    predecessors: dict[int, dict[int, tuple[int, int, str]]] = {
        pid: {} for pid in ordered_pids
    }
    uri = f"file:{sqlite_path.resolve()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        connection.execute(
            """
            CREATE TEMP TABLE graph_boundaries (
                pid INTEGER NOT NULL,
                stream INTEGER NOT NULL,
                graph_index INTEGER NOT NULL,
                api_start INTEGER NOT NULL,
                dispatch_start INTEGER NOT NULL,
                PRIMARY KEY (pid, graph_index)
            ) WITHOUT ROWID
            """
        )
        boundary_rows = []
        for pid in ordered_pids:
            for graph_index in complete_indices:
                boundary_rows.append(
                    (
                        pid,
                        grouped_dispatches[pid][graph_index][0][2],
                        graph_index,
                        graph_by_pid[pid][graph_index][0],
                        grouped_dispatches[pid][graph_index][0][0],
                    )
                )
        connection.executemany(
            "INSERT INTO graph_boundaries VALUES (?, ?, ?, ?, ?)", boundary_rows
        )
        connection.execute(
            "CREATE INDEX graph_boundaries_lookup "
            "ON graph_boundaries(pid, stream, api_start, dispatch_start)"
        )
        current_key: tuple[int, int] | None = None
        first: tuple[int, int, str] | None = None
        last: tuple[int, int, str] | None = None
        query = """
            SELECT b.pid, b.graph_index, k.start, k.end, s.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
            CROSS JOIN graph_boundaries AS b
              ON b.pid = k.globalPid
             AND b.stream = k.streamId
             AND k.start >= b.api_start
             AND k.start < b.dispatch_start
            JOIN StringIds AS s ON s.id = k.demangledName
            ORDER BY b.pid, b.graph_index, k.start
        """
        for pid_raw, graph_index_raw, start_raw, end_raw, name_raw in connection.execute(
            query
        ):
            key = (int(pid_raw), int(graph_index_raw))
            row = (int(start_raw), int(end_raw), str(name_raw))
            if current_key is not None and key != current_key:
                assert first is not None and last is not None
                entries[current_key[0]][current_key[1]] = first
                predecessors[current_key[0]][current_key[1]] = last
                first = None
            if first is None:
                first = row
            last = row
            current_key = key
        if current_key is not None:
            assert first is not None and last is not None
            entries[current_key[0]][current_key[1]] = first
            predecessors[current_key[0]][current_key[1]] = last

    missing = [
        (pid, graph_index)
        for pid in ordered_pids
        for graph_index in complete_indices
        if graph_index not in entries[pid] or graph_index not in predecessors[pid]
    ]
    if missing:
        raise ValueError(f"cannot resolve graph boundaries: {missing[:8]}")
    return entries, predecessors


def _partition_graph_replays(
    dispatches: Sequence[tuple[int, int, int]],
    graph_apis: Sequence[tuple[int, int]],
    *,
    decode_end_ns: int,
) -> tuple[list[list[tuple[int, int, int]]], int]:
    before_first = sum(row[0] < graph_apis[0][0] for row in dispatches)
    groups: list[list[tuple[int, int, int]]] = []
    cursor = before_first
    for index, (api_start, _) in enumerate(graph_apis):
        upper = graph_apis[index + 1][0] if index + 1 < len(graph_apis) else decode_end_ns
        group: list[tuple[int, int, int]] = []
        while cursor < len(dispatches) and dispatches[cursor][0] < upper:
            start, end, stream = dispatches[cursor]
            if start >= api_start:
                group.append((start, end, stream))
            cursor += 1
        groups.append(group)
    return groups, before_first


def _skew(rows: Sequence[Sequence[int]], position: int) -> int:
    values = [row[position] for row in rows]
    return max(values) - min(values)


def _latest_rank(rows: Sequence[Sequence[int]], position: int = 0) -> int:
    return max(range(len(rows)), key=lambda rank: rows[rank][position])


def _phase_metrics(
    aligned: Iterable[Sequence[Sequence[int]]],
) -> dict[str, dict[str, float | int]]:
    groups = list(aligned)
    starts = [_skew(group, 0) for group in groups]
    completions = [_skew(group, 1) for group in groups]
    tails = [max(row[1] for row in group) - max(row[0] for row in group) for group in groups]
    rank_max_durations = [max(row[1] - row[0] for row in group) for group in groups]
    return {
        "start_skew": _summary_us(starts),
        "completion_skew": _summary_us(completions),
        "tail_after_latest_arrival": _summary_us(tails),
        "rank_max_kernel_duration": _summary_us(rank_max_durations),
    }


def analyze(
    sqlite_path: Path,
    *,
    decode_start_ns: int,
    decode_end_ns: int,
    world_size: int,
    layers: int,
    dispatches_per_layer: int,
    period: int,
    label: str | None,
    compute_sha256: bool,
) -> dict[str, Any]:
    if decode_start_ns >= decode_end_ns:
        raise ValueError("decode start must be smaller than decode end")
    if world_size < 2 or layers < 1 or dispatches_per_layer < 1:
        raise ValueError("world size, layers, and dispatches per layer must be positive")
    if period < 1:
        raise ValueError("period must be positive")
    kernels_per_graph = layers * dispatches_per_layer

    uri = f"file:{sqlite_path.resolve()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        _validate_schema(connection)
        rank_by_pid, dispatch_by_pid, graph_by_pid = _load_events(
            connection,
            decode_start_ns=decode_start_ns,
            decode_end_ns=decode_end_ns,
        )

    if len(rank_by_pid) != world_size:
        raise ValueError(
            f"expected {world_size} DeepEP ranks, found {len(rank_by_pid)}"
        )
    ordered_pids = [
        pid for pid, _ in sorted(rank_by_pid.items(), key=lambda item: item[1]["rank"])
    ]
    launch_counts = {len(graph_by_pid[pid]) for pid in ordered_pids}
    if len(launch_counts) != 1:
        raise ValueError(f"cudaGraphLaunch counts differ across ranks: {launch_counts}")
    launch_count = launch_counts.pop()

    grouped: dict[int, list[list[tuple[int, int, int]]]] = {}
    before_first: dict[int, int] = {}
    for pid in ordered_pids:
        grouped[pid], before_first[pid] = _partition_graph_replays(
            dispatch_by_pid[pid], graph_by_pid[pid], decode_end_ns=decode_end_ns
        )

    complete_indices = [
        index
        for index in range(launch_count)
        if all(len(grouped[pid][index]) == kernels_per_graph for pid in ordered_pids)
    ]
    dropped_indices = [index for index in range(launch_count) if index not in complete_indices]
    if not complete_indices:
        counts = {
            str(rank_by_pid[pid]["rank"]): [len(group) for group in grouped[pid]]
            for pid in ordered_pids
        }
        raise ValueError(
            f"no complete {kernels_per_graph}-dispatch graph replay; counts={counts}"
        )

    graph_entries, dispatch_predecessors = _load_graph_boundary_events(
        sqlite_path,
        ordered_pids=ordered_pids,
        graph_by_pid=graph_by_pid,
        grouped_dispatches=grouped,
        complete_indices=complete_indices,
    )

    def aligned_dispatch(graph_index: int, offset: int) -> list[tuple[int, int, int]]:
        return [grouped[pid][graph_index][offset] for pid in ordered_pids]

    api_start_skews: list[int] = []
    api_end_skews: list[int] = []
    api_durations: list[int] = []
    entry_start_skews: list[int] = []
    entry_delay_spreads: list[int] = []
    predecessor_completion_skews: list[int] = []
    phase0_groups: list[list[tuple[int, int, int]]] = []
    phase1_groups: list[list[tuple[int, int, int]]] = []
    later_groups: list[list[tuple[int, int, int]]] = []
    per_graph: list[dict[str, Any]] = []
    for graph_index in complete_indices:
        api_rows = [graph_by_pid[pid][graph_index] for pid in ordered_pids]
        entry_rows_full = [graph_entries[pid][graph_index] for pid in ordered_pids]
        predecessor_rows_full = [
            dispatch_predecessors[pid][graph_index] for pid in ordered_pids
        ]
        entry_rows = [(row[0], row[1]) for row in entry_rows_full]
        predecessor_rows = [(row[0], row[1]) for row in predecessor_rows_full]
        phase0 = aligned_dispatch(graph_index, 0)
        phase1 = aligned_dispatch(graph_index, 1) if kernels_per_graph > 1 else phase0
        api_start_skew = _skew(api_rows, 0)
        api_end_skew = _skew(api_rows, 1)
        entry_start_skew = _skew(entry_rows, 0)
        entry_delays = [
            entry_rows[rank][0] - api_rows[rank][0] for rank in range(world_size)
        ]
        entry_delay_spread = max(entry_delays) - min(entry_delays)
        predecessor_completion_skew = _skew(predecessor_rows, 1)
        phase0_start_skew = _skew(phase0, 0)
        phase0_tail = max(row[1] for row in phase0) - max(row[0] for row in phase0)
        phase1_completion_skew = _skew(phase1, 1)
        phase1_tail = max(row[1] for row in phase1) - max(row[0] for row in phase1)
        api_start_skews.append(api_start_skew)
        api_end_skews.append(api_end_skew)
        api_durations.extend(end - start for start, end in api_rows)
        entry_start_skews.append(entry_start_skew)
        entry_delay_spreads.append(entry_delay_spread)
        predecessor_completion_skews.append(predecessor_completion_skew)
        phase0_groups.append(phase0)
        phase1_groups.append(phase1)
        later_groups.extend(
            aligned_dispatch(graph_index, offset)
            for offset in range(dispatches_per_layer, kernels_per_graph)
        )
        per_graph.append(
            {
                "graph_index": graph_index,
                "api_start_skew_us": round(api_start_skew / 1_000.0, 6),
                "api_end_skew_us": round(api_end_skew / 1_000.0, 6),
                "first_dispatch_stream_kernel_start_skew_us": round(
                    entry_start_skew / 1_000.0, 6
                ),
                "api_to_first_dispatch_stream_kernel_delay_us_by_rank": [
                    round(value / 1_000.0, 6) for value in entry_delays
                ],
                "api_to_first_dispatch_stream_kernel_delay_spread_us": round(
                    entry_delay_spread / 1_000.0, 6
                ),
                "pre_dispatch_predecessor_completion_skew_us": round(
                    predecessor_completion_skew / 1_000.0, 6
                ),
                "layer0_phase0_start_skew_us": round(
                    phase0_start_skew / 1_000.0, 6
                ),
                "layer0_phase0_tail_after_latest_arrival_us": round(
                    phase0_tail / 1_000.0, 6
                ),
                "layer0_phase1_completion_skew_us": round(
                    phase1_completion_skew / 1_000.0, 6
                ),
                "layer0_phase1_tail_after_latest_arrival_us": round(
                    phase1_tail / 1_000.0, 6
                ),
                "latest_api_start_rank": _latest_rank(api_rows, 0),
                "latest_first_dispatch_stream_kernel_start_rank": _latest_rank(
                    entry_rows, 0
                ),
                "latest_layer0_phase0_start_rank": _latest_rank(phase0, 0),
            }
        )

    # Capture/warm-up frequently dominates the first retained replay.  Report both
    # views and use the remaining steady replays for attribution correlations.
    steady_slice = slice(1, None) if len(complete_indices) > 1 else slice(0, None)
    steady_graphs = per_graph[steady_slice]
    api_start_steady = api_start_skews[steady_slice]
    api_end_steady = api_end_skews[steady_slice]
    entry_start_steady = entry_start_skews[steady_slice]
    entry_delay_spread_steady = entry_delay_spreads[steady_slice]
    predecessor_completion_steady = predecessor_completion_skews[steady_slice]
    phase0_start_skews = [_skew(group, 0) for group in phase0_groups]
    phase0_start_steady = phase0_start_skews[steady_slice]
    latest_api_counts = Counter(row["latest_api_start_rank"] for row in steady_graphs)
    latest_dispatch_counts = Counter(
        row["latest_layer0_phase0_start_rank"] for row in steady_graphs
    )
    latest_entry_counts = Counter(
        row["latest_first_dispatch_stream_kernel_start_rank"]
        for row in steady_graphs
    )
    latest_rank_matches = sum(
        row["latest_api_start_rank"] == row["latest_layer0_phase0_start_rank"]
        for row in steady_graphs
    )
    entry_dispatch_rank_matches = sum(
        row["latest_first_dispatch_stream_kernel_start_rank"]
        == row["latest_layer0_phase0_start_rank"]
        for row in steady_graphs
    )

    periodic_rows: dict[str, Any] = {}
    for residue in range(period):
        rows = [row for row in steady_graphs if row["graph_index"] % period == residue]
        periodic_rows[str(residue)] = {
            "samples": len(rows),
            "graph_api_start_skew": _summary_us(
                [int(row["api_start_skew_us"] * 1_000) for row in rows]
            ),
            "first_dispatch_stream_kernel_start_skew": _summary_us(
                [
                    int(row["first_dispatch_stream_kernel_start_skew_us"] * 1_000)
                    for row in rows
                ]
            ),
            "layer0_phase0_start_skew": _summary_us(
                [int(row["layer0_phase0_start_skew_us"] * 1_000) for row in rows]
            ),
            "latest_layer0_phase0_start_rank_counts": {
                str(rank): count
                for rank, count in sorted(
                    Counter(
                        row["latest_layer0_phase0_start_rank"] for row in rows
                    ).items()
                )
            },
        }

    ranks = []
    for pid in ordered_pids:
        identity = rank_by_pid[pid]
        ranks.append(
            {
                **identity,
                "cuda_graph_launch_rows": len(graph_by_pid[pid]),
                "dispatch_kernel_rows": len(dispatch_by_pid[pid]),
                "dispatch_rows_before_first_graph_launch": before_first[pid],
                "dispatch_rows_per_graph_launch": [
                    len(group) for group in grouped[pid]
                ],
            }
        )

    source: dict[str, Any] = {
        "sqlite": str(sqlite_path),
        "size_bytes": sqlite_path.stat().st_size,
    }
    if label:
        source["label"] = label
    if compute_sha256:
        source["sha256"] = _sha256(sqlite_path)

    return {
        "schema_version": 1,
        "kind": "deepep_cuda_graph_arrival_analysis",
        "source": source,
        "contract": {
            "decode_bounds_ns": [decode_start_ns, decode_end_ns],
            "decode_window_ms": round((decode_end_ns - decode_start_ns) / 1e6, 6),
            "world_size": world_size,
            "moe_layers": layers,
            "dispatches_per_layer": dispatches_per_layer,
            "dispatch_kernels_per_graph": kernels_per_graph,
            "periodic_diagnostic_modulus": period,
        },
        "alignment": {
            "cuda_graph_launches_per_rank": launch_count,
            "complete_graph_replays": len(complete_indices),
            "complete_graph_indices": complete_indices,
            "dropped_incomplete_graph_indices": dropped_indices,
            "steady_replays_excluding_first": max(0, len(complete_indices) - 1),
            "ranks": ranks,
        },
        "metrics": {
            "all_complete_graphs": {
                "graph_api_start_skew": _summary_us(api_start_skews),
                "graph_api_end_skew": _summary_us(api_end_skews),
                "graph_api_rank_duration": _summary_us(api_durations),
                "first_dispatch_stream_kernel_start_skew": _summary_us(
                    entry_start_skews
                ),
                "api_to_first_dispatch_stream_kernel_delay_spread": _summary_us(
                    entry_delay_spreads
                ),
                "pre_dispatch_predecessor_completion_skew": _summary_us(
                    predecessor_completion_skews
                ),
                "layer0_phase0": _phase_metrics(phase0_groups),
                "layer0_phase1": _phase_metrics(phase1_groups),
                "later_layers_both_phases": _phase_metrics(later_groups),
            },
            "steady_graphs_excluding_first": {
                "graph_api_start_skew": _summary_us(api_start_steady),
                "graph_api_end_skew": _summary_us(api_end_steady),
                "first_dispatch_stream_kernel_start_skew": _summary_us(
                    entry_start_steady
                ),
                "api_to_first_dispatch_stream_kernel_delay_spread": _summary_us(
                    entry_delay_spread_steady
                ),
                "pre_dispatch_predecessor_completion_skew": _summary_us(
                    predecessor_completion_steady
                ),
                "layer0_phase0": _phase_metrics(phase0_groups[steady_slice]),
                "layer0_phase1": _phase_metrics(phase1_groups[steady_slice]),
                "later_layers_both_phases": _phase_metrics(
                    later_groups[dispatches_per_layer * 0 :]
                    if len(complete_indices) == 1
                    else later_groups[kernels_per_graph - dispatches_per_layer :]
                ),
                "pearson_graph_api_start_vs_layer0_phase0_start_skew": _pearson(
                    api_start_steady, phase0_start_steady
                ),
                "pearson_graph_api_end_vs_layer0_phase0_start_skew": _pearson(
                    api_end_steady, phase0_start_steady
                ),
                "pearson_first_dispatch_stream_kernel_vs_layer0_phase0_start_skew": (
                    _pearson(entry_start_steady, phase0_start_steady)
                ),
                "latest_graph_api_start_rank_counts": {
                    str(rank): latest_api_counts[rank] for rank in sorted(latest_api_counts)
                },
                "latest_layer0_phase0_start_rank_counts": {
                    str(rank): latest_dispatch_counts[rank]
                    for rank in sorted(latest_dispatch_counts)
                },
                "latest_first_dispatch_stream_kernel_start_rank_counts": {
                    str(rank): latest_entry_counts[rank]
                    for rank in sorted(latest_entry_counts)
                },
                "latest_rank_match_count": latest_rank_matches,
                "latest_rank_samples": len(steady_graphs),
                "first_dispatch_stream_kernel_vs_dispatch_latest_rank_match_count": (
                    entry_dispatch_rank_matches
                ),
            },
            "steady_periodic_graph_index": {
                "modulus": period,
                "residues": periodic_rows,
                "guard": (
                    "Graph-index residue is a repeatability diagnostic. It does not "
                    "identify a scheduler cause without an independent unprofiled run."
                ),
            },
        },
        "boundary_sequence": {
            "first_dispatch_stream_kernel_names": sorted(
                {
                    graph_entries[pid][index][2]
                    for pid in ordered_pids
                    for index in complete_indices
                }
            ),
            "immediate_pre_dispatch_kernel_names": sorted(
                {
                    dispatch_predecessors[pid][index][2]
                    for pid in ordered_pids
                    for index in complete_indices
                }
            ),
            "interpretation": (
                "If the first kernel on the dispatch stream already matches first-"
                "dispatch skew, "
                "the intervening router/quant sequence is carrying an entry offset "
                "rather than creating it."
            ),
        },
        "per_graph": per_graph,
        "interpretation_guard": (
            "A collective kernel can remain resident while waiting for another rank. "
            "Summed CUDA duration therefore double-counts wait. Use start skew to "
            "locate arrival imbalance and latest-arrival-to-completion tail to bound "
            "the communication work that can actually shorten the critical path. "
            "Nsight instrumentation can perturb cudaGraphLaunch API duration; API "
            "correlation is attribution evidence, not direct production latency."
        ),
    }


def _self_test() -> None:
    assert _quantile([0, 10], 0.5) == 5
    assert _summary_us([1_000, 3_000])["p50_us"] == 2.0
    assert _pearson([1, 2, 3], [2, 4, 6]) == 1.0
    groups, before = _partition_graph_replays(
        [(5, 6, 9), (11, 12, 9), (12, 13, 9), (21, 22, 9), (22, 23, 9)],
        [(10, 15), (20, 25)],
        decode_end_ns=30,
    )
    assert before == 1
    assert groups == [
        [(11, 12, 9), (12, 13, 9)],
        [(21, 22, 9), (22, 23, 9)],
    ]
    phase = _phase_metrics(
        [[(1_000, 5_000), (3_000, 7_000)], [(10_000, 13_000), (11_000, 14_000)]]
    )
    assert phase["start_skew"]["p50_us"] == 1.5
    assert phase["tail_after_latest_arrival"]["p50_us"] == 3.5


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite", type=Path)
    parser.add_argument("--decode-start-ns", type=int)
    parser.add_argument("--decode-end-ns", type=int)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--layers", type=int, default=75)
    parser.add_argument("--dispatches-per-layer", type=int, default=2)
    parser.add_argument(
        "--period",
        type=int,
        default=4,
        help="group graph ordinals by this modulus to expose periodic skew",
    )
    parser.add_argument("--label")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compute-sha256", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        _self_test()
        print("DeepEP graph-arrival analyzer self-test OK")
        return 0
    for name in ("sqlite", "decode_start_ns", "decode_end_ns"):
        if getattr(args, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required")
    if not args.sqlite.is_file():
        parser.error(f"SQLite file does not exist: {args.sqlite}")

    try:
        result = analyze(
            args.sqlite,
            decode_start_ns=args.decode_start_ns,
            decode_end_ns=args.decode_end_ns,
            world_size=args.world_size,
            layers=args.layers,
            dispatches_per_layer=args.dispatches_per_layer,
            period=args.period,
            label=args.label,
            compute_sha256=args.compute_sha256,
        )
    except (OSError, sqlite3.Error, ValueError) as exc:
        parser.error(str(exc))
    rendered = json.dumps(result, indent=2, sort_keys=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
        print(args.output)
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
