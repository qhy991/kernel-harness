"""Load the immutable GLM-5.2 / DeepSeek-V4-Pro operator catalog."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping


_VALID_STATUSES = frozenset({"replayable", "unaligned", "mapping_only"})
_VALID_REFERENCE_KINDS = frozenset({"direct", "paged_fixture"})
_VALID_CALL_KINDS = frozenset({"return", "inplace"})


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


@dataclass(frozen=True)
class FixtureSource:
    repo: str
    commit: str
    path: str
    adapter: str


@dataclass(frozen=True)
class ReferenceContract:
    kind: str
    sglang_owner: str
    sglang_symbol: str
    call_kind: str
    fixture_source: FixtureSource
    layout_contract: str
    alignment: str


@dataclass(frozen=True)
class OperatorEntry:
    id: str
    model: str
    operator: str
    family: str
    phase_modes: tuple[str, ...]
    dispatch: str
    status: str
    b200_support: bool
    b300_support: bool
    shapes: Mapping[str, Any]
    reference: ReferenceContract | None


def _catalog_path() -> Path:
    return Path(__file__).with_name("catalog.json")


def _parse_reference(
    raw: Mapping[str, Any] | None,
    sources: Mapping[str, Mapping[str, Any]],
    status: str,
) -> ReferenceContract | None:
    if raw is None:
        if status != "mapping_only":
            raise ValueError("runnable catalog entry is missing reference")
        return None
    if status == "mapping_only":
        raise ValueError("mapping_only catalog entry must not define reference")
    source_name = raw["fixture_source"]
    source = sources[source_name]
    reference = ReferenceContract(
        kind=raw["kind"],
        sglang_owner=raw["sglang_owner"],
        sglang_symbol=raw["sglang_symbol"],
        call_kind=raw["call_kind"],
        fixture_source=FixtureSource(**source),
        layout_contract=raw["layout_contract"],
        alignment=status,
    )
    if reference.kind not in _VALID_REFERENCE_KINDS:
        raise ValueError(f"invalid reference kind: {reference.kind}")
    if reference.call_kind not in _VALID_CALL_KINDS:
        raise ValueError(f"invalid call kind: {reference.call_kind}")
    if not reference.sglang_owner.startswith("python/sglang/"):
        raise ValueError(f"reference owner is not an SGLang source path: {reference.sglang_owner}")
    if not reference.sglang_symbol or not reference.layout_contract:
        raise ValueError("reference must name a production symbol and layout contract")
    return reference


@lru_cache(maxsize=1)
def load_catalog() -> tuple[OperatorEntry, ...]:
    """Return every source workbook operator exactly once, with immutable metadata."""
    raw = json.loads(_catalog_path().read_text(encoding="utf-8"))
    sources = raw["fixture_sources"]
    shape_sets = raw["shape_sets"]
    models = raw["models"]
    entries: list[OperatorEntry] = []
    ids: set[str] = set()
    for item in raw["entries"]:
        status = item["status"]
        if status not in _VALID_STATUSES:
            raise ValueError(f"invalid status: {status}")
        entry_id = item["id"]
        if entry_id in ids:
            raise ValueError(f"duplicate catalog id: {entry_id}")
        ids.add(entry_id)
        model = item["model"]
        if model not in models:
            raise ValueError(f"unknown model: {model}")
        shape_set = item["shape_set"]
        if shape_set not in shape_sets:
            raise ValueError(f"unknown shape set: {shape_set}")
        shapes = _freeze(
            {
                "axes": shape_sets[shape_set],
                "parameters": item["shape_params"],
                "model": models[model],
            }
        )
        entries.append(
            OperatorEntry(
                id=entry_id,
                model=model,
                operator=item["operator"],
                family=item["family"],
                phase_modes=tuple(item["phase_modes"]),
                dispatch=item["dispatch"],
                status=status,
                b200_support=item["b200_support"],
                b300_support=item["b300_support"],
                shapes=shapes,
                reference=_parse_reference(item.get("reference"), sources, status),
            )
        )
    return tuple(entries)
