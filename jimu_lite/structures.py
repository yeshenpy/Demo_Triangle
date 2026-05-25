from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from defaults import REPO_ROOT, SUPPORTED_PRESETS, TRIANGLE_ROOF_PRESET


if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jimu_structures


@dataclass(frozen=True)
class LiteStructureSummary:
    preset: str
    canonical_name: str
    floors: int
    extra_floors: int
    shared_walls: int
    exterior_walls: int
    picked_wall_pieces: int


def normalize_supported_preset(preset: str) -> str:
    value = str(preset or "").strip()
    if value not in SUPPORTED_PRESETS:
        raise ValueError(f"unsupported Jimu Lite preset {preset!r}; supported: {', '.join(SUPPORTED_PRESETS)}")
    return value


def structure_summary(preset: str) -> LiteStructureSummary:
    supported = normalize_supported_preset(preset)
    if supported == TRIANGLE_ROOF_PRESET:
        return LiteStructureSummary(
            preset=supported,
            canonical_name="four_wall_triangle_second_layer",
            floors=1,
            extra_floors=0,
            shared_walls=0,
            exterior_walls=4,
            picked_wall_pieces=8,
        )
    layout = jimu_structures.get_structure_layout(supported)
    graph = jimu_structures.assembly_graph_for_layout(layout)
    report = jimu_structures.validate_assembly_graph(graph)
    if not report.ok:
        details = "; ".join(f"{issue.code}: {issue.message}" for issue in report.issues)
        raise ValueError(f"invalid Jimu structure {supported}: {details}")
    counts = jimu_structures.graph_counts(graph)
    return LiteStructureSummary(
        preset=supported,
        canonical_name=layout.name,
        floors=int(counts["floors"]),
        extra_floors=int(counts["extra_floors"]),
        shared_walls=int(counts["shared_walls"]),
        exterior_walls=int(counts["exterior_walls"]),
        picked_wall_pieces=int(counts["shared_walls"]) + int(counts["exterior_walls"]),
    )


def print_structure_summary(preset: str) -> None:
    summary = structure_summary(preset)
    print(
        "[jimu-lite] structure "
        f"preset={summary.preset} canonical={summary.canonical_name} "
        f"floors={summary.floors} extra_floors={summary.extra_floors} "
        f"shared_walls={summary.shared_walls} exterior_walls={summary.exterior_walls} "
        f"picked_wall_pieces={summary.picked_wall_pieces}"
    )
