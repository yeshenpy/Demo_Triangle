from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

import jimu_structures


@dataclass(frozen=True)
class BuildOrderNode:
    role: str
    layer: int
    kind: str
    kind_rank: int
    xy: tuple[float, float]
    dependencies: tuple[str, ...] = ()


@dataclass(frozen=True)
class BuildOrderConfig:
    reference_xy: tuple[float, float]
    distance_policy: str = "far_to_near"


@dataclass(frozen=True)
class BuildOrderEntry:
    index: int
    role: str
    layer: int
    kind: str
    distance: float
    dependencies: tuple[str, ...]


@dataclass(frozen=True)
class BuildOrderIssue:
    severity: str
    code: str
    message: str


@dataclass(frozen=True)
class BuildOrderReport:
    ok: bool
    entries: tuple[BuildOrderEntry, ...]
    issues: tuple[BuildOrderIssue, ...]

    @property
    def roles(self) -> tuple[str, ...]:
        return tuple(entry.role for entry in self.entries)


def normalize_distance_policy(value: str | None) -> str:
    policy = str(value or "far_to_near").strip().lower().replace("-", "_")
    if policy in {"far_to_near", "near_to_far", "shared_first_far_to_near"}:
        return policy
    if policy in {"as_is", "legacy", "none"}:
        return "as_is"
    raise ValueError(f"unknown build distance policy: {value!r}")


def xy_from_pose(T_world_obj: object) -> tuple[float, float]:
    matrix = np.asarray(T_world_obj, dtype=np.float32).reshape(4, 4)
    return (float(matrix[0, 3]), float(matrix[1, 3]))


def nodes_from_assembly_graph(
    graph: jimu_structures.AssemblyGraph,
    *,
    role_xy: Mapping[str, tuple[float, float]] | None = None,
) -> tuple[BuildOrderNode, ...]:
    role_xy = dict(role_xy or {})
    floor_role_by_cell = {floor.cell: floor.role for floor in graph.floors}
    wall_by_signature = {
        _wall_signature(wall): wall
        for wall in graph.walls
    }
    nodes: list[BuildOrderNode] = []
    for floor in graph.floors:
        if floor.is_anchor:
            continue
        nodes.append(
            BuildOrderNode(
                role=floor.role,
                layer=0,
                kind="floor",
                kind_rank=0,
                xy=role_xy.get(floor.role, _cell_xy(floor.cell)),
                dependencies=(),
            )
        )
    for wall in graph.walls:
        deps: list[str] = []
        if int(wall.level) <= 1:
            for cell in wall.cells:
                floor_role = floor_role_by_cell.get(cell)
                if floor_role and floor_role != "floor":
                    deps.append(floor_role)
        else:
            previous = wall_by_signature.get(_wall_signature(wall, level=int(wall.level) - 1))
            if previous is not None:
                deps.append(previous.role)
        nodes.append(
            BuildOrderNode(
                role=wall.role,
                layer=int(wall.level),
                kind=f"{wall.kind}_wall",
                kind_rank=_graph_wall_kind_rank(wall),
                xy=role_xy.get(wall.role, _wall_xy(wall)),
                dependencies=tuple(dict.fromkeys(deps)),
            )
        )
    return tuple(nodes)


def compute_build_order_for_graph(
    graph: jimu_structures.AssemblyGraph,
    config: BuildOrderConfig,
    *,
    role_xy: Mapping[str, tuple[float, float]] | None = None,
    precompleted: set[str] | None = None,
) -> BuildOrderReport:
    completed = {"floor"}
    if precompleted:
        completed.update(precompleted)
    return compute_build_order(
        nodes_from_assembly_graph(graph, role_xy=role_xy),
        config,
        precompleted=completed,
    )


def validate_build_order_nodes(
    nodes: Sequence[BuildOrderNode],
    *,
    precompleted: set[str] | None = None,
) -> tuple[BuildOrderIssue, ...]:
    issues: list[BuildOrderIssue] = []
    completed = set(precompleted or set())
    roles = [str(node.role) for node in nodes]
    role_set = set(roles)
    if len(role_set) != len(roles):
        issues.append(BuildOrderIssue("error", "duplicate_role", "build-order nodes contain duplicate roles"))
    for node in nodes:
        if not np.isfinite(np.asarray(node.xy, dtype=np.float32)).all():
            issues.append(BuildOrderIssue("error", "invalid_xy", f"{node.role}: target xy is not finite"))
        for dep in node.dependencies:
            if dep not in completed and dep not in role_set:
                issues.append(
                    BuildOrderIssue(
                        "error",
                        "missing_dependency",
                        f"{node.role}: dependency {dep!r} is neither precompleted nor a build node",
                    )
                )
    return tuple(issues)


def compute_build_order(
    nodes: Sequence[BuildOrderNode],
    config: BuildOrderConfig,
    *,
    precompleted: set[str] | None = None,
) -> BuildOrderReport:
    policy = normalize_distance_policy(config.distance_policy)
    node_map = {str(node.role): node for node in nodes}
    issues = list(validate_build_order_nodes(tuple(nodes), precompleted=precompleted))
    if any(issue.severity == "error" for issue in issues):
        return BuildOrderReport(ok=False, entries=(), issues=tuple(issues))
    if policy == "as_is":
        entries = tuple(
            _entry_for_node(index, node, config.reference_xy)
            for index, node in enumerate(nodes, start=1)
        )
        return BuildOrderReport(ok=True, entries=entries, issues=tuple(issues))

    completed = set(precompleted or set())
    remaining = set(node_map)
    ordered: list[BuildOrderEntry] = []

    while remaining:
        ready_roles = [
            role
            for role in remaining
            if set(node_map[role].dependencies).issubset(completed)
        ]
        if not ready_roles:
            unresolved = {
                role: tuple(dep for dep in node_map[role].dependencies if dep not in completed)
                for role in sorted(remaining)
            }
            issues.append(
                BuildOrderIssue(
                    "error",
                    "dependency_cycle",
                    f"no build-order node is ready; unresolved dependencies={unresolved}",
                )
            )
            return BuildOrderReport(ok=False, entries=tuple(ordered), issues=tuple(issues))
        shared_refs_by_layer = _shared_references_by_layer(node_map.values())
        ready_roles.sort(key=lambda role: _sort_key(node_map[role], config, policy, shared_refs_by_layer))
        chosen_role = ready_roles[0]
        chosen_node = node_map[chosen_role]
        ordered.append(_entry_for_node(len(ordered) + 1, chosen_node, config.reference_xy))
        remaining.remove(chosen_role)
        completed.add(chosen_role)

    return BuildOrderReport(ok=True, entries=tuple(ordered), issues=tuple(issues))


def explain_build_order(report: BuildOrderReport, config: BuildOrderConfig) -> str:
    lines = [
        (
            f"[build-order] reference_xy="
            f"({float(config.reference_xy[0]):.4f}, {float(config.reference_xy[1]):.4f}), "
            f"policy={normalize_distance_policy(config.distance_policy)}, ok={report.ok}"
        )
    ]
    for issue in report.issues:
        lines.append(f"[build-order] {issue.severity} {issue.code}: {issue.message}")
    for entry in report.entries:
        deps = ",".join(entry.dependencies) if entry.dependencies else "-"
        lines.append(
            f"[build-order] {entry.index:02d} layer={entry.layer} "
            f"dist={entry.distance:.4f} kind={entry.kind} role={entry.role} deps={deps}"
        )
    return "\n".join(lines)


def _sort_key(
    node: BuildOrderNode,
    config: BuildOrderConfig,
    policy: str,
    shared_refs_by_layer: Mapping[int, tuple[tuple[float, float], ...]],
) -> tuple[float, float, float, str]:
    distance = _distance(node.xy, config.reference_xy)
    distance_key = -distance if policy in {"far_to_near", "shared_first_far_to_near"} else distance
    if policy == "shared_first_far_to_near":
        kind_priority = 0.0 if str(node.kind) == "shared_wall" else 1.0
        return (float(node.layer), kind_priority, float(distance_key), float(node.kind_rank), str(node.role))
    return (float(node.layer), float(distance_key), float(node.kind_rank), str(node.role))


def _shared_references_by_layer(nodes: Sequence[BuildOrderNode]) -> dict[int, tuple[tuple[float, float], ...]]:
    refs: dict[int, list[tuple[float, float]]] = {}
    for node in nodes:
        if str(node.kind) == "shared_wall":
            refs.setdefault(int(node.layer), []).append(tuple(node.xy))
    return {layer: tuple(values) for layer, values in refs.items()}


def _entry_for_node(
    index: int,
    node: BuildOrderNode,
    reference_xy: tuple[float, float],
) -> BuildOrderEntry:
    return BuildOrderEntry(
        index=int(index),
        role=str(node.role),
        layer=int(node.layer),
        kind=str(node.kind),
        distance=_distance(node.xy, reference_xy),
        dependencies=tuple(str(dep) for dep in node.dependencies),
    )


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return float(((float(a[0]) - float(b[0])) ** 2 + (float(a[1]) - float(b[1])) ** 2) ** 0.5)


def _cell_xy(cell: jimu_structures.Cell) -> tuple[float, float]:
    return (float(cell[0]), float(cell[1]))


def _wall_xy(wall: jimu_structures.WallEdge) -> tuple[float, float]:
    xs = [float(cell[0]) for cell in wall.cells]
    ys = [float(cell[1]) for cell in wall.cells]
    if not xs:
        return (0.0, 0.0)
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def _graph_wall_kind_rank(wall: jimu_structures.WallEdge) -> int:
    if wall.kind == "shared":
        return 0
    if wall.side in {"left", "right"}:
        return 1
    if wall.side in {"front", "back"}:
        return 2
    return 3


def _wall_signature(
    wall: jimu_structures.WallEdge,
    *,
    level: int | None = None,
) -> tuple[str, tuple[jimu_structures.Cell, ...], str, str, int]:
    return (
        str(wall.kind),
        tuple(wall.cells),
        str(wall.axis),
        str(wall.side),
        int(wall.level if level is None else level),
    )
