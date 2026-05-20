from __future__ import annotations

from dataclasses import dataclass
import re

Cell = tuple[int, int]
Layout = tuple[int, tuple[Cell, ...]]
SIDES: tuple[str, ...] = ("right", "back", "left", "front")
SIDE_TO_NEIGHBOR: dict[str, Cell] = {
    "right": (-1, 0),
    "left": (1, 0),
    "back": (0, 1),
    "front": (0, -1),
}
OPPOSITE_SIDE: dict[str, str] = {
    "right": "left",
    "left": "right",
    "back": "front",
    "front": "back",
}


@dataclass(frozen=True)
class ScriptedPreemptPolicy:
    min_layer: int = 3
    after_cycle: int = 0


@dataclass(frozen=True)
class StructureLayout:
    name: str
    layers: int
    cells: tuple[Cell, ...]
    label: str
    description: str
    aliases: tuple[str, ...] = ()
    scripted_preempt: ScriptedPreemptPolicy = ScriptedPreemptPolicy()


@dataclass(frozen=True)
class FloorNode:
    cell: Cell
    role: str
    is_anchor: bool


@dataclass(frozen=True)
class WallEdge:
    key: str
    kind: str
    cells: tuple[Cell, ...]
    axis: str
    side: str
    level: int
    role: str


@dataclass(frozen=True)
class AssemblyGraph:
    name: str
    layers: int
    cells: tuple[Cell, ...]
    floors: tuple[FloorNode, ...]
    walls: tuple[WallEdge, ...]


@dataclass(frozen=True)
class AssemblyValidationIssue:
    severity: str
    code: str
    message: str


@dataclass(frozen=True)
class AssemblyValidationReport:
    ok: bool
    graph_name: str
    issues: tuple[AssemblyValidationIssue, ...]
    counts: dict[str, int]


STRUCTURE_LAYOUTS: dict[str, StructureLayout] = {
    "layer1_single_room": StructureLayout(
        name="layer1_single_room",
        layers=1,
        cells=((0, 0),),
        label="1F single room",
        description="One room on one layer.",
    ),
    "layer1_two_room_row": StructureLayout(
        name="layer1_two_room_row",
        layers=1,
        cells=((0, 0), (1, 0)),
        label="1F two-room row",
        description="Two rooms placed side by side on one layer.",
        scripted_preempt=ScriptedPreemptPolicy(min_layer=1, after_cycle=4),
    ),
    "layer1_three_room_l": StructureLayout(
        name="layer1_three_room_l",
        layers=1,
        cells=((0, 0), (1, 0), (2, 0)),
        label="1F three-room row",
        description="Three rooms in a row on one layer.",
        aliases=("layer1_three_room_row",),
        scripted_preempt=ScriptedPreemptPolicy(min_layer=1, after_cycle=4),
    ),
    "layer1_four_room_square": StructureLayout(
        name="layer1_four_room_square",
        layers=1,
        cells=((0, 0), (1, 0), (2, 0), (1, -1)),
        label="1F four-room T",
        description="Three rooms in a row with one extra room in front of the middle room.",
        aliases=("layer1_four_room_t",),
        scripted_preempt=ScriptedPreemptPolicy(min_layer=1, after_cycle=4),
    ),
    "layer1_five_room_snake": StructureLayout(
        name="layer1_five_room_snake",
        layers=1,
        cells=((0, 0), (1, 0), (2, 0), (1, -1), (1, 1)),
        label="1F five-room extended T",
        description="Three rooms in a row, one in front of the middle room, and one behind it.",
        aliases=("layer1_five_room_cross", "layer1_five_room_extended_t"),
        scripted_preempt=ScriptedPreemptPolicy(min_layer=1, after_cycle=4),
    ),
    "layer2_single_room": StructureLayout(
        name="layer2_single_room",
        layers=2,
        cells=((0, 0),),
        label="2F single room",
        description="One room stacked to two layers.",
    ),
    "layer2_two_room_row": StructureLayout(
        name="layer2_two_room_row",
        layers=2,
        cells=((0, 0), (1, 0)),
        label="2F two-room row",
        description="Two side-by-side rooms stacked to two layers.",
    ),
    "layer2_three_room_l": StructureLayout(
        name="layer2_three_room_l",
        layers=2,
        cells=((0, 0), (1, 0), (0, -1)),
        label="2F three-room L",
        description="An L-shaped two-layer three-room layout.",
    ),
    "layer2_four_room_square": StructureLayout(
        name="layer2_four_room_square",
        layers=2,
        cells=((0, 0), (1, 0), (0, -1), (1, -1)),
        label="2F four-room block",
        description="A compact two-by-two two-layer four-room layout.",
    ),
    "layer2_five_room_snake": StructureLayout(
        name="layer2_five_room_snake",
        layers=2,
        cells=((0, 0), (1, 0), (0, -1), (1, -1), (1, 1)),
        label="2F five-room wing",
        description="A two-layer five-room layout with a compact block and an added wing room.",
        aliases=("layer2_five_room_wing",),
        scripted_preempt=ScriptedPreemptPolicy(min_layer=2, after_cycle=0),
    ),
    "layer3_single_room": StructureLayout(
        name="layer3_single_room",
        layers=3,
        cells=((0, 0),),
        label="3F single room",
        description="One room stacked to three layers.",
    ),
    "layer3_two_room_row": StructureLayout(
        name="layer3_two_room_row",
        layers=3,
        cells=((0, 0), (1, 0)),
        label="3F two-room row",
        description="Two side-by-side rooms stacked to three layers.",
    ),
    "layer3_three_room_l": StructureLayout(
        name="layer3_three_room_l",
        layers=3,
        cells=((0, 0), (1, 0), (0, -1)),
        label="3F three-room L",
        description="An L-shaped three-layer three-room layout.",
    ),
    "layer3_four_room_square": StructureLayout(
        name="layer3_four_room_square",
        layers=3,
        cells=((0, 0), (1, 0), (0, -1), (1, -1)),
        label="3F four-room block",
        description="A compact two-by-two three-layer four-room layout.",
    ),
    "layer3_five_room_snake": StructureLayout(
        name="layer3_five_room_snake",
        layers=3,
        cells=((0, 0), (1, 0), (0, -1), (1, -1), (1, 1)),
        label="3F five-room wing",
        description="A three-layer five-room layout with a compact block and an added wing room.",
        aliases=("layer3_five_room_wing",),
        scripted_preempt=ScriptedPreemptPolicy(min_layer=2, after_cycle=0),
    ),
}


STRUCTURE_ALIASES: dict[str, str] = {
    layout.name: layout.name
    for layout in STRUCTURE_LAYOUTS.values()
}
for layout in STRUCTURE_LAYOUTS.values():
    for alias in layout.aliases:
        STRUCTURE_ALIASES[alias] = layout.name


STRUCTURE_PRESET_CHOICES: tuple[str, ...] = tuple(
    item
    for layout in STRUCTURE_LAYOUTS.values()
    for item in (layout.name, *layout.aliases)
)
CUSTOM_ROOM_GRID_PRESET = "custom_room_grid"
CUSTOM_STRUCTURE_PRESET_CHOICES = (*STRUCTURE_PRESET_CHOICES, CUSTOM_ROOM_GRID_PRESET)


def normalize_structure_preset(name: str | None) -> str:
    preset = str(name or "four_wall").strip().lower().replace("-", "_")
    return STRUCTURE_ALIASES.get(preset, preset)


def is_layer_structure_preset(name: str | None) -> bool:
    return normalize_structure_preset(name) in STRUCTURE_LAYOUTS


def get_structure_layout(name: str | None) -> StructureLayout:
    preset = normalize_structure_preset(name)
    try:
        return STRUCTURE_LAYOUTS[preset]
    except KeyError as exc:
        raise ValueError(f"unknown Jimu layer structure preset: {name!r}") from exc


def sanitize_structure_name(name: str | None, *, default: str = CUSTOM_ROOM_GRID_PRESET) -> str:
    value = str(name or default).strip().lower().replace("-", "_")
    value = re.sub(r"[^a-z0-9_]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value or default


def parse_room_cells(value: str | None) -> tuple[Cell, ...]:
    text = str(value or "").strip()
    if not text:
        raise ValueError("custom room cells are required, for example: 0,0;1,0;0,-1")
    cells: list[Cell] = []
    seen: set[Cell] = set()
    for item in re.split(r"[;\s]+", text):
        if not item:
            continue
        parts = item.split(",")
        if len(parts) != 2:
            raise ValueError(f"invalid room cell {item!r}; expected x,z")
        try:
            cell = (int(parts[0]), int(parts[1]))
        except ValueError as exc:
            raise ValueError(f"invalid integer room cell {item!r}") from exc
        if cell in seen:
            raise ValueError(f"duplicate room cell: {cell}")
        seen.add(cell)
        cells.append(cell)
    if not cells:
        raise ValueError("custom room cells are empty")
    result = tuple(cells)
    validate_room_grid(result)
    return result


def validate_room_grid(cells: tuple[Cell, ...]) -> None:
    built: set[Cell] = set()
    for index, cell in enumerate(cells):
        if index > 0 and len(room_grid_new_sides(cell, built)) == 4:
            raise ValueError(f"room cell {cell} is disconnected from earlier cells: {cells}")
        built.add(cell)


def make_custom_layout(
    *,
    name: str | None,
    layers: int,
    cells: tuple[Cell, ...],
    label: str | None = None,
    description: str | None = None,
) -> StructureLayout:
    layer_count = int(layers)
    if layer_count < 1 or layer_count > 4:
        raise ValueError(f"custom structure layers must be in [1, 4], got {layers!r}")
    validate_room_grid(cells)
    structure_name = sanitize_structure_name(name)
    preempt = ScriptedPreemptPolicy()
    if layer_count == 1 and len(cells) > 1:
        preempt = ScriptedPreemptPolicy(min_layer=1, after_cycle=4)
    elif layer_count >= 2 and len(cells) >= 5:
        preempt = ScriptedPreemptPolicy(min_layer=2, after_cycle=0)
    return StructureLayout(
        name=structure_name,
        layers=layer_count,
        cells=tuple(cells),
        label=label or f"custom {layer_count}F room grid",
        description=description or "Custom room grid generated from CLI cells.",
        scripted_preempt=preempt,
    )


def layer_structure_layout_map() -> dict[str, Layout]:
    return {name: (layout.layers, layout.cells) for name, layout in STRUCTURE_LAYOUTS.items()}


def coord_token(value: int) -> str:
    value = int(value)
    if value < 0:
        return f"n{abs(value)}"
    return f"p{value}"


def cell_token(cell: Cell) -> str:
    return f"x{coord_token(cell[0])}_z{coord_token(cell[1])}"


def floor_role_name(name: str, cell: Cell, *, is_anchor: bool = False) -> str:
    if is_anchor:
        return "floor"
    return f"{name}_floor_{cell_token(cell)}"


def exterior_wall_role_name(name: str, cell: Cell, side: str, level: int) -> str:
    return f"{name}_wall_ext_{cell_token(cell)}_{side}_l{int(level)}"


def shared_wall_role_name(name: str, cell_a: Cell, cell_b: Cell, axis: str, level: int) -> str:
    a, b = sorted((cell_a, cell_b))
    return f"{name}_wall_shared_{cell_token(a)}_{cell_token(b)}_{axis}_l{int(level)}"


def _shared_edge_key(cell_a: Cell, cell_b: Cell, axis: str, level: int) -> str:
    a, b = sorted((cell_a, cell_b))
    return f"shared:{cell_token(a)}:{cell_token(b)}:{axis}:l{int(level)}"


def _exterior_edge_key(cell: Cell, side: str, level: int) -> str:
    return f"exterior:{cell_token(cell)}:{side}:l{int(level)}"


def _edge_axis_for_side(side: str) -> str:
    if side in {"right", "left"}:
        return "x"
    if side in {"back", "front"}:
        return "z"
    raise ValueError(f"unknown wall side: {side!r}")


def build_assembly_graph(name: str, *, layers: int, cells: tuple[Cell, ...]) -> AssemblyGraph:
    layer_count = int(layers)
    if layer_count < 1 or layer_count > 4:
        raise ValueError(f"structure layers must be in [1, 4], got {layers!r}")
    validate_room_grid(cells)
    cell_set = set(cells)
    floors = tuple(
        FloorNode(
            cell=cell,
            role=floor_role_name(name, cell, is_anchor=(index == 0)),
            is_anchor=(index == 0),
        )
        for index, cell in enumerate(cells)
    )
    base_edges: list[tuple[str, tuple[Cell, ...], str, str]] = []
    seen_shared: set[tuple[Cell, Cell]] = set()
    for cell in cells:
        ix, iz = cell
        for side in SIDES:
            dx, dz = SIDE_TO_NEIGHBOR[side]
            neighbor = (ix + dx, iz + dz)
            axis = _edge_axis_for_side(side)
            if neighbor not in cell_set:
                base_edges.append(("exterior", (cell,), axis, side))
                continue
            pair = tuple(sorted((cell, neighbor)))
            if pair in seen_shared:
                continue
            seen_shared.add(pair)
            base_edges.append(("shared", pair, axis, side))

    walls: list[WallEdge] = []
    for level in range(1, layer_count + 1):
        for kind, edge_cells, axis, side in base_edges:
            if kind == "shared":
                role = shared_wall_role_name(name, edge_cells[0], edge_cells[1], axis, level)
                key = _shared_edge_key(edge_cells[0], edge_cells[1], axis, level)
            else:
                role = exterior_wall_role_name(name, edge_cells[0], side, level)
                key = _exterior_edge_key(edge_cells[0], side, level)
            walls.append(
                WallEdge(
                    key=key,
                    kind=kind,
                    cells=tuple(edge_cells),
                    axis=axis,
                    side=side,
                    level=level,
                    role=role,
                )
            )
    graph = AssemblyGraph(
        name=name,
        layers=layer_count,
        cells=tuple(cells),
        floors=floors,
        walls=tuple(walls),
    )
    return require_valid_assembly_graph(graph)


def assembly_graph_for_layout(layout: StructureLayout) -> AssemblyGraph:
    return build_assembly_graph(layout.name, layers=layout.layers, cells=layout.cells)


def graph_pick_roles(graph: AssemblyGraph) -> tuple[str, ...]:
    roles: list[str] = []
    roles.extend(floor.role for floor in graph.floors if not floor.is_anchor)
    for level in range(1, int(graph.layers) + 1):
        roles.extend(wall.role for wall in graph.walls if wall.level == level and wall.kind == "shared")
        roles.extend(wall.role for wall in graph.walls if wall.level == level and wall.kind == "exterior")
    return tuple(roles)


def require_valid_assembly_graph(graph: AssemblyGraph, *, max_pick_pieces: int | None = None) -> AssemblyGraph:
    report = validate_assembly_graph(graph, max_pick_pieces=max_pick_pieces)
    if report.ok:
        return graph
    details = "; ".join(f"{issue.code}: {issue.message}" for issue in report.issues if issue.severity == "error")
    raise ValueError(f"invalid Jimu assembly graph {graph.name}: {details}")


def graph_counts(graph: AssemblyGraph) -> dict[str, int]:
    shared = sum(1 for wall in graph.walls if wall.level == 1 and wall.kind == "shared")
    exterior = sum(1 for wall in graph.walls if wall.level == 1 and wall.kind == "exterior")
    return {
        "floors": len(graph.floors),
        "extra_floors": sum(1 for floor in graph.floors if not floor.is_anchor),
        "shared_walls": shared,
        "exterior_walls": exterior,
        "picked_pieces": len(graph_pick_roles(graph)),
    }


def expected_wall_counts(cells: tuple[Cell, ...]) -> dict[str, int]:
    cell_set = set(cells)
    adjacency_edges: set[tuple[Cell, Cell]] = set()
    exterior_count = 0
    for cell in cells:
        ix, iz = cell
        for dx, dz in SIDE_TO_NEIGHBOR.values():
            neighbor = (ix + dx, iz + dz)
            if neighbor in cell_set:
                adjacency_edges.add(tuple(sorted((cell, neighbor))))
            else:
                exterior_count += 1
    return {
        "shared_walls": len(adjacency_edges),
        "exterior_walls": exterior_count,
    }


def validate_assembly_graph(graph: AssemblyGraph, *, max_pick_pieces: int | None = None) -> AssemblyValidationReport:
    issues: list[AssemblyValidationIssue] = []

    def add(severity: str, code: str, message: str) -> None:
        issues.append(AssemblyValidationIssue(severity=severity, code=code, message=message))

    if not graph.cells:
        add("error", "empty_cells", "assembly graph has no floor cells")
    if len(set(graph.cells)) != len(graph.cells):
        add("error", "duplicate_cells", f"assembly graph has duplicate floor cells: {graph.cells}")
    try:
        validate_room_grid(graph.cells)
    except Exception as exc:
        add("error", "disconnected_cells", str(exc))

    anchor_floors = [floor for floor in graph.floors if floor.is_anchor]
    if len(anchor_floors) != 1:
        add("error", "anchor_floor_count", f"expected exactly one anchor floor, got {len(anchor_floors)}")
    elif anchor_floors[0].role != "floor":
        add("error", "anchor_floor_role", f"anchor floor role must be 'floor', got {anchor_floors[0].role!r}")

    floor_cells = tuple(floor.cell for floor in graph.floors)
    if floor_cells != graph.cells:
        add("error", "floor_cell_order", f"floor nodes do not match graph cells: floors={floor_cells}, cells={graph.cells}")

    expected = expected_wall_counts(graph.cells)
    counts = graph_counts(graph)
    if counts["shared_walls"] != expected["shared_walls"]:
        add(
            "error",
            "shared_wall_count",
            f"expected {expected['shared_walls']} first-layer shared wall(s), got {counts['shared_walls']}",
        )
    if counts["exterior_walls"] != expected["exterior_walls"]:
        add(
            "error",
            "exterior_wall_count",
            f"expected {expected['exterior_walls']} first-layer exterior wall(s), got {counts['exterior_walls']}",
        )

    role_names = graph_pick_roles(graph)
    if len(set(role_names)) != len(role_names):
        add("error", "duplicate_roles", "pick role list contains duplicate role names")
    if max_pick_pieces is not None and len(role_names) > int(max_pick_pieces):
        add("warning", "pick_piece_budget", f"pick roles {len(role_names)} exceed budget {int(max_pick_pieces)}")

    first_layer_edge_keys = [wall.key for wall in graph.walls if int(wall.level) == 1]
    if len(set(first_layer_edge_keys)) != len(first_layer_edge_keys):
        add("error", "duplicate_wall_edges", "first-layer wall edge keys contain duplicates")

    cell_set = set(graph.cells)
    for wall in graph.walls:
        if wall.kind not in {"shared", "exterior"}:
            add("error", "invalid_wall_kind", f"{wall.role}: invalid wall kind {wall.kind!r}")
        if int(wall.level) < 1 or int(wall.level) > int(graph.layers):
            add("error", "invalid_wall_level", f"{wall.role}: level {wall.level} outside graph layers {graph.layers}")
        if wall.kind == "shared":
            if len(wall.cells) != 2:
                add("error", "shared_wall_cells", f"{wall.role}: shared wall must reference exactly two cells")
                continue
            a, b = wall.cells
            if a not in cell_set or b not in cell_set:
                add("error", "shared_wall_unknown_cell", f"{wall.role}: shared wall references a missing cell")
                continue
            dist = abs(int(a[0]) - int(b[0])) + abs(int(a[1]) - int(b[1]))
            if dist != 1:
                add("error", "shared_wall_nonadjacent", f"{wall.role}: shared cells are not grid-adjacent: {wall.cells}")
            expected_axis = "x" if int(a[0]) != int(b[0]) else "z"
            if wall.axis != expected_axis:
                add("error", "shared_wall_axis", f"{wall.role}: expected axis {expected_axis!r}, got {wall.axis!r}")
        else:
            if len(wall.cells) != 1:
                add("error", "exterior_wall_cells", f"{wall.role}: exterior wall must reference exactly one cell")
                continue
            cell = wall.cells[0]
            if cell not in cell_set:
                add("error", "exterior_wall_unknown_cell", f"{wall.role}: exterior wall references a missing cell")
                continue
            dx, dz = SIDE_TO_NEIGHBOR.get(wall.side, (999, 999))
            if (int(cell[0]) + dx, int(cell[1]) + dz) in cell_set:
                add("error", "exterior_wall_has_neighbor", f"{wall.role}: exterior wall side has a neighboring cell")

    ok = not any(issue.severity == "error" for issue in issues)
    return AssemblyValidationReport(
        ok=ok,
        graph_name=graph.name,
        issues=tuple(issues),
        counts=counts,
    )


def room_grid_new_sides(cell: Cell, built_cells: set[Cell]) -> tuple[str, ...]:
    ix, iz = cell
    sides = ["right", "back", "left", "front"]
    if (ix - 1, iz) in built_cells:
        sides.remove("right")
    if (ix + 1, iz) in built_cells:
        sides.remove("left")
    if (ix, iz - 1) in built_cells:
        sides.remove("front")
    if (ix, iz + 1) in built_cells:
        sides.remove("back")
    return tuple(sides)


def room_grid_roles(name: str, *, layers: int, cells: tuple[Cell, ...]) -> tuple[str, ...]:
    graph = build_assembly_graph(name, layers=layers, cells=cells)
    return graph_pick_roles(graph)


def layer_structure_pick_roles(name: str | None) -> tuple[str, ...]:
    layout = get_structure_layout(name)
    return room_grid_roles(layout.name, layers=layout.layers, cells=layout.cells)


def scripted_preempt_policy(name: str | None) -> ScriptedPreemptPolicy:
    if not is_layer_structure_preset(name):
        return ScriptedPreemptPolicy()
    return get_structure_layout(name).scripted_preempt
