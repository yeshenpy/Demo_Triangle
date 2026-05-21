from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import jimu_structures


ROOT = Path(__file__).resolve().parent
DEFAULT_PYTHON = Path(os.environ.get("JIMU_PYTHON", sys.executable))
DEFAULT_CUROBO_ROOT = Path(
    os.environ.get(
        "CUROBO_ROOT",
        r"C:\Users\Administrator\Documents\New project\Beta_demo_v1_1\repro\curobo_snapshot",
    )
)
DEFAULT_PORTABLE_REPRO_DIR = Path(
    os.environ.get(
        "JIMU_PORTABLE_REPRO_DIR",
        r"D:\Lite\jimu_four_wall_portable_full_bundle_20260517_232909\Beta_demo-codex-v0.9\jimu_portable_repro",
    )
)
DEFAULT_RM75_URDF = (
    DEFAULT_PORTABLE_REPRO_DIR
    / "maniskill_env"
    / "mani_skill"
    / "assets"
    / "robots"
    / "RM75_gripper"
    / "RM75-B"
    / "urdf"
    / "RM75-B.urdf"
)
DEFAULT_RM75_ASSET_ROOT = DEFAULT_RM75_URDF.parent.parent
PORTABLE_PICK_TASK_REL = Path(
    "maniskill_env/mani_skill/envs/tasks/digital_twins/so101_arm_with_two_cameras/pick_jiaobang.py"
)
LEGACY_STRUCTURE_CHOICES = ("two_room_first_layer", "tower_two_layer", "two_room_two_layer", "tower_three_layer")
STRUCTURE_PRESET_CHOICES = ("four_wall", *jimu_structures.STRUCTURE_PRESET_CHOICES, *LEGACY_STRUCTURE_CHOICES)


@dataclass(frozen=True)
class RuntimeAssets:
    portable_repro: Path
    mesh: Path
    mesh_scale: float
    camera: Path
    run_dir: Path


@dataclass(frozen=True)
class RuntimeFiles:
    root: Path
    scene_json: Path
    curobo_urdf: Path
    curobo_robot_cfg: Path


@dataclass(frozen=True)
class StructurePreset:
    name: str
    pick_roles: tuple[str, ...]
    custom_layout: jimu_structures.StructureLayout | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Jimu first-layer four-wall task.")
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--curobo-root", type=Path, default=DEFAULT_CUROBO_ROOT)
    parser.add_argument("--portable-repro-dir", type=Path, default=DEFAULT_PORTABLE_REPRO_DIR)
    parser.add_argument("--rm75-urdf", type=Path, default=DEFAULT_RM75_URDF)
    parser.add_argument("--rm75-asset-root", type=Path, default=DEFAULT_RM75_ASSET_ROOT)
    parser.add_argument("--use-external-maniskill-env", action="store_true")
    parser.add_argument("--render-mode", default="human")
    parser.add_argument("--render-backend", default="", help="Optional ManiSkill render backend, e.g. cpu for stable video capture.")
    parser.add_argument("--run-name", default="first_layer")
    parser.add_argument(
        "--structure-preset",
        choices=(*STRUCTURE_PRESET_CHOICES, jimu_structures.CUSTOM_ROOM_GRID_PRESET),
        default="four_wall",
        help="Jimu structure to assemble. four_wall preserves the original task.",
    )
    parser.add_argument(
        "--custom-structure-name",
        default="custom_room_grid",
        help="Name used when --structure-preset custom_room_grid is selected.",
    )
    parser.add_argument(
        "--custom-room-layers",
        type=int,
        default=1,
        help="Layer count for --structure-preset custom_room_grid. Supported range: 1 to 4.",
    )
    parser.add_argument(
        "--custom-room-cells",
        default="0,0",
        help="Room grid cells for --structure-preset custom_room_grid, for example: 0,0;1,0;0,-1.",
    )
    parser.add_argument(
        "--list-structure-presets",
        action="store_true",
        help="Print available Jimu structure presets and exit.",
    )
    parser.add_argument(
        "--target-floor-xy",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        default=None,
        help="Override the generated floor target center in robot-base XY coordinates.",
    )
    parser.add_argument(
        "--target-floor-world-xy",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        default=None,
        help="Override the visible floor actor center in ManiSkill world/table XY coordinates.",
    )
    parser.add_argument(
        "--sim-motion-mode",
        choices=["teleport", "playback"],
        default=None,
        help="Dry-run simulation motion mode. teleport is fast; playback steps and renders the robot path.",
    )
    parser.add_argument("--sim-motion-playback-max-delta", type=float, default=0.01)
    parser.add_argument("--sim-motion-playback-sleep", type=float, default=0.02)
    parser.add_argument("--sim-motion-playback-hold-steps", type=int, default=3)
    parser.add_argument("--sim-motion-playback-goal-hold-max-steps", type=int, default=30)
    parser.add_argument("--sim-motion-playback-waypoint-stride", type=int, default=1)
    parser.add_argument("--sim-motion-playback-max-path-frames", type=int, default=0)
    parser.add_argument(
        "--sim-motion-playback-kinematic-render-sync",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Sync robot qpos and the attached payload to each planned playback frame before video rendering to reduce visual jitter.",
    )
    parser.add_argument(
        "--sim-motion-render-sync-every-n",
        type=int,
        default=0,
        help="For no-video playback, call scene.update_render every N env.step calls without capturing frames. 0 disables it.",
    )
    parser.add_argument("--record-sim-motion-video", action="store_true")
    parser.add_argument("--sim-motion-video-path", type=Path, default=None)
    parser.add_argument("--sim-motion-video-fps", type=float, default=30.0)
    parser.add_argument("--sim-motion-video-every-n", type=int, default=1)
    parser.add_argument("--sim-motion-video-initial-frames", type=int, default=3)
    parser.add_argument("--sim-motion-video-capture-human-camera", action="store_true")
    parser.add_argument("--video-render-mode", choices=["rgb_array", "human"], default="rgb_array")
    parser.add_argument("--save-final-render-path", type=Path, default=None)
    parser.add_argument("--case-timeout-s", type=float, default=0.0)
    parser.add_argument(
        "--jimu-fast-standard-profile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use the fast standard Jimu profile: fail fast for ordinary walls and allow only small targeted fallback for hard row cap walls.",
    )
    parser.add_argument("--jimu-fast-standard-cap-fallback-candidates", type=int, default=2)
    parser.add_argument(
        "--jimu-grid16-relation-profile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use a Jimu wall-only 5x3+1 bound relation grid for fast-chain candidate screening.",
    )
    parser.add_argument(
        "--jimu-grid16-motiongen-top-k",
        type=int,
        default=0,
        help="When Grid16 is enabled, cap downstream CuRobo MotionGen fallback to the best K IK-ranked relation(s). 0 keeps the default top-pair count.",
    )
    parser.add_argument(
        "--jimu-grid-relation-count",
        type=int,
        default=16,
        help="Number of Jimu bound Grid relation candidates to generate in batch-fast mode. 16 keeps the v0.1 Grid16 behavior; 32/64 enable expanded experimental samplers.",
    )
    parser.add_argument(
        "--jimu-curobo-batch-fast-profile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Experimental Jimu fast path: Grid16 CUDA-graph IK followed by one-pass batched CuRobo chain selection with no fallback retries.",
    )
    parser.add_argument(
        "--jimu-batch-fast-max-complete-chains",
        type=int,
        default=2,
        help="Maximum complete CuRobo chains collected per wall in --jimu-curobo-batch-fast-profile after Grid16 IK screening.",
    )
    parser.add_argument(
        "--jimu-batch-fast-adaptive-complete-chains",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="In batch-fast mode, collect one complete chain for ordinary Jimu walls and reserve extra chains only for known hard wall classes.",
    )
    parser.add_argument(
        "--skip-return-to-cycle-start",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="After each successful place, continue from the post-place clearance pose instead of returning home.",
    )
    parser.add_argument("--jimu-refill-source-enabled", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-refill-slot-xy", type=float, nargs=2, default=[-0.615, -0.25])
    parser.add_argument("--jimu-refill-inventory-xy", type=float, nargs=2, default=[-0.60, 0.0])
    parser.add_argument("--jimu-refill-inventory-count", type=int, default=20)
    parser.add_argument("--jimu-refill-inventory-cols", type=int, default=5)
    parser.add_argument("--jimu-refill-inventory-spacing", type=float, default=0.018)
    parser.add_argument("--jimu-strict-final-contact-gripper-collision", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-strict-gripper-world-collision", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-strict-attached-object-world-collision", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--jimu-exterior-wall-approach-mode",
        choices=["topdown", "outside", "topdown_then_outside", "outside_then_topdown"],
        default="outside",
        help="Deprecated alias for --jimu-wall-approach-mode.",
    )
    parser.add_argument(
        "--jimu-wall-approach-mode",
        choices=["topdown", "outside", "topdown_then_outside", "outside_then_topdown"],
        default="outside",
        help="Wall final-contact approach candidate order. topdown forces vertical lowering for every wall.",
    )
    parser.add_argument(
        "--jimu-allow-horizontal-wall-approach",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow Jimu wall final-contact to move horizontally for outside modes while keeping the gripper top-down.",
    )
    parser.add_argument(
        "--jimu-force-topdown-wall-approach",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Force Jimu wall final-contact to lower vertically even if --jimu-wall-approach-mode is outside.",
    )
    parser.add_argument("--jimu-wall-outside-approach-distance-m", type=float, default=0.06)
    parser.add_argument("--jimu-wall-outside-approach-distances-m", type=float, nargs="*", default=[])
    parser.add_argument(
        "--jimu-transport-hover-extra-heights-m",
        type=float,
        nargs="*",
        default=[0.0, 0.03],
        help="Extra transport-hover distances forwarded to the planner for Jimu wall placement.",
    )
    parser.add_argument(
        "--jimu-build-order",
        choices=["far_to_near", "near_to_far", "shared_first_far_to_near", "as_is"],
        default="shared_first_far_to_near",
        help="Order Jimu pieces inside each dependency phase by distance from the approach/reference side.",
    )
    parser.add_argument(
        "--jimu-build-order-reference-xy",
        type=float,
        nargs=2,
        default=None,
        help="World/table XY reference for build ordering. Defaults to --jimu-refill-slot-xy.",
    )
    parser.add_argument(
        "--jimu-access-preserving-order",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Add local ordering dependencies that keep placement access open, such as placing end-cap walls before adjacent front/back walls.",
    )
    parser.add_argument(
        "--preplace-room-floors",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Start room-grid structures with every floor already at its target pose, then build walls only.",
    )
    parser.add_argument(
        "--jimu-wall-cycle-filter",
        choices=["all", "exterior_only", "shared_only"],
        default="all",
        help="Optionally restrict room-grid wall cycles when floors are preplaced.",
    )
    parser.add_argument(
        "--jimu-wall-bottom-clearance-m",
        type=float,
        default=0.003,
        help="First-layer wall bottom height above the floor lower plane.",
    )
    parser.add_argument(
        "--jimu-wall-side-clearance-m",
        type=float,
        default=0.0,
        help="Horizontal gap between the wall inner side face and the floor edge.",
    )
    parser.add_argument("--goal-preview-only", action="store_true", default=False)
    parser.add_argument("--show-goal-preview", action="store_true", default=False)
    parser.add_argument("--goal-preview-alpha", type=float, default=0.25)
    parser.add_argument("--goal-preview-color", type=float, nargs=3, default=[1.0, 1.0, 1.0])
    parser.add_argument("--jimu-hide-goal-on-success", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-goal-hide-pos-tol-m", type=float, default=0.010)
    parser.add_argument("--jimu-goal-hide-rot-tol-deg", type=float, default=10.0)
    parser.add_argument("--goal-preview-seconds", type=float, default=30.0)
    parser.add_argument(
        "--jimu-disable-gravity",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Disable simulation gravity for Jimu tile assembly so released vertical plates do not fall over.",
    )
    parser.add_argument(
        "--jimu-pin-released-piece-to-goal",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Debug fallback only: after release, force the Jimu piece to the planned goal pose before caching it.",
    )
    parser.add_argument(
        "--jimu-snap-released-piece-to-goal-if-valid",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="After physical release, snap the piece to the target only if the released pose is within tolerance and the snapped pose is collision-free.",
    )
    parser.add_argument(
        "--jimu-skip-primary-fallback-when-fast-chain-empty",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="For Jimu walls, skip primary transport fallback when fast-chain screening found no ranked pair.",
    )
    parser.add_argument("--jimu-release-pos-tol-m", type=float, default=0.010)
    parser.add_argument("--jimu-release-rot-tol-deg", type=float, default=10.0)
    parser.add_argument(
        "--jimu-fail-on-release-pose-error",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail a Jimu pick-place cycle if the released simulation pose is not close to the planned target pose.",
    )
    parser.add_argument(
        "--jimu-attached-pose-use-robot-base-frame",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compute held Jimu piece poses in the robot-base task frame before writing the simulated actor pose.",
    )
    parser.add_argument(
        "--jimu-placed-piece-body-type",
        choices=["dynamic", "kinematic", "static"],
        default="kinematic",
        help="SAPIEN body type for completed Jimu pieces. Kinematic is the stable default for gravity-disabled assembly; dynamic enables drift debugging.",
    )
    parser.add_argument("--jimu-placed-piece-linear-damping", type=float, default=8.0)
    parser.add_argument("--jimu-placed-piece-angular-damping", type=float, default=6.0)
    parser.add_argument("--jimu-placed-piece-collision-box-scale", type=float, default=0.95)
    parser.add_argument("--jimu-placed-piece-warn-drift-m", type=float, default=0.0010)
    parser.add_argument("--jimu-placed-piece-max-drift-m", type=float, default=0.0030)
    parser.add_argument("--jimu-placed-piece-max-rot-drift-deg", type=float, default=3.0)
    parser.add_argument("--jimu-fail-on-placed-piece-drift", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-stabilize-placed-piece-velocity", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-fail-on-placed-piece-robot-contact", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-final-state-collision-check", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-final-state-penetration-tol-m", type=float, default=0.0005)
    parser.add_argument(
        "--keep-runtime-dir",
        action="store_true",
        help="Keep generated runtime files under the run directory for debugging native exits.",
    )
    parser.add_argument(
        "--scripted-sim-fallback",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="For non-four-wall dry-run demos, complete failed CuRobo cycles with a scripted simulated move.",
    )
    parser.add_argument(
        "--scripted-sim-preempt-min-layer",
        type=int,
        default=None,
        help="Layer at which scripted simulated moves should preempt CuRobo for complex structures.",
    )
    parser.add_argument(
        "--scripted-sim-preempt-after-cycle",
        type=int,
        default=None,
        help="Cycle index after which scripted simulated moves may preempt CuRobo.",
    )
    parser.add_argument(
        "--interactive-step",
        action="store_true",
        help="Show each planned motion in the human viewer and wait for Enter instead of auto-approving.",
    )
    parser.add_argument("extra_args", nargs=argparse.REMAINDER)
    return parser.parse_args()


def as_posix(path: Path) -> str:
    return str(path).replace("\\", "/")


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(str(path))


def structure_preset(name: str) -> StructurePreset:
    preset = jimu_structures.normalize_structure_preset(name)
    first = ("right_wall", "back_wall", "left_wall", "front_wall")
    second = ("right_second_wall", "back_second_wall", "left_second_wall", "front_second_wall")
    if preset == "four_wall":
        return StructurePreset(name="four_wall", pick_roles=first)
    if jimu_structures.is_layer_structure_preset(preset):
        return StructurePreset(name=preset, pick_roles=jimu_structures.layer_structure_pick_roles(preset))
    if preset in {"two_room_first_layer", "two_room", "two_rooms"}:
        roles = []
        for room in ("room_a", "room_b"):
            for side in ("right", "back", "left", "front"):
                roles.append(f"{room}_l1_{side}")
        return StructurePreset(name="two_room_first_layer", pick_roles=tuple(roles))
    if preset in {"tower_two_layer", "tower"}:
        roles = []
        for layer in (1, 2):
            for side in ("right", "back", "left", "front"):
                roles.append(f"tower_l{layer}_{side}")
        return StructurePreset(name="tower_two_layer", pick_roles=tuple(roles))
    if preset == "two_room_two_layer":
        roles = []
        for layer in (1, 2):
            for room in ("room_a", "room_b"):
                for side in ("right", "back", "left", "front"):
                    roles.append(f"{room}_l{layer}_{side}")
        return StructurePreset(name="two_room_two_layer", pick_roles=tuple(roles))
    if preset == "tower_three_layer":
        roles = []
        for layer in (1, 2, 3):
            for side in ("right", "back", "left", "front"):
                roles.append(f"tower_l{layer}_{side}")
        return StructurePreset(name="tower_three_layer", pick_roles=tuple(roles))
    raise ValueError(f"unknown structure preset: {name!r}")


def structure_preset_from_args(args: argparse.Namespace) -> StructurePreset:
    preset = jimu_structures.normalize_structure_preset(args.structure_preset)
    if preset != jimu_structures.CUSTOM_ROOM_GRID_PRESET:
        return structure_preset(preset)
    cells = jimu_structures.parse_room_cells(args.custom_room_cells)
    layout = jimu_structures.make_custom_layout(
        name=args.custom_structure_name,
        layers=int(args.custom_room_layers),
        cells=cells,
    )
    return StructurePreset(
        name=layout.name,
        pick_roles=jimu_structures.room_grid_roles(layout.name, layers=layout.layers, cells=layout.cells),
        custom_layout=layout,
    )


def is_room_floor_role(role: str) -> bool:
    return "_floor_" in str(role)


def is_shared_wall_role(role: str) -> bool:
    return "_wall_shared_" in str(role)


def is_wall_role(role: str) -> bool:
    return "_wall_" in str(role)


def filtered_cycle_roles(preset: StructurePreset, args: argparse.Namespace) -> tuple[str, ...]:
    roles = list(preset.pick_roles)
    if bool(getattr(args, "preplace_room_floors", False)):
        roles = [role for role in roles if not is_room_floor_role(role)]
    wall_filter = str(getattr(args, "jimu_wall_cycle_filter", "all") or "all")
    if wall_filter == "exterior_only":
        roles = [role for role in roles if not is_shared_wall_role(role)]
    elif wall_filter == "shared_only":
        roles = [role for role in roles if is_shared_wall_role(role)]
    return tuple(roles)


def preplaced_floor_roles(preset: StructurePreset, args: argparse.Namespace) -> tuple[str, ...]:
    if not bool(getattr(args, "preplace_room_floors", False)):
        return ()
    graph = _room_grid_graph_for_preset(preset)
    if graph is None:
        return ()
    return tuple(floor.role for floor in graph.floors if not floor.is_anchor)


def print_structure_presets() -> None:
    print("four_wall: original one-room first-layer four-wall task, roles=4")
    for layout in jimu_structures.STRUCTURE_LAYOUTS.values():
        aliases = f", aliases={','.join(layout.aliases)}" if layout.aliases else ""
        graph = jimu_structures.assembly_graph_for_layout(layout)
        report = jimu_structures.validate_assembly_graph(graph, max_pick_pieces=20 if layout.layers == 1 else None)
        counts = jimu_structures.graph_counts(graph)
        policy = layout.scripted_preempt
        validity = "ok" if report.ok else "invalid"
        print(
            f"{layout.name}: {layout.label}, layers={layout.layers}, rooms={len(layout.cells)}, "
            f"floors={counts['floors']}, shared_walls={counts['shared_walls']}, "
            f"exterior_walls={counts['exterior_walls']}, roles={counts['picked_pieces']}, "
            f"assembly={validity}, "
            f"scripted_preempt_layer={policy.min_layer}, "
            f"scripted_preempt_after_cycle={policy.after_cycle}{aliases}"
        )
        for issue in report.issues:
            print(f"  [{issue.severity}] {issue.code}: {issue.message}")
    print("legacy presets: " + ", ".join(LEGACY_STRUCTURE_CHOICES))
    print("custom_room_grid: pass --custom-room-layers N and --custom-room-cells \"0,0;1,0;0,-1\"")


def source_pose_for_index(index: int) -> np.ndarray:
    row = index // 4
    col = index % 4
    pose = np.eye(4, dtype=np.float32)
    pose[:3, 3] = np.asarray(
        [
            -0.24 + 0.08 * float(col),
            -0.24 - 0.055 * float(row),
            0.0,
        ],
        dtype=np.float32,
    )
    return pose


def resolve_assets(args: argparse.Namespace) -> RuntimeAssets:
    portable_repro = args.portable_repro_dir.expanduser()
    portable_mesh = portable_repro / "assets" / "red_jimu_cube.glb"
    metric_mesh = ROOT / "red_jimu_tile_74x74x6p5.glb"
    portable_camera = portable_repro / "camera_extrinsic_opencv.npy"
    if metric_mesh.exists():
        mesh = metric_mesh
        mesh_scale = 1.0
    elif portable_mesh.exists():
        mesh = portable_mesh
        mesh_scale = 0.1
    else:
        mesh = ROOT / "red_jimu_cube.glb"
        mesh_scale = 0.1
    camera = portable_camera if portable_camera.exists() else ROOT / "camera_extrinsic_opencv.npy"
    run_dir = ROOT / "runs" / args.run_name
    return RuntimeAssets(
        portable_repro=portable_repro,
        mesh=mesh,
        mesh_scale=mesh_scale,
        camera=camera,
        run_dir=run_dir,
    )


def validate_inputs(args: argparse.Namespace, assets: RuntimeAssets) -> None:
    for path in (args.python, args.curobo_root, args.rm75_urdf, assets.mesh, assets.camera, ROOT / "four_wall_task.py"):
        require_file(path)
    if not args.use_external_maniskill_env:
        require_file(assets.portable_repro / PORTABLE_PICK_TASK_REL)


def make_curobo_urdf_with_tcp(runtime_root: Path, source_urdf: Path) -> Path:
    planning_source = source_urdf.with_name("RM75-B.planning.tiny.urdf")
    if planning_source.exists():
        source_urdf = planning_source
    text = source_urdf.read_text(encoding="utf-8")
    out = runtime_root / "RM75-B.curobo_with_tcp.urdf"
    if "gripper_tcp" in text and "left_pad" in text and "right_pad" in text:
        out.write_text(text, encoding="utf-8")
        return out
    if "</robot>" not in text:
        raise ValueError(f"URDF has no </robot> terminator: {source_urdf}")

    extra = ""
    if "left_pad" not in text:
        extra += """
  <link name="left_pad">
    <inertial><mass value="0.001" /><inertia ixx="1e-7" ixy="0" ixz="0" iyy="1e-7" iyz="0" izz="1e-7" /></inertial>
  </link>
  <joint name="left_pad_joint" type="fixed">
    <parent link="gripper_Left_Support_Link" />
    <child link="left_pad" />
    <origin rpy="0 0 0" xyz="-0.02 0.055 0" />
  </joint>

"""
    if "right_pad" not in text:
        extra += """
  <link name="right_pad">
    <inertial><mass value="0.001" /><inertia ixx="1e-7" ixy="0" ixz="0" iyy="1e-7" iyz="0" izz="1e-7" /></inertial>
  </link>
  <joint name="right_pad_joint" type="fixed">
    <parent link="gripper_Right_Support_Link" />
    <child link="right_pad" />
    <origin rpy="0 0 0" xyz="-0.02 0.055 0" />
  </joint>

"""
    if "gripper_tcp" not in text:
        extra += """
  <link name="gripper_tcp"/>
  <joint name="gripper_tcp_joint" type="fixed">
    <origin xyz="0 0 0.2" rpy="0 0 1.57079632679" />
    <parent link="gripper_base_link" />
    <child link="gripper_tcp" />
  </joint>

"""
    out.write_text(text.replace("</robot>", extra + "</robot>", 1), encoding="utf-8")
    return out


def _retarget_sam6d_result(item: dict, role: str, index: int, assets: RuntimeAssets, preset: StructurePreset) -> dict:
    result = copy.deepcopy(item)
    result["object_name"] = "red_bricks_cube"
    result["jimu_role"] = role
    result["jimu_provider_object_name"] = "red_bricks_cube"
    result["jimu_provider_result_index"] = int(index)
    result["sam3_instance_index"] = int(index)
    result["run_dir"] = f"synthetic_{preset.name}/{role}"
    result["cad_path"] = as_posix(assets.mesh)
    result["ok"] = True
    result.setdefault("pem_detection", {})["synthetic_role"] = role
    result.setdefault("depth_repair", {})["reason"] = "synthetic"
    result.setdefault("pem_refine", {})["reason"] = "synthetic"
    return result


def _matrix_from_item_base_pose(item: dict, camera: Path) -> np.ndarray:
    base_pose = ((item.get("pem_detection") or {}).get("T_base_obj"))
    if base_pose is not None:
        return np.asarray(base_pose, dtype=np.float32).reshape(4, 4).copy()
    T_base_cam = np.load(str(camera)).astype(np.float32).reshape(4, 4)
    T_cam_obj = np.asarray(item["T_cam_obj"], dtype=np.float32).reshape(4, 4)
    return (np.linalg.inv(T_base_cam).astype(np.float32) @ T_cam_obj).astype(np.float32)


def _set_item_base_pose(item: dict, camera: Path, T_base_obj: np.ndarray) -> None:
    T_base_obj = np.asarray(T_base_obj, dtype=np.float32).reshape(4, 4)
    T_base_cam = np.load(str(camera)).astype(np.float32).reshape(4, 4)
    T_cam_obj = (T_base_cam @ T_base_obj).astype(np.float32)
    item["T_cam_obj"] = T_cam_obj.astype(float).tolist()
    item["translation_m"] = T_cam_obj[:3, 3].astype(float).tolist()
    item["translation_m_raw_pem"] = T_cam_obj[:3, 3].astype(float).tolist()
    item.setdefault("pem_detection", {})["T_base_obj"] = T_base_obj.astype(float).tolist()


def _asset_points(assets: RuntimeAssets) -> np.ndarray:
    import trimesh

    loaded = trimesh.load(assets.mesh, force="scene")
    geom = loaded if isinstance(loaded, trimesh.Trimesh) else loaded.dump(concatenate=True)
    if geom is None:
        raise ValueError(f"No mesh geometry found in {assets.mesh}")
    geom = geom.copy()
    geom.apply_scale(float(assets.mesh_scale))
    return np.asarray(geom.vertices, dtype=np.float32)


def _pose_bottom_on_table(T_world_obj: np.ndarray, assets: RuntimeAssets, table_z: float = 0.0) -> np.ndarray:
    T = np.asarray(T_world_obj, dtype=np.float32).reshape(4, 4).copy()
    points = _asset_points(assets)
    world = (T[:3, :3] @ points.T).T + T[:3, 3]
    T[2, 3] += float(table_z) - float(np.min(world[:, 2]))
    return T


def _room_grid_graph_for_preset(preset: StructurePreset) -> jimu_structures.AssemblyGraph | None:
    if preset.custom_layout is not None:
        return jimu_structures.build_assembly_graph(
            preset.custom_layout.name,
            layers=preset.custom_layout.layers,
            cells=preset.custom_layout.cells,
        )
    if jimu_structures.is_layer_structure_preset(preset.name):
        return jimu_structures.assembly_graph_for_layout(jimu_structures.get_structure_layout(preset.name))
    return None


def _floor_center_local_from_cell(cell: tuple[int, int], assets: RuntimeAssets) -> np.ndarray:
    extents = np.asarray([0.074, 0.0065, 0.074], dtype=np.float32) * float(assets.mesh_scale)
    return np.asarray([-float(cell[0]) * float(extents[0]), 0.0, float(cell[1]) * float(extents[2])], dtype=np.float32)


def _preplace_room_floors(scene: dict, assets: RuntimeAssets, preset: StructurePreset, enabled: bool) -> None:
    if not enabled:
        return
    graph = _room_grid_graph_for_preset(preset)
    if graph is None:
        return
    role_to_item: dict[str, dict] = {}
    for item in list(scene.get("results") or []):
        if not isinstance(item, dict):
            continue
        role = str(item.get("jimu_role") or item.get("pem_detection", {}).get("synthetic_role") or "")
        if role:
            role_to_item[role] = item
    anchor = role_to_item.get("floor")
    if anchor is None:
        raise RuntimeError("Cannot preplace room floors because the generated scene has no anchor floor")
    T_world_floor = _matrix_from_item_base_pose(anchor, assets.camera)
    preplaced: list[str] = []
    for floor in graph.floors:
        if floor.is_anchor:
            continue
        item = role_to_item.get(floor.role)
        if item is None:
            continue
        T_local = np.eye(4, dtype=np.float32)
        T_local[:3, 3] = _floor_center_local_from_cell(floor.cell, assets)
        T_world_obj = (T_world_floor @ T_local).astype(np.float32)
        _set_item_base_pose(item, assets.camera, T_world_obj)
        item["T_world_obj"] = T_world_obj.astype(float).tolist()
        item.setdefault("metadata", {})["preplaced_room_floor"] = True
        item.setdefault("pem_detection", {})["preplaced_room_floor"] = True
        preplaced.append(floor.role)
    scene.setdefault("metadata", {})["preplaced_room_floors"] = preplaced


def _apply_target_floor_xy(scene: dict, assets: RuntimeAssets, target_floor_xy: list[float] | tuple[float, float] | None) -> None:
    if target_floor_xy is None:
        return
    target_x, target_y = (float(target_floor_xy[0]), float(target_floor_xy[1]))
    floor_item = None
    for item in list(scene.get("results") or []):
        if isinstance(item, dict) and str(item.get("jimu_role") or item.get("pem_detection", {}).get("synthetic_role") or "") == "floor":
            floor_item = item
            break
    if floor_item is None:
        raise RuntimeError("Cannot apply --target-floor-xy because the generated scene has no floor item")
    T_base_floor = _matrix_from_item_base_pose(floor_item, assets.camera)
    T_base_floor[0, 3] = target_x
    T_base_floor[1, 3] = target_y
    T_base_floor = _pose_bottom_on_table(T_base_floor, assets)
    _set_item_base_pose(floor_item, assets.camera, T_base_floor)
    floor_item["T_world_obj"] = T_base_floor.astype(float).tolist()
    scene.setdefault("metadata", {})["target_floor_xy"] = [target_x, target_y]
    fixed = scene.get("synthetic_fixed_scene")
    if isinstance(fixed, dict):
        base_poses = fixed.get("base_poses")
        if isinstance(base_poses, dict):
            base_poses["floor"] = T_base_floor.astype(float).tolist()


def _apply_target_floor_world_xy(
    scene: dict,
    assets: RuntimeAssets,
    target_floor_world_xy: list[float] | tuple[float, float] | None,
) -> None:
    if target_floor_world_xy is None:
        return
    target_x, target_y = (float(target_floor_world_xy[0]), float(target_floor_world_xy[1]))
    floor_item = None
    for item in list(scene.get("results") or []):
        if isinstance(item, dict) and str(item.get("jimu_role") or item.get("pem_detection", {}).get("synthetic_role") or "") == "floor":
            floor_item = item
            break
    if floor_item is None:
        raise RuntimeError("Cannot apply --target-floor-world-xy because the generated scene has no floor item")
    T_world_floor = _matrix_from_item_base_pose(floor_item, assets.camera)
    T_world_floor[0, 3] = target_x
    T_world_floor[1, 3] = target_y
    T_world_floor = _pose_bottom_on_table(T_world_floor, assets)
    floor_item["T_world_obj"] = T_world_floor.astype(float).tolist()
    _set_item_base_pose(floor_item, assets.camera, T_world_floor)
    scene.setdefault("metadata", {})["target_floor_world_xy"] = [target_x, target_y]


def _template_scene_for_preset(
    runtime_root: Path,
    assets: RuntimeAssets,
    preset: StructurePreset,
    target_floor_xy: list[float] | tuple[float, float] | None,
) -> dict:
    bundled_scene = ROOT / "jimu_9objects_default_sam6d.json"
    if not bundled_scene.exists():
        raise FileNotFoundError(f"template SAM6D scene is required for {preset.name}: {bundled_scene}")
    scene = json.loads(bundled_scene.read_text(encoding="utf-8"))
    results = list(scene.get("results") or [])
    if len(results) < 5:
        raise ValueError(f"template SAM6D scene must contain floor plus four wall templates: {bundled_scene}")

    floor = _retarget_sam6d_result(results[0], "floor", 0, assets, preset)
    wall_templates = [results[index] for index in range(1, 5)]
    generated_results = [floor]
    for index, role in enumerate(preset.pick_roles, start=1):
        template = wall_templates[(index - 1) % len(wall_templates)]
        generated_results.append(_retarget_sam6d_result(template, role, index, assets, preset))

    scene["results"] = generated_results
    scene["object_count"] = len(generated_results)
    scene["ok_count"] = len(generated_results)
    scene["scene_dir"] = as_posix(runtime_root)
    scene.setdefault("metadata", {})["camera_extrinsic_opencv_path"] = as_posix(assets.camera)
    scene["metadata"]["synthetic_structure_preset"] = preset.name
    if preset.custom_layout is not None:
        scene["metadata"]["synthetic_custom_structure"] = {
            "name": preset.custom_layout.name,
            "layers": preset.custom_layout.layers,
            "cells": [list(cell) for cell in preset.custom_layout.cells],
        }
    _apply_target_floor_xy(scene, assets, target_floor_xy)
    return scene


def write_scene_json(runtime_root: Path, assets: RuntimeAssets, preset: StructurePreset, args: argparse.Namespace) -> Path:
    scene_path = runtime_root / "jimu_9objects_default_sam6d.json"
    bundled_scene = ROOT / "jimu_9objects_default_sam6d.json"
    if preset.name == "four_wall" and bundled_scene.exists():
        scene = json.loads(bundled_scene.read_text(encoding="utf-8"))
    else:
        scene = _template_scene_for_preset(runtime_root, assets, preset, args.target_floor_xy)
    _apply_target_floor_xy(scene, assets, args.target_floor_xy)
    _apply_target_floor_world_xy(scene, assets, args.target_floor_world_xy)
    _preplace_room_floors(scene, assets, preset, bool(getattr(args, "preplace_room_floors", False)))
    scene["scene_dir"] = as_posix(runtime_root)
    scene.setdefault("metadata", {})["camera_extrinsic_opencv_path"] = as_posix(assets.camera)
    scene_path.write_text(json.dumps(scene, indent=2), encoding="utf-8")
    return scene_path


def write_curobo_cfg(runtime_root: Path, args: argparse.Namespace, curobo_urdf: Path) -> Path:
    cfg_path = runtime_root / "rm75.yml"
    text = (ROOT / "rm75.yml").read_text(encoding="utf-8")
    replacements = {
        r'urdf_path:\s*"[^"]+"': f'urdf_path: "{as_posix(curobo_urdf)}"',
        r'asset_root_path:\s*"[^"]+"': f'asset_root_path: "{as_posix(args.rm75_asset_root)}"',
        r'collision_spheres:\s*"[^"]+"': f'collision_spheres: "{as_posix(ROOT / "rm75_rough.yml")}"',
    }
    for pattern, value in replacements.items():
        text = re.sub(pattern, value, text)
    text = re.sub(r"\n    lock_joints:\s*\n      \{.*?\n      \}\n", "\n    lock_joints: {}\n", text, flags=re.S)
    cfg_path.write_text(text, encoding="utf-8")
    return cfg_path


def mirror_runtime_sources(runtime_root: Path) -> None:
    for path in ROOT.glob("*.py"):
        if path.name == "run_four_wall.py":
            continue
        shutil.copy2(path, runtime_root / path.name)


def prepare_runtime_files(
    runtime_root: Path,
    args: argparse.Namespace,
    assets: RuntimeAssets,
    preset: StructurePreset,
) -> RuntimeFiles:
    mirror_runtime_sources(runtime_root)
    curobo_urdf = make_curobo_urdf_with_tcp(runtime_root, args.rm75_urdf)
    scene_json = write_scene_json(runtime_root, assets, preset, args)
    curobo_robot_cfg = write_curobo_cfg(runtime_root, args, curobo_urdf)
    return RuntimeFiles(
        root=runtime_root,
        scene_json=scene_json,
        curobo_urdf=curobo_urdf,
        curobo_robot_cfg=curobo_robot_cfg,
    )


def selected_motion_mode(args: argparse.Namespace) -> str:
    if args.sim_motion_mode is not None:
        return args.sim_motion_mode
    if args.interactive_step or args.record_sim_motion_video or str(args.render_mode).lower() == "human":
        return "playback"
    return "teleport"


def scripted_preempt_min_layer(args: argparse.Namespace, preset: StructurePreset) -> int:
    if args.scripted_sim_preempt_min_layer is not None:
        return max(int(args.scripted_sim_preempt_min_layer), 1)
    if preset.custom_layout is not None:
        return int(preset.custom_layout.scripted_preempt.min_layer)
    return int(jimu_structures.scripted_preempt_policy(preset.name).min_layer)


def scripted_preempt_after_cycle(args: argparse.Namespace, preset: StructurePreset) -> int:
    if args.scripted_sim_preempt_after_cycle is not None:
        return max(int(args.scripted_sim_preempt_after_cycle), 0)
    if preset.custom_layout is not None:
        return int(preset.custom_layout.scripted_preempt.after_cycle)
    return int(jimu_structures.scripted_preempt_policy(preset.name).after_cycle)


def normalized_extra_args(extra_args: list[str]) -> list[str]:
    if extra_args and extra_args[0] == "--":
        return list(extra_args[1:])
    return list(extra_args)


def child_render_mode(args: argparse.Namespace) -> str:
    render_mode = str(getattr(args, "render_mode", "human") or "human").strip().lower()
    if not getattr(args, "record_sim_motion_video", False):
        return render_mode
    preferred = str(getattr(args, "video_render_mode", "rgb_array") or "rgb_array").strip().lower()
    return preferred


def build_child_command(args: argparse.Namespace, assets: RuntimeAssets, runtime: RuntimeFiles) -> list[str]:
    preset = structure_preset_from_args(args)
    render_mode = child_render_mode(args)
    cmd = [
        str(args.python),
        "-B",
        str(runtime.root / "four_wall_task.py"),
        "--lerobot-root",
        str(runtime.root),
        "--render-mode",
        render_mode,
        "--jimu-build-layers",
        "first",
        "--jimu-structure-preset",
        jimu_structures.CUSTOM_ROOM_GRID_PRESET if preset.custom_layout is not None else preset.name,
        "--jimu-mesh-file",
        str(assets.mesh),
        "--sam6d-fixed-scene-result-file",
        str(runtime.scene_json),
        "--camera-extrinsic-opencv-path",
        str(assets.camera),
        "--bridge-script-path",
        str(runtime.root / "foundationpose_bridge.py"),
        "--pick-script-path",
        str(runtime.root / "grasp_planner.py"),
        "--urdf-path",
        str(args.rm75_urdf),
        "--curobo-rm75-urdf",
        str(runtime.curobo_urdf),
        "--curobo-rm75-robot-cfg",
        str(runtime.curobo_robot_cfg),
        "--curobo-root",
        str(args.curobo_root),
        "--debug-dir",
        str(assets.run_dir),
        "--failure-render-dir",
        str(assets.run_dir),
    ]
    render_backend = str(getattr(args, "render_backend", "") or "").strip()
    if not render_backend and bool(getattr(args, "goal_preview_only", False)):
        render_backend = "cpu"
    if (
        not render_backend
        and bool(getattr(args, "record_sim_motion_video", False))
        and child_render_mode(args) == "rgb_array"
    ):
        render_backend = "cpu"
    if render_backend:
        cmd.extend(["--render-backend", render_backend])
    if preset.custom_layout is not None:
        cmd.extend(
            [
                "--jimu-custom-structure-name",
                preset.custom_layout.name,
                "--jimu-custom-room-layers",
                str(preset.custom_layout.layers),
                "--jimu-custom-room-cells",
                ";".join(f"{cell[0]},{cell[1]}" for cell in preset.custom_layout.cells),
            ]
        )

    if args.use_external_maniskill_env:
        cmd.append("--no-jimu-portable-maniskill-env")
    else:
        cmd.extend(["--extra-maniskill-package-root", str(assets.portable_repro / "maniskill_env" / "mani_skill")])

    playback_hold_steps = int(args.sim_motion_playback_hold_steps)
    playback_goal_hold_steps = int(args.sim_motion_playback_goal_hold_max_steps)
    if bool(getattr(args, "jimu_curobo_batch_fast_profile", False)):
        playback_hold_steps = 0
        playback_goal_hold_steps = 0
    cmd.extend(
        [
            "--sim-motion-mode",
            selected_motion_mode(args),
            "--sim-motion-playback-max-delta",
            str(args.sim_motion_playback_max_delta),
            "--sim-motion-playback-sleep",
            str(args.sim_motion_playback_sleep),
            "--sim-motion-playback-hold-steps",
            str(playback_hold_steps),
            "--sim-motion-playback-goal-hold-max-steps",
            str(playback_goal_hold_steps),
            "--sim-motion-playback-waypoint-stride",
            str(args.sim_motion_playback_waypoint_stride),
            "--sim-motion-playback-max-path-frames",
            str(args.sim_motion_playback_max_path_frames),
            "--sim-motion-playback-kinematic-render-sync"
            if args.sim_motion_playback_kinematic_render_sync
            else "--no-sim-motion-playback-kinematic-render-sync",
            "--sim-motion-render-sync-every-n",
            str(args.sim_motion_render_sync_every_n),
            "--jimu-wall-bottom-clearance-m",
            str(args.jimu_wall_bottom_clearance_m),
            "--jimu-wall-side-clearance-m",
            str(args.jimu_wall_side_clearance_m),
            "--jimu-build-order",
            str(args.jimu_build_order),
            "--jimu-access-preserving-order" if args.jimu_access_preserving_order else "--no-jimu-access-preserving-order",
            "--jimu-exterior-wall-approach-mode",
            str(args.jimu_exterior_wall_approach_mode),
            "--jimu-wall-approach-mode",
            str(args.jimu_wall_approach_mode),
            "--jimu-allow-horizontal-wall-approach" if args.jimu_allow_horizontal_wall_approach else "--no-jimu-allow-horizontal-wall-approach",
            "--jimu-force-topdown-wall-approach" if args.jimu_force_topdown_wall_approach else "--no-jimu-force-topdown-wall-approach",
            "--jimu-wall-outside-approach-distance-m",
            str(args.jimu_wall_outside_approach_distance_m),
            "--jimu-wall-outside-approach-distances-m",
            *[str(value) for value in list(args.jimu_wall_outside_approach_distances_m or [])],
            "--transport-hover-extra-heights-m",
            *[str(value) for value in args.jimu_transport_hover_extra_heights_m],
            "--goal-preview-alpha",
            str(args.goal_preview_alpha),
            "--goal-preview-color",
            str(args.goal_preview_color[0]),
            str(args.goal_preview_color[1]),
            str(args.goal_preview_color[2]),
            "--goal-preview-seconds",
            str(args.goal_preview_seconds),
            "--jimu-goal-hide-pos-tol-m",
            str(args.jimu_goal_hide_pos_tol_m),
            "--jimu-goal-hide-rot-tol-deg",
            str(args.jimu_goal_hide_rot_tol_deg),
        ]
    )
    if args.record_sim_motion_video:
        video_path, _ = sim_motion_video_paths(assets, args)
        cmd.extend(
            [
                "--record-sim-motion-video",
                "--sim-motion-save-step-frames",
                "--sim-motion-video-path",
                str(video_path),
                "--sim-motion-video-fps",
                str(args.sim_motion_video_fps),
                "--sim-motion-video-every-n",
                str(args.sim_motion_video_every_n),
                "--sim-motion-video-initial-frames",
                str(args.sim_motion_video_initial_frames),
            ]
        )
        if args.sim_motion_video_capture_human_camera:
            cmd.append("--sim-motion-video-capture-human-camera")
    if bool(getattr(args, "jimu_hide_goal_on_success", True)):
        cmd.append("--jimu-hide-goal-on-success")
    else:
        cmd.append("--no-jimu-hide-goal-on-success")
    if args.jimu_build_order_reference_xy is not None:
        cmd.extend(
            [
                "--jimu-build-order-reference-xy",
                str(args.jimu_build_order_reference_xy[0]),
                str(args.jimu_build_order_reference_xy[1]),
            ]
        )
    cycle_roles = filtered_cycle_roles(preset, args)
    if tuple(cycle_roles) != tuple(preset.pick_roles):
        cmd.extend(["--cycle-object-names", ",".join(cycle_roles)])
    floor_obstacles = preplaced_floor_roles(preset, args)
    if floor_obstacles:
        cmd.extend(["--selected-obstacle-object-names", "floor", *floor_obstacles])
    if bool(getattr(args, "goal_preview_only", False)):
        cmd.append("--goal-preview-only")
    if bool(getattr(args, "show_goal_preview", False)):
        cmd.append("--show-goal-preview")

    if args.save_final_render_path is not None:
        cmd.extend(["--save-final-render-path", str(args.save_final_render_path)])
    if bool(getattr(args, "jimu_refill_source_enabled", False)):
        cmd.append("--jimu-refill-source-enabled")
        cmd.extend(["--jimu-refill-slot-xy", str(args.jimu_refill_slot_xy[0]), str(args.jimu_refill_slot_xy[1])])
        cmd.extend(["--jimu-refill-inventory-xy", str(args.jimu_refill_inventory_xy[0]), str(args.jimu_refill_inventory_xy[1])])
        cmd.extend(["--jimu-refill-inventory-count", str(args.jimu_refill_inventory_count)])
        cmd.extend(["--jimu-refill-inventory-cols", str(args.jimu_refill_inventory_cols)])
        cmd.extend(["--jimu-refill-inventory-spacing", str(args.jimu_refill_inventory_spacing)])
    else:
        cmd.append("--no-jimu-refill-source-enabled")
    if bool(getattr(args, "jimu_strict_final_contact_gripper_collision", True)):
        cmd.append("--jimu-strict-final-contact-gripper-collision")
    else:
        cmd.append("--no-jimu-strict-final-contact-gripper-collision")
    if bool(getattr(args, "jimu_strict_gripper_world_collision", True)):
        cmd.append("--jimu-strict-gripper-world-collision")
    else:
        cmd.append("--no-jimu-strict-gripper-world-collision")
    if bool(getattr(args, "jimu_strict_attached_object_world_collision", True)):
        cmd.append("--jimu-strict-attached-object-world-collision")
    else:
        cmd.append("--no-jimu-strict-attached-object-world-collision")
    if bool(getattr(args, "jimu_disable_gravity", True)):
        cmd.append("--jimu-disable-gravity")
    else:
        cmd.append("--no-jimu-disable-gravity")
    if bool(getattr(args, "jimu_pin_released_piece_to_goal", False)):
        cmd.append("--jimu-pin-released-piece-to-goal")
    else:
        cmd.append("--no-jimu-pin-released-piece-to-goal")
    if bool(getattr(args, "jimu_snap_released_piece_to_goal_if_valid", False)):
        cmd.append("--jimu-snap-released-piece-to-goal-if-valid")
    else:
        cmd.append("--no-jimu-snap-released-piece-to-goal-if-valid")
    if bool(getattr(args, "jimu_skip_primary_fallback_when_fast_chain_empty", True)):
        cmd.append("--jimu-skip-primary-fallback-when-fast-chain-empty")
    else:
        cmd.append("--no-jimu-skip-primary-fallback-when-fast-chain-empty")
    if bool(getattr(args, "jimu_fast_standard_profile", False)):
        cmd.append("--jimu-fast-standard-profile")
        cmd.extend(
            [
                "--jimu-fast-standard-cap-fallback-candidates",
                str(max(int(getattr(args, "jimu_fast_standard_cap_fallback_candidates", 2) or 0), 0)),
            ]
        )
        cmd.extend(["--jimu-wall-final-contact-check-limit", "1"])
    if bool(getattr(args, "jimu_curobo_batch_fast_profile", False)):
        max_complete_chains = max(int(getattr(args, "jimu_batch_fast_max_complete_chains", 2) or 0), 1)
        grid_relation_count = max(int(getattr(args, "jimu_grid_relation_count", 16) or 16), 16)
        cmd.append("--jimu-curobo-batch-fast-profile")
        cmd.append("--jimu-grid16-relation-profile")
        cmd.extend(["--jimu-grid-relation-count", str(grid_relation_count)])
        cmd.extend(["--jimu-batch-fast-max-complete-chains", str(max_complete_chains)])
        if bool(getattr(args, "jimu_batch_fast_adaptive_complete_chains", True)):
            cmd.append("--jimu-batch-fast-adaptive-complete-chains")
        else:
            cmd.append("--no-jimu-batch-fast-adaptive-complete-chains")
        cmd.extend(
            [
                "--fast-chain-top-pairs",
                str(grid_relation_count),
                "--joint-search-max-feasible-chains",
                str(max_complete_chains),
                "--jimu-wall-final-contact-check-limit",
                str(max_complete_chains),
                "--no-fast-chain-allow-legacy-fallback",
                "--no-joint-search-primary-fallback-after-fast-ik-fail",
                "--release-pose-error-safe-retries",
                "0",
                "--empty-grasp-max-relocalize-retries",
                "0",
            ]
        )
    if bool(getattr(args, "jimu_grid16_relation_profile", False)) and not bool(
        getattr(args, "jimu_curobo_batch_fast_profile", False)
    ):
        cmd.append("--jimu-grid16-relation-profile")
        top_k = int(getattr(args, "jimu_grid16_motiongen_top_k", 0) or 0)
        if top_k > 0:
            cmd.extend(["--jimu-grid16-motiongen-top-k", str(top_k)])
    cmd.extend(["--jimu-release-pos-tol-m", str(getattr(args, "jimu_release_pos_tol_m", 0.010))])
    cmd.extend(["--jimu-release-rot-tol-deg", str(getattr(args, "jimu_release_rot_tol_deg", 10.0))])
    if bool(getattr(args, "jimu_fail_on_release_pose_error", True)):
        cmd.append("--jimu-fail-on-release-pose-error")
    else:
        cmd.append("--no-jimu-fail-on-release-pose-error")
    if bool(getattr(args, "jimu_attached_pose_use_robot_base_frame", True)):
        cmd.append("--jimu-attached-pose-use-robot-base-frame")
    else:
        cmd.append("--no-jimu-attached-pose-use-robot-base-frame")
    cmd.extend(["--jimu-placed-piece-body-type", str(getattr(args, "jimu_placed_piece_body_type", "kinematic"))])
    cmd.extend(["--jimu-placed-piece-linear-damping", str(getattr(args, "jimu_placed_piece_linear_damping", 8.0))])
    cmd.extend(["--jimu-placed-piece-angular-damping", str(getattr(args, "jimu_placed_piece_angular_damping", 6.0))])
    cmd.extend(["--jimu-placed-piece-collision-box-scale", str(getattr(args, "jimu_placed_piece_collision_box_scale", 0.95))])
    cmd.extend(["--jimu-placed-piece-warn-drift-m", str(getattr(args, "jimu_placed_piece_warn_drift_m", 0.0010))])
    cmd.extend(["--jimu-placed-piece-max-drift-m", str(getattr(args, "jimu_placed_piece_max_drift_m", 0.0030))])
    cmd.extend(["--jimu-placed-piece-max-rot-drift-deg", str(getattr(args, "jimu_placed_piece_max_rot_drift_deg", 3.0))])
    if bool(getattr(args, "jimu_fail_on_placed_piece_drift", True)):
        cmd.append("--jimu-fail-on-placed-piece-drift")
    else:
        cmd.append("--no-jimu-fail-on-placed-piece-drift")
    if bool(getattr(args, "jimu_stabilize_placed_piece_velocity", True)):
        cmd.append("--jimu-stabilize-placed-piece-velocity")
    else:
        cmd.append("--no-jimu-stabilize-placed-piece-velocity")
    if bool(getattr(args, "jimu_fail_on_placed_piece_robot_contact", True)):
        cmd.append("--jimu-fail-on-placed-piece-robot-contact")
    else:
        cmd.append("--no-jimu-fail-on-placed-piece-robot-contact")
    if bool(getattr(args, "jimu_final_state_collision_check", True)):
        cmd.append("--jimu-final-state-collision-check")
    else:
        cmd.append("--no-jimu-final-state-collision-check")
    cmd.extend(["--jimu-final-state-penetration-tol-m", str(getattr(args, "jimu_final_state_penetration_tol_m", 0.0005))])
    if bool(getattr(args, "skip_return_to_cycle_start", True)):
        cmd.append("--skip-return-to-cycle-start")
    else:
        cmd.append("--no-strict-return-to-cycle-start")
    if preset.name != "four_wall" and (
        bool(getattr(args, "jimu_grid16_relation_profile", False))
        or bool(getattr(args, "jimu_curobo_batch_fast_profile", False))
    ):
        cmd.append("--jimu-parallel-grasp-place")
    elif preset.name != "four_wall":
        cmd.extend(["--no-jimu-parallel-grasp-place", "--jimu-place-symmetry-enabled", "--fast-chain-allow-legacy-fallback"])
        if args.scripted_sim_fallback:
            cmd.append("--jimu-scripted-sim-fallback")
            cmd.extend(["--jimu-scripted-sim-preempt-min-layer", str(scripted_preempt_min_layer(args, preset))])
            after_cycle = scripted_preempt_after_cycle(args, preset)
            if after_cycle > 0:
                cmd.extend(["--jimu-scripted-sim-preempt-after-cycle", str(after_cycle)])
        else:
            cmd.append("--no-jimu-scripted-sim-fallback")
    if not args.interactive_step:
        cmd.append("--auto-execute")
    cmd.extend(normalized_extra_args(args.extra_args))
    return cmd


def build_child_env(args: argparse.Namespace, assets: RuntimeAssets) -> dict[str, str]:
    env = dict(os.environ)
    env["SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_CUROBO"] = "0.7.8.post1.dev0"
    env["SETUPTOOLS_SCM_PRETEND_VERSION"] = "0.7.8.post1.dev0"
    if not args.use_external_maniskill_env:
        env["JIMU_PORTABLE_REPRO_DIR"] = str(assets.portable_repro)
    if getattr(args, "sim_motion_video_capture_human_camera", False):
        env["JIMU_SIM_MOTION_VIDEO_CAPTURE_HUMAN_CAMERA"] = "1"
    if getattr(args, "record_sim_motion_video", False):
        env["JIMU_SIM_MOTION_SAVE_STEP_FRAMES"] = "1"
    return env


def compose_video_from_saved_frames(video_path: Path, *, fps: float) -> bool:
    frames_root = video_path.with_suffix("")
    frames_dir = frames_root.parent / f"{frames_root.name}_frames"
    if not frames_dir.exists():
        return False
    frame_paths = sorted(frames_dir.glob("step_*.png"))
    if not frame_paths:
        return False
    try:
        import imageio.v2 as imageio

        video_path.parent.mkdir(parents=True, exist_ok=True)
        with imageio.get_writer(
            str(video_path),
            fps=float(max(fps, 1.0)),
            codec="libx264",
            quality=8,
            macro_block_size=8,
        ) as writer:
            for frame_path in frame_paths:
                writer.append_data(imageio.imread(frame_path))
        print(f"[sim video] composed {len(frame_paths)} saved frame(s): {video_path}")
        return True
    except Exception as exc:
        print(f"[sim video] failed to compose saved frames into mp4: {type(exc).__name__}: {exc}")
        print(f"[sim video] frame images: {frames_dir}")
        return False


def run_child_process(cmd: list[str], env: dict[str, str], args: argparse.Namespace) -> int:
    timeout_s = float(max(getattr(args, "case_timeout_s", 0.0) or 0.0, 0.0))
    proc = subprocess.Popen(cmd, env=env)
    try:
        return proc.wait(timeout=timeout_s if timeout_s > 0 else None)
    except subprocess.TimeoutExpired:
        print(f"[timeout] child exceeded case timeout {timeout_s:.1f}s; terminating process")
        proc.kill()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        run_dir = getattr(args, "_active_run_dir", None)
        if run_dir:
            timeout_path = Path(run_dir) / "case_timeout.json"
            timeout_path.write_text(
                json.dumps(
                    {
                        "timeout": True,
                        "case_timeout_s": timeout_s,
                        "command": subprocess.list2cmdline(cmd),
                        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        return 124


def run_replay_video(runtime: RuntimeFiles, assets: RuntimeAssets, args: argparse.Namespace, env: dict[str, str], trace_path: Path) -> int:
    video_path = args.sim_motion_video_path or (assets.run_dir / "four_wall_full_flow.mp4")
    frames_dir = video_path.with_suffix("").parent / f"{video_path.with_suffix('').name}_frames"
    preset = structure_preset_from_args(args)
    replay_cmd = [
        str(args.python),
        "-B",
        str(runtime.root / "four_wall_task.py"),
        "--lerobot-root",
        str(runtime.root),
        "--render-mode",
        args.video_render_mode or args.render_mode,
        "--jimu-build-layers",
        "first",
        "--jimu-structure-preset",
        jimu_structures.CUSTOM_ROOM_GRID_PRESET if preset.custom_layout is not None else preset.name,
        "--jimu-mesh-file",
        str(assets.mesh),
        "--sam6d-fixed-scene-result-file",
        str(runtime.scene_json),
        "--camera-extrinsic-opencv-path",
        str(assets.camera),
        "--bridge-script-path",
        str(runtime.root / "foundationpose_bridge.py"),
        "--pick-script-path",
        str(runtime.root / "grasp_planner.py"),
        "--urdf-path",
        str(args.rm75_urdf),
        "--curobo-rm75-urdf",
        str(runtime.curobo_urdf),
        "--curobo-rm75-robot-cfg",
        str(runtime.curobo_robot_cfg),
        "--curobo-root",
        str(args.curobo_root),
        "--debug-dir",
        str(assets.run_dir),
        "--failure-render-dir",
        str(assets.run_dir),
        "--sim-motion-mode",
        "teleport",
        "--replay-motion-trace",
        str(trace_path),
        "--replay-motion-video-path",
        str(video_path),
        "--replay-motion-frames-dir",
        str(frames_dir),
        "--replay-motion-fps",
        str(args.sim_motion_video_fps),
        "--replay-motion-every-n",
        str(args.sim_motion_video_every_n),
        "--jimu-wall-bottom-clearance-m",
        str(args.jimu_wall_bottom_clearance_m),
        "--jimu-wall-side-clearance-m",
        str(args.jimu_wall_side_clearance_m),
    ]
    if preset.custom_layout is not None:
        replay_cmd.extend(
            [
                "--jimu-custom-structure-name",
                preset.custom_layout.name,
                "--jimu-custom-room-layers",
                str(preset.custom_layout.layers),
                "--jimu-custom-room-cells",
                ";".join(f"{cell[0]},{cell[1]}" for cell in preset.custom_layout.cells),
            ]
        )
    if args.use_external_maniskill_env:
        replay_cmd.append("--no-jimu-portable-maniskill-env")
    else:
        replay_cmd.extend(["--extra-maniskill-package-root", str(assets.portable_repro / "maniskill_env" / "mani_skill")])
    if not args.interactive_step:
        replay_cmd.append("--auto-execute")
    replay_cmd.extend(normalized_extra_args(args.extra_args))
    (assets.run_dir / "replay_command.txt").write_text(subprocess.list2cmdline(replay_cmd), encoding="utf-8")
    return subprocess.run(replay_cmd, check=False, env=env).returncode


def sim_motion_video_paths(assets: RuntimeAssets, args: argparse.Namespace) -> tuple[Path, Path]:
    video_path = args.sim_motion_video_path or (assets.run_dir / "four_wall_full_flow.mp4")
    frames_root = video_path.with_suffix("")
    frames_dir = frames_root.parent / f"{frames_root.name}_frames"
    return video_path, frames_dir


def compose_sim_motion_video(video_path: Path, frames_dir: Path, *, fps: float) -> int:
    frame_paths = sorted(frames_dir.glob("step_*.png"))
    if not frame_paths:
        print(f"[sim video] no step frames found: {frames_dir}")
        return 1
    try:
        import imageio.v2 as imageio

        video_path.parent.mkdir(parents=True, exist_ok=True)
        with imageio.get_writer(
            str(video_path),
            fps=float(max(fps, 1.0)),
            codec="libx264",
            quality=8,
            macro_block_size=8,
        ) as writer:
            for frame_path in frame_paths:
                writer.append_data(imageio.imread(frame_path))
        print(f"[sim video] saved {len(frame_paths)} frame(s): {video_path}")
        print(f"[sim video] frame images: {frames_dir}")
        return 0
    except Exception as exc:
        print(f"[sim video] failed to compose mp4: {type(exc).__name__}: {exc}")
        print(f"[sim video] frame images: {frames_dir}")
        return 1


def finalize_sim_motion_video(
    runtime: RuntimeFiles,
    assets: RuntimeAssets,
    args: argparse.Namespace,
    env: dict[str, str],
    trace_path: Path,
    child_code: int,
) -> int:
    video_path, frames_dir = sim_motion_video_paths(assets, args)
    compose_code = compose_sim_motion_video(video_path, frames_dir, fps=args.sim_motion_video_fps)
    if compose_code == 0:
        return child_code
    if trace_path.exists():
        print(f"[sim video] composing from live frames failed; replaying trace for video: {trace_path}")
        replay_code = run_replay_video(runtime, assets, args, env, trace_path)
        if replay_code == 0:
            return child_code
        print(f"[sim video] replay video failed with code {replay_code}")
        if child_code != 0:
            return child_code
        return replay_code
    print(f"[sim video] no motion trace found for replay: {trace_path}")
    if child_code != 0:
        return child_code
    return compose_code


def run_four_wall(args: argparse.Namespace) -> int:
    assets = resolve_assets(args)
    preset = structure_preset_from_args(args)
    validate_inputs(args, assets)
    assets.run_dir.mkdir(parents=True, exist_ok=True)
    args._active_run_dir = str(assets.run_dir)
    if args.keep_runtime_dir:
        runtime_root = assets.run_dir / f"runtime_{time.strftime('%Y%m%d_%H%M%S')}"
        runtime_root.mkdir(parents=True, exist_ok=True)
        runtime = prepare_runtime_files(runtime_root, args, assets, preset)
        cmd = build_child_command(args, assets, runtime)
        trace_path = assets.run_dir / "motion_trace.jsonl"
        if args.record_sim_motion_video:
            if trace_path.exists():
                trace_path.unlink()
            cmd.extend(["--sim-motion-trace-path", str(trace_path)])
        (assets.run_dir / "child_command.txt").write_text(subprocess.list2cmdline(cmd), encoding="utf-8")
        env = build_child_env(args, assets)
        video_path, frames_dir = sim_motion_video_paths(assets, args)
        if args.record_sim_motion_video:
            env["JIMU_SIM_MOTION_STEP_FRAMES_DIR"] = str(frames_dir)
            env["JIMU_SIM_MOTION_VIDEO_EVERY_N"] = str(args.sim_motion_video_every_n)
            if frames_dir.exists():
                for frame_path in frames_dir.glob("step_*.png"):
                    frame_path.unlink()
        code = run_child_process(cmd, env, args)
        if args.record_sim_motion_video:
            return finalize_sim_motion_video(runtime, assets, args, env, trace_path, code)
        return code
    with tempfile.TemporaryDirectory(prefix="jimu_four_wall_src_") as temp_dir:
        runtime = prepare_runtime_files(Path(temp_dir), args, assets, preset)
        cmd = build_child_command(args, assets, runtime)
        trace_path = assets.run_dir / "motion_trace.jsonl"
        if args.record_sim_motion_video:
            if trace_path.exists():
                trace_path.unlink()
            cmd.extend(["--sim-motion-trace-path", str(trace_path)])
        (assets.run_dir / "child_command.txt").write_text(subprocess.list2cmdline(cmd), encoding="utf-8")
        env = build_child_env(args, assets)
        video_path, frames_dir = sim_motion_video_paths(assets, args)
        if args.record_sim_motion_video:
            env["JIMU_SIM_MOTION_STEP_FRAMES_DIR"] = str(frames_dir)
            env["JIMU_SIM_MOTION_VIDEO_EVERY_N"] = str(args.sim_motion_video_every_n)
            if frames_dir.exists():
                for frame_path in frames_dir.glob("step_*.png"):
                    frame_path.unlink()
        code = run_child_process(cmd, env, args)
        if args.record_sim_motion_video:
            return finalize_sim_motion_video(runtime, assets, args, env, trace_path, code)
        return code


def main() -> int:
    args = parse_args()
    if args.list_structure_presets:
        print_structure_presets()
        return 0
    return run_four_wall(args)


if __name__ == "__main__":
    raise SystemExit(main())
