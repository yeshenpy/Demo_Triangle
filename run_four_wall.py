from __future__ import annotations

import argparse
import copy
import csv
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
CENTER_FLOOR_EXPANDED_ROOF_PRESET = "center_floor_expanded_roof"
CENTER_FLOOR_EXPANSION_CELLS = ((0, 0), (-1, 0), (0, 1), (1, 0), (0, -1))
CENTER_FLOOR_EXPANDED_ROOF_WALL_BOTTOM_CLEARANCE_M = 0.0065
STRUCTURE_PRESET_CHOICES = (
    "four_wall",
    CENTER_FLOOR_EXPANDED_ROOF_PRESET,
    *jimu_structures.STRUCTURE_PRESET_CHOICES,
    *LEGACY_STRUCTURE_CHOICES,
)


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
        "--run-dir-root",
        type=Path,
        default=None,
        help="Optional root directory for per-run artifacts. Defaults to the repository runs directory.",
    )
    parser.add_argument(
        "--planning-profile-dir",
        type=Path,
        default=None,
        help="Optional child planning profile directory. Defaults to the child runtime default.",
    )
    parser.add_argument(
        "--planning-profile-in-memory-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Collect child planning profile records in memory for final reports without per-record JSONL writes.",
    )
    parser.add_argument(
        "--structure-preset",
        choices=(*STRUCTURE_PRESET_CHOICES, jimu_structures.CUSTOM_ROOM_GRID_PRESET),
        default="four_wall",
        help="Jimu structure to assemble. four_wall preserves the original task.",
    )
    parser.add_argument(
        "--jimu-build-layers",
        choices=["first", "two"],
        default="first",
        help="For four_wall, first builds four square walls; two also builds four second-layer pieces.",
    )
    parser.add_argument(
        "--jimu-second-layer-triangle-profile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="For four_wall two-layer builds, use four red isosceles triangle panels as the second-layer pieces.",
    )
    parser.add_argument(
        "--jimu-start-from-built-first-layer",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Debug second-layer assembly only: pre-place the first-layer four walls at their target poses and run only second-layer roles.",
    )
    parser.add_argument(
        "--jimu-center-floor-expanded-roof",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Build the center-floor expanded roof task: one initial center floor, four placed "
            "surrounding floor panels, four center shared-edge walls, then four second-layer triangles."
        ),
    )
    parser.add_argument(
        "--jimu-build-stage",
        choices=["all", "floor_expansion_only"],
        default="all",
        help="Restrict the center-floor expanded task to a stage for validation.",
    )
    parser.add_argument(
        "--jimu-table-floor-grasp-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Debug the front-face grasp on the existing tabletop center floor only.",
    )
    parser.add_argument(
        "--jimu-table-floor-physics-lift-probe",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Debug true physics grasp/lift on the initial tabletop floor in front of the robot, without source refill or attach.",
    )
    parser.add_argument("--jimu-table-floor-physics-lift-height-m", type=float, default=0.050)
    parser.add_argument("--jimu-table-floor-physics-min-object-lift-m", type=float, default=0.015)
    parser.add_argument("--jimu-table-floor-physics-min-grasp-force-n", type=float, default=0.05)
    parser.add_argument(
        "--jimu-table-floor-physics-close-only-probe",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="For the tabletop floor physics probe, stop after the gripper reaches the target pad gap and records a hold.",
    )
    parser.add_argument(
        "--jimu-table-floor-physics-sustain-close-force-probe",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="After the tabletop floor close-only probe, keep increasing close command and record pad-object contact forces.",
    )
    parser.add_argument(
        "--jimu-table-floor-physics-visual-height-offsets-m",
        type=float,
        nargs="*",
        default=None,
        help="Optional debug-only ordered TCP Z offsets for tabletop floor front-face grasp probes.",
    )
    parser.add_argument(
        "--jimu-table-floor-physics-visual-lateral-offsets-m",
        type=float,
        nargs="*",
        default=None,
        help="Optional debug-only ordered TCP lateral offsets for tabletop floor front-face grasp probes.",
    )
    parser.add_argument(
        "--jimu-table-floor-physics-visual-approach-offsets-m",
        type=float,
        nargs="*",
        default=None,
        help="Optional debug-only ordered TCP approach offsets for tabletop floor front-face grasp probes.",
    )
    parser.add_argument(
        "--jimu-table-floor-physics-object-z-offset-m",
        type=float,
        default=0.0,
        help="Optional debug-only initial active-object Z offset for tabletop floor physics probes.",
    )
    parser.add_argument(
        "--jimu-floor-front-face-flat-place",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "For center-floor expansion, use direct front-face/broad-face floor grasping "
            "and flat placement instead of the legacy floor edge-drop release."
        ),
    )
    parser.add_argument("--jimu-floor-front-face-pad-gap-tol-m", type=float, default=0.0015)
    parser.add_argument("--jimu-floor-front-face-pad-origin-inner-offset-m", type=float, default=0.009)
    parser.add_argument("--jimu-floor-front-face-tip-clearance-tol-m", type=float, default=0.001)
    parser.add_argument("--jimu-floor-front-face-center-approach-min-dot", type=float, default=0.98)
    parser.add_argument("--jimu-floor-front-face-pad-half-size-m", type=float, default=0.0030)
    parser.add_argument("--jimu-floor-front-face-max-sim-close-value", type=float, default=0.98)
    parser.add_argument("--jimu-floor-front-face-fixed-sim-close-value", type=float, default=None)
    parser.add_argument("--jimu-floor-front-face-visual-debug-continue-after-grasp-gate", action="store_true", default=False)
    parser.add_argument(
        "--jimu-floor-front-face-max-close-fraction",
        type=float,
        default=0.85,
        help=(
            "Reject floor front-face grasps that visually close too near the fully-closed gripper state. "
            "The floor grasp should clamp the square face span, not pinch the thin 6.5mm edge."
        ),
    )
    parser.add_argument("--jimu-floor-front-face-real-contact-probe", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-floor-front-face-real-contact-gate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--jimu-floor-front-face-real-contact-height-offsets-m",
        type=float,
        nargs="*",
        default=[0.0],
        help="Height offsets scanned by the floor front-face true-contact close probe.",
    )
    parser.add_argument(
        "--jimu-floor-front-face-real-contact-close-offsets",
        type=float,
        nargs="*",
        default=[0.0, 0.02, 0.04],
        help="Sim gripper close-value offsets scanned by the floor front-face true-contact close probe.",
    )
    parser.add_argument(
        "--jimu-floor-front-face-real-contact-approach-offsets-m",
        type=float,
        nargs="*",
        default=[-0.010, -0.008, -0.006, -0.004, -0.002, 0.0, 0.002, 0.004],
        help="Approach-axis offsets scanned by the floor front-face true-contact close probe.",
    )
    parser.add_argument("--jimu-floor-front-face-real-contact-min-force-n", type=float, default=0.05)
    parser.add_argument("--jimu-floor-front-face-real-contact-max-object-shift-m", type=float, default=0.012)
    parser.add_argument("--jimu-floor-front-face-real-contact-allow-gap-proxy", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-floor-front-face-real-contact-max-clamp-margin-m", type=float, default=0.0015)
    parser.add_argument("--jimu-floor-front-face-real-contact-max-air-gap-m", type=float, default=0.00010)
    parser.add_argument("--jimu-fail-on-robot-table-collision", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-robot-table-collision-z-m", type=float, default=0.0)
    parser.add_argument("--jimu-robot-table-collision-clearance-m", type=float, default=0.00025)
    parser.add_argument(
        "--jimu-full-roof-fast-v7",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Run the strict full Jimu roof benchmark profile: first-layer square walls plus "
            "second-layer triangle walls in one continuous scene, with lean generic candidate budgets."
        ),
    )
    parser.add_argument(
        "--jimu-full-roof-robust-fast-v9",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Stable full Jimu roof profile for robust-fast validation. Uses the v7 strict path with "
            "Grid24, triangle slots24, and fixed CUDA graph batch32."
        ),
    )
    parser.add_argument(
        "--jimu-full-roof-robust-fast-v10",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Stable full Jimu roof profile with v10 native-stage checkpointing and CUDA graph "
            "solver lifecycle isolation. Inherits the v9 Grid24/slots24/fixed32 profile."
        ),
    )
    parser.add_argument(
        "--jimu-full-roof-robust-reliable-v11",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Robust-reliable full Jimu roof profile. Inherits v10 and suppresses dynamic triangle "
            "attached-object collision-link toggles that can destabilize native CuRobo state."
        ),
    )
    parser.add_argument(
        "--jimu-full-roof-robust-reliable-v12",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Robust-reliable full Jimu roof profile. Inherits v11 and suppresses triangle "
            "attached-object sphere cache/restore native calls while keeping strict collision checks."
        ),
    )
    parser.add_argument(
        "--jimu-stable-native-v14-hard-refresh",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Experimental v14 diagnostic path: rebuild a fresh native planner state before triangle "
            "transport-hover MotionGen without changing candidates or strict gates."
        ),
    )
    parser.add_argument(
        "--jimu-stable-native-v14-subprocess-motiongen",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Experimental v14 diagnostic path: run small floor/triangle transport-hover MotionGen calls "
            "from captured replay artifacts in a fresh subprocess."
        ),
    )
    parser.add_argument("--jimu-stable-native-v14-subprocess-motiongen-max-candidates", type=int, default=1)
    parser.add_argument("--jimu-stable-native-v14-subprocess-motiongen-timeout-s", type=float, default=90.0)
    parser.add_argument(
        "--jimu-stable-native-v14-skip-pose-batch-after-q-goal-fail",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Experimental v14 diagnostic path: for tiny triangle transport-hover batches, skip "
            "pose-batch MotionGen after every q-goal prefilter MotionGen failed."
        ),
    )
    parser.add_argument("--jimu-stable-native-v14-skip-pose-batch-max-candidates", type=int, default=1)
    parser.add_argument(
        "--jimu-stable-native-v14-skip-tiny-triangle-transport-motiongen",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Experimental v14 diagnostic path: skip tiny triangle transport-hover MotionGen batches and continue ranked chain search.",
    )
    parser.add_argument("--jimu-stable-native-v14-skip-tiny-triangle-transport-motiongen-max-candidates", type=int, default=1)
    parser.add_argument(
        "--jimu-replay-collision-world-update-case",
        type=Path,
        default=None,
        help="Replay a captured Jimu collision-world update case JSON and exit without running an episode.",
    )
    parser.add_argument(
        "--jimu-stable-native-v15-session-reset-before-triangle-transport",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Experimental v15 diagnostic path: rebuild the active CuRobo native session before "
            "floor/triangle transport-hover without changing candidates or strict gates."
        ),
    )
    parser.add_argument(
        "--jimu-stable-native-v16-layer-process-isolation",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Experimental v16 diagnostic path: run first-layer square walls and second-layer "
            "triangles in separate fresh child processes while preserving strict gates."
        ),
    )
    parser.add_argument(
        "--jimu-stable-native-v16-parallel-phases",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Experimental v16 speed path: when layer-process isolation is enabled, run the "
            "first-layer child and prebuilt-second-layer child concurrently. No-video only."
        ),
    )
    parser.add_argument(
        "--jimu-full-roof-fast-report-dir",
        type=Path,
        default=Path("D:/codex_media/jimu"),
        help="Directory for full-roof fast v7 wall-clock timing reports.",
    )
    parser.add_argument(
        "--jimu-full-roof-fast-quiet-child-stdout",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="For no-video full-roof fast v7 runs, keep terminal output compact and write verbose child logs to the run directory.",
    )
    parser.add_argument(
        "--jimu-full-roof-fast-write-detail-log",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Write suppressed full-roof fast per-cycle stdout to a detail log for diagnostics. Disabled for timing runs.",
    )
    parser.add_argument(
        "--jimu-triangle-pair-first-direct-transport-before-lift",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="For triangle pair-first chains, try ranked direct transport before the generic start-lift recovery.",
    )
    parser.add_argument(
        "--jimu-robust-scan-grid",
        choices=["none", "hard3cm", "diag5cm", "diag8cm", "both"],
        default="none",
        help="Run a no-video robust XY scan instead of one episode. hard3cm uses a 9-point +/-3cm grid; diag5cm/diag8cm use 9-point diagnostic grids.",
    )
    parser.add_argument(
        "--jimu-robust-scan-repeats",
        type=int,
        default=3,
        help="Repeat count per robust scan point. Native-crash diagnostic retries are recorded separately and do not erase the failed attempt.",
    )
    parser.add_argument(
        "--jimu-robust-scan-report-dir",
        type=Path,
        default=Path("D:/codex_media/jimu"),
        help="Directory for robust scan CSV/JSON summaries.",
    )
    parser.add_argument(
        "--jimu-robust-scan-native-crash-retry",
        type=int,
        default=1,
        help="Diagnostic reruns after a native crash. The crashed attempt remains a failed counted sample.",
    )
    parser.add_argument(
        "--jimu-full-roof-v9-disable-native-fd-stdout-suppression",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="For robust-fast v9, avoid low-level file-descriptor stdout/stderr redirection around native CuRobo calls.",
    )
    parser.add_argument(
        "--jimu-full-roof-disable-native-fd-stdout-suppression",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="For robust-fast full-roof profiles, avoid low-level file-descriptor stdout/stderr redirection around native CuRobo calls.",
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
        default=True,
        help="Sync robot qpos and the attached payload to each planned playback frame before video rendering so visual validation follows the collision-checked plan.",
    )
    parser.add_argument(
        "--sim-motion-render-sync-every-n",
        type=int,
        default=0,
        help="For no-video playback, call scene.update_render every N env.step calls without capturing frames. 0 disables it.",
    )
    parser.add_argument(
        "--jimu-validate-fused-place-before-playback",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run an extra dense validation immediately before dry-run fused place playback.",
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
        "--sim-motion-suppress-solver-stdout",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Suppress verbose solver stdout in no-video fast benchmark runs while keeping summary reports.",
    )
    parser.add_argument(
        "--sim-motion-suppress-step-stdout",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Suppress per-step simulation playback stdout in no-video fast benchmark runs.",
    )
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
        "--jimu-square-wall-xy-robust-v1",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable the first-layer square-wall XY robust candidate/ranking profile. Defaults on for four_wall first-layer runs.",
    )
    parser.add_argument(
        "--jimu-square-wall-robust-report-dir",
        type=Path,
        default=Path("D:/codex_media/jimu"),
        help="Directory for square-wall robust JSONL diagnostic reports.",
    )
    parser.add_argument(
        "--jimu-square-wall-robust-wide-budget",
        choices=["auto", "off", "on"],
        default="auto",
        help="Square-wall robust budget mode. auto uses the balanced fast profile; on restores the wider diagnostic budget.",
    )
    parser.add_argument(
        "--jimu-square-wall-robust-fast-v2",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the balanced square-wall robust speed profile: Grid48/top8 by default, with strict gates unchanged.",
    )
    parser.add_argument(
        "--jimu-square-wall-robust-fast-top-pairs",
        type=int,
        default=8,
        help="Square-wall robust fast mode: maximum ranked IK chains sent to sequential MotionGen before declaring failure.",
    )
    parser.add_argument(
        "--skip-return-to-cycle-start",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="After each successful place, continue from the post-place clearance pose instead of returning home.",
    )
    parser.add_argument("--jimu-refill-source-enabled", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-source-stack-mode", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-refill-slot-xy", type=float, nargs=2, default=[-0.615, -0.25])
    parser.add_argument("--jimu-triangle-refill-slot-xy", type=float, nargs=2, default=None)
    parser.add_argument(
        "--jimu-show-source-slot-preview",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="In goal-preview-only mode, also render one square source piece and one triangle source piece at their refill slots.",
    )
    parser.add_argument("--jimu-refill-inventory-xy", type=float, nargs=2, default=[-0.60, 0.0])
    parser.add_argument("--jimu-refill-inventory-count", type=int, default=20)
    parser.add_argument("--jimu-refill-inventory-cols", type=int, default=5)
    parser.add_argument("--jimu-refill-inventory-spacing", type=float, default=0.018)
    parser.add_argument("--jimu-triangle-side-grasp-enabled", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-triangle-side-grasp-offsets-m", type=float, nargs="*", default=[0.016, 0.024, 0.032, 0.040])
    parser.add_argument("--jimu-triangle-side-grasp-height-shifts-m", type=float, nargs="*", default=[0.010, -0.005, -0.020])
    parser.add_argument("--jimu-triangle-side-grasp-width-offsets-m", type=float, nargs="*", default=[0.0, 0.008, -0.008, 0.016, -0.016, 0.024, -0.024])
    parser.add_argument("--jimu-triangle-apex-horizontal-grasp-enabled", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-triangle-apex-horizontal-grasp-down-offsets-m", type=float, nargs="*", default=[0.010, 0.020, 0.030])
    parser.add_argument("--jimu-triangle-apex-horizontal-grasp-standoffs-m", type=float, nargs="*", default=[0.0035])
    parser.add_argument("--jimu-triangle-apex-horizontal-grasp-width-compensations-m", type=float, nargs="*", default=[0.016, 0.014, 0.018])
    parser.add_argument("--jimu-triangle-apex-horizontal-grasp-min-contact-half-width-m", type=float, default=0.0060)
    parser.add_argument("--jimu-triangle-topdown-apex-down-offsets-m", type=float, nargs="*", default=[0.100, 0.080, 0.065, 0.050, 0.035, 0.020, 0.012, 0.028])
    parser.add_argument("--jimu-triangle-topdown-width-offsets-m", type=float, nargs="*", default=[0.0, 0.006, -0.006, 0.012, -0.012, 0.024, -0.024, 0.034, -0.034])
    parser.add_argument("--jimu-triangle-topdown-approach-offsets-m", type=float, nargs="*", default=[0.0, 0.008, -0.008])
    parser.add_argument("--jimu-triangle-topdown-tcp-up-offsets-m", type=float, nargs="*", default=[0.015, 0.030, 0.045, 0.060, 0.080])
    parser.add_argument("--jimu-triangle-place-side-distances-m", type=float, nargs="*", default=[0.015, 0.025, 0.040, 0.060, 0.080])
    parser.add_argument("--jimu-triangle-side-place-apex-down-offsets-m", type=float, nargs="*", default=[0.105, 0.115, 0.090, 0.075, 0.060, 0.045])
    parser.add_argument("--jimu-triangle-place-oblique-z-offsets-m", type=float, nargs="*", default=[0.040, 0.070, 0.100])
    parser.add_argument("--jimu-triangle-place-topdown-heights-m", type=float, nargs="*", default=[0.080, 0.060, 0.040, 0.020, 0.010])
    parser.add_argument("--jimu-triangle-outside-path-tcp-insets-m", type=float, nargs="*", default=[0.016, 0.024, 0.032, 0.008])
    parser.add_argument("--jimu-triangle-outside-path-tcp-up-offsets-m", type=float, nargs="*", default=[0.015, 0.030, 0.045])
    parser.add_argument("--jimu-triangle-target-paired-candidate-limit", type=int, default=320)
    parser.add_argument("--jimu-triangle-parallel-place-sources-per-grasp", type=int, default=16)
    parser.add_argument("--jimu-triangle-start-lift-distances-m", type=float, nargs="*", default=[0.130, 0.080, 0.040])
    parser.add_argument("--jimu-triangle-strict-post-place-clearance", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-triangle-robust-v3", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-triangle-robust-v4", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-triangle-robust-complete-chains", type=int, default=3)
    parser.add_argument("--jimu-triangle-robust-min-complete-chains", type=int, default=2)
    parser.add_argument("--jimu-triangle-robust-adaptive-chain-cap", type=int, default=5)
    parser.add_argument("--jimu-triangle-robust-held-sweep-expand-threshold", type=int, default=3)
    parser.add_argument("--jimu-triangle-robust-final-contact-checks", type=int, default=8)
    parser.add_argument("--jimu-triangle-robust-held-sweep-reject-penalty", type=float, default=2.0)
    parser.add_argument("--jimu-triangle-robust-report", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-triangle-robust-report-dir", type=Path, default=Path("D:/codex_media/jimu"))
    parser.add_argument("--jimu-triangle-fast-onepass", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-triangle-fast-v6", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-triangle-fast-primary-only-first-pass", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--jimu-triangle-fast-v6-relation-slots", type=int, default=48)
    parser.add_argument("--jimu-triangle-fast-max-motiongen-chains", type=int, default=4)
    parser.add_argument("--jimu-triangle-fast-wide-fallback-families", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--jimu-triangle-diagnostic-broad-scan", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--jimu-strict-final-contact-gripper-collision", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-strict-gripper-world-collision", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-strict-attached-object-world-collision", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-fail-on-held-piece-placed-piece-overlap", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-check-held-piece-overlap-during-release", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-held-piece-overlap-penetration-tol-m", type=float, default=0.00025)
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
    parser.add_argument("--jimu-release-pos-tol-m", type=float, default=0.005)
    parser.add_argument("--jimu-release-rot-tol-deg", type=float, default=5.0)
    parser.add_argument(
        "--jimu-partial-open-during-post-place-clearance",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Release with partial opening, retreat, then fully open after clearance.",
    )
    parser.add_argument("--jimu-release-partial-open-fraction", type=float, default=0.70)
    parser.add_argument("--jimu-partial-open-target-width-factor", type=float, default=2.0)
    parser.add_argument("--jimu-floor-edge-drop-tilt-degs", type=float, nargs="+", default=[30.0, 20.0, 40.0])
    parser.add_argument("--jimu-floor-edge-drop-axis-offsets-m", type=float, nargs="+", default=[0.0])
    parser.add_argument("--jimu-floor-edge-drop-gap-offsets-m", type=float, nargs="+", default=[0.0])
    parser.add_argument("--jimu-floor-edge-drop-pre-place-distances-m", type=float, nargs="+", default=[0.050])
    parser.add_argument("--jimu-floor-edge-drop-min-edge-overlap-ratio", type=float, default=0.85)
    parser.add_argument("--jimu-floor-edge-drop-max-target-deviation-m", type=float, default=0.020)
    parser.add_argument(
        "--jimu-floor-edge-drop-expanded-sampler",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable wider floor edge-drop edge/offset/pre-place sampling for diagnostics after the stable main sampler fails.",
    )
    parser.add_argument("--jimu-floor-edge-drop-primary-contact-limit", type=int, default=1)
    parser.add_argument("--jimu-floor-edge-drop-expanded-contact-limit", type=int, default=6)
    parser.add_argument("--jimu-floor-edge-drop-max-release-variants", type=int, default=12)
    parser.add_argument("--jimu-floor-edge-drop-transport-batch-size", type=int, default=1)
    parser.add_argument("--jimu-full-open-after-post-place-clearance", action=argparse.BooleanOptionalAction, default=True)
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
    args = parser.parse_args()
    wall_bottom_clearance_explicit = "--jimu-wall-bottom-clearance-m" in sys.argv[1:]
    build_order_explicit = "--jimu-build-order" in sys.argv[1:]
    floor_pad_gap_tol_explicit = "--jimu-floor-front-face-pad-gap-tol-m" in sys.argv[1:]
    partial_open_explicit = (
        "--jimu-partial-open-during-post-place-clearance" in sys.argv[1:]
        or "--no-jimu-partial-open-during-post-place-clearance" in sys.argv[1:]
    )
    if bool(getattr(args, "jimu_center_floor_expanded_roof", False)):
        args.structure_preset = CENTER_FLOOR_EXPANDED_ROOF_PRESET
        args.jimu_build_layers = "two"
        args.jimu_second_layer_triangle_profile = True
        args.jimu_full_roof_robust_reliable_v11 = True
        if not partial_open_explicit:
            args.jimu_partial_open_during_post_place_clearance = True
        args.jimu_full_open_after_post_place_clearance = True
        args.jimu_floor_front_face_flat_place = True
        args.jimu_floor_front_face_real_contact_probe = False
        args.jimu_floor_front_face_real_contact_gate = False
        if not build_order_explicit:
            args.jimu_build_order = "as_is"
        if not floor_pad_gap_tol_explicit:
            args.jimu_floor_front_face_pad_gap_tol_m = 0.0025
        if getattr(args, "jimu_floor_front_face_fixed_sim_close_value", None) is None:
            args.jimu_floor_front_face_fixed_sim_close_value = -0.485
        if getattr(args, "jimu_table_floor_physics_visual_height_offsets_m", None) is None:
            args.jimu_table_floor_physics_visual_height_offsets_m = [-0.010, -0.006, -0.014, -0.002, -0.018]
        if getattr(args, "jimu_table_floor_physics_visual_lateral_offsets_m", None) is None:
            args.jimu_table_floor_physics_visual_lateral_offsets_m = [0.011, 0.006, 0.016, 0.0, -0.006, -0.011]
        if getattr(args, "jimu_table_floor_physics_visual_approach_offsets_m", None) is None:
            args.jimu_table_floor_physics_visual_approach_offsets_m = [-0.034, -0.026, -0.042, -0.018]
        if not wall_bottom_clearance_explicit:
            args.jimu_wall_bottom_clearance_m = max(
                float(getattr(args, "jimu_wall_bottom_clearance_m", 0.003) or 0.003),
                CENTER_FLOOR_EXPANDED_ROOF_WALL_BOTTOM_CLEARANCE_M,
            )
    if not bool(getattr(args, "jimu_full_roof_v9_disable_native_fd_stdout_suppression", True)):
        args.jimu_full_roof_disable_native_fd_stdout_suppression = False
    if str(getattr(args, "jimu_robust_scan_grid", "none") or "none").lower() != "none":
        args.jimu_full_roof_robust_fast_v9 = True
    if bool(getattr(args, "jimu_stable_native_v16_layer_process_isolation", False)):
        args.jimu_full_roof_robust_reliable_v11 = True
    if bool(getattr(args, "jimu_full_roof_robust_reliable_v12", False)):
        args.jimu_full_roof_robust_reliable_v11 = True
    if bool(getattr(args, "jimu_full_roof_robust_reliable_v11", False)):
        args.jimu_full_roof_robust_fast_v10 = True
    if bool(getattr(args, "jimu_full_roof_robust_fast_v10", False)):
        args.jimu_full_roof_robust_fast_v9 = True
    if bool(getattr(args, "jimu_full_roof_robust_fast_v9", False)):
        args.jimu_full_roof_fast_v7 = True
    if bool(getattr(args, "jimu_full_roof_fast_v7", False)):
        args.structure_preset = (
            CENTER_FLOOR_EXPANDED_ROOF_PRESET
            if bool(getattr(args, "jimu_center_floor_expanded_roof", False))
            else "four_wall"
        )
        args.jimu_build_layers = "two"
        args.jimu_second_layer_triangle_profile = True
        args.jimu_start_from_built_first_layer = False
        args.jimu_curobo_batch_fast_profile = True
        args.jimu_grid16_relation_profile = True
        args.jimu_grid_relation_count = 32 if bool(getattr(args, "jimu_full_roof_robust_reliable_v12", False)) else 24
        args.jimu_batch_fast_max_complete_chains = 1
        args.jimu_batch_fast_adaptive_complete_chains = False
        args.jimu_square_wall_xy_robust_v1 = True
        args.jimu_square_wall_robust_wide_budget = "auto" if bool(getattr(args, "jimu_full_roof_robust_reliable_v12", False)) else "off"
        args.jimu_square_wall_robust_fast_v2 = True
        if bool(getattr(args, "jimu_full_roof_robust_reliable_v12", False)):
            args.jimu_square_wall_robust_fast_top_pairs = max(
                int(getattr(args, "jimu_square_wall_robust_fast_top_pairs", 8) or 8),
                12,
            )
        args.jimu_square_wall_robust_fast_top_pairs = min(
            max(int(getattr(args, "jimu_square_wall_robust_fast_top_pairs", 8) or 8), 1),
            12 if bool(getattr(args, "jimu_full_roof_robust_reliable_v12", False)) else 8,
        )
        args.jimu_triangle_fast_onepass = True
        args.jimu_triangle_fast_v6 = True
        args.jimu_triangle_fast_primary_only_first_pass = True
        args.jimu_triangle_fast_v6_relation_slots = min(
            max(int(getattr(args, "jimu_triangle_fast_v6_relation_slots", 24) or 24), 1),
            24,
        )
        args.jimu_triangle_fast_max_motiongen_chains = min(
            max(int(getattr(args, "jimu_triangle_fast_max_motiongen_chains", 4) or 4), 1),
            4,
        )
        args.jimu_triangle_fast_wide_fallback_families = False
        args.jimu_triangle_diagnostic_broad_scan = False
        args.jimu_triangle_robust_complete_chains = 1
        args.jimu_triangle_robust_min_complete_chains = 1
        args.jimu_triangle_robust_adaptive_chain_cap = 1
        args.jimu_triangle_robust_final_contact_checks = min(
            max(int(getattr(args, "jimu_triangle_robust_final_contact_checks", 4) or 4), 1),
            4,
        )
        args.jimu_triangle_target_paired_candidate_limit = min(
            max(int(getattr(args, "jimu_triangle_target_paired_candidate_limit", 64) or 64), 1),
            64,
        )
        args.jimu_triangle_parallel_place_sources_per_grasp = min(
            max(int(getattr(args, "jimu_triangle_parallel_place_sources_per_grasp", 4) or 4), 1),
            4,
        )
        args.jimu_triangle_start_lift_distances_m = [0.130]
        args.sim_motion_suppress_solver_stdout = True
        args.sim_motion_suppress_step_stdout = True
        args.jimu_full_roof_fast_quiet_child_stdout = True
        args.jimu_full_roof_fast_write_detail_log = False
        args.jimu_triangle_pair_first_direct_transport_before_lift = True
        if (
            str(getattr(args, "render_mode", "") or "").lower() == "none"
            and not bool(getattr(args, "record_sim_motion_video", False))
            and not any(token == "--sim-motion-playback-sleep" for token in sys.argv[1:])
        ):
            args.sim_motion_playback_sleep = 0.0
        args.planning_profile_in_memory_only = True
        args.jimu_validate_fused_place_before_playback = False
        args.jimu_release_pos_tol_m = 0.005
        args.jimu_release_rot_tol_deg = 5.0
        args.jimu_fail_on_release_pose_error = True
    if getattr(args, "jimu_square_wall_xy_robust_v1", None) is None:
        args.jimu_square_wall_xy_robust_v1 = (
            str(getattr(args, "structure_preset", "") or "") == "four_wall"
            and str(getattr(args, "jimu_build_layers", "") or "") == "first"
            and not bool(getattr(args, "jimu_second_layer_triangle_profile", False))
        )
    if (
        bool(getattr(args, "jimu_square_wall_xy_robust_v1", False))
        and bool(getattr(args, "jimu_square_wall_robust_fast_v2", True))
        and not any(token == "--sim-motion-playback-max-delta" for token in sys.argv[1:])
    ):
        args.sim_motion_playback_max_delta = max(float(args.sim_motion_playback_max_delta), 0.02)
    return args


def as_posix(path: Path) -> str:
    return str(path).replace("\\", "/")


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(str(path))


def structure_preset(name: str) -> StructurePreset:
    preset = jimu_structures.normalize_structure_preset(name)
    first = ("right_wall", "back_wall", "left_wall", "front_wall")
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
    if bool(getattr(args, "jimu_center_floor_expanded_roof", False)) or preset == CENTER_FLOOR_EXPANDED_ROOF_PRESET:
        layout = jimu_structures.make_custom_layout(
            name=CENTER_FLOOR_EXPANDED_ROOF_PRESET,
            layers=2,
            cells=CENTER_FLOOR_EXPANSION_CELLS,
            label="center floor expanded roof",
            description="Initial center floor plus four surrounding floors, four center shared-edge walls, and four second-layer triangles.",
        )
        floor_roles = tuple(
            jimu_structures.floor_role_name(layout.name, cell, is_anchor=(index == 0))
            for index, cell in enumerate(layout.cells)
            if index != 0
        )
        first = ("right_wall", "back_wall", "left_wall", "front_wall")
        second = ("right_second_wall", "back_second_wall", "left_second_wall", "front_second_wall")
        return StructurePreset(name=CENTER_FLOOR_EXPANDED_ROOF_PRESET, pick_roles=(*floor_roles, *first, *second), custom_layout=layout)
    if preset == "four_wall":
        first = ("right_wall", "back_wall", "left_wall", "front_wall")
        second = ("right_second_wall", "back_second_wall", "left_second_wall", "front_second_wall")
        build_layers = str(getattr(args, "jimu_build_layers", "first") or "first").strip().lower()
        if bool(getattr(args, "jimu_second_layer_triangle_profile", False)) or build_layers == "two":
            return StructurePreset(name="four_wall", pick_roles=(*first, *second))
        return StructurePreset(name="four_wall", pick_roles=first)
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


def center_floor_expansion_roles() -> tuple[str, ...]:
    return tuple(
        jimu_structures.floor_role_name(CENTER_FLOOR_EXPANDED_ROOF_PRESET, cell, is_anchor=False)
        for index, cell in enumerate(CENTER_FLOOR_EXPANSION_CELLS)
        if index != 0
    )


def is_shared_wall_role(role: str) -> bool:
    return "_wall_shared_" in str(role)


def is_wall_role(role: str) -> bool:
    return "_wall_" in str(role)


def filtered_cycle_roles(preset: StructurePreset, args: argparse.Namespace) -> tuple[str, ...]:
    roles = list(preset.pick_roles)
    if preset.name == "four_wall" and bool(getattr(args, "jimu_start_from_built_first_layer", False)):
        roles = [role for role in roles if role in {"right_second_wall", "back_second_wall", "left_second_wall", "front_second_wall"}]
    if str(getattr(args, "jimu_build_stage", "all") or "all") == "floor_expansion_only":
        roles = [role for role in roles if is_room_floor_role(role)]
    if bool(getattr(args, "preplace_room_floors", False)):
        roles = [role for role in roles if not is_room_floor_role(role)]
    wall_filter = str(getattr(args, "jimu_wall_cycle_filter", "all") or "all")
    if wall_filter == "exterior_only":
        roles = [role for role in roles if not is_shared_wall_role(role)]
    elif wall_filter == "shared_only":
        roles = [role for role in roles if is_shared_wall_role(role)]
    return tuple(roles)


def _merge_preferred_float_values(current: list[float], preferred: list[float], *, tol: float = 1e-6) -> list[float]:
    out: list[float] = []
    for value in list(preferred) + list(current):
        v = float(value)
        if any(abs(v - existing) <= tol for existing in out):
            continue
        out.append(v)
    return out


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
    run_dir_root = args.run_dir_root.expanduser() if args.run_dir_root is not None else ROOT / "runs"
    run_dir = run_dir_root / args.run_name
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
    wall_template_indices = range(1, 5)
    if preset.name == "four_wall" and len(preset.pick_roles) > 4 and len(results) >= 5:
        wall_template_indices = range(2, 5)
    wall_templates = [results[index] for index in wall_template_indices]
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
    if preset.name == "four_wall" and bundled_scene.exists() and len(preset.pick_roles) <= 4:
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
    triangle_mesh = ROOT / "red_triangle_74x135x6p5.glb"
    if triangle_mesh.exists():
        shutil.copy2(triangle_mesh, runtime_root / triangle_mesh.name)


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
    build_layers = str(getattr(args, "jimu_build_layers", "first") or "first").strip().lower()
    if preset.name == "four_wall" and (
        bool(getattr(args, "jimu_second_layer_triangle_profile", False))
        or bool(getattr(args, "jimu_start_from_built_first_layer", False))
    ):
        build_layers = "two"
    cmd = [
        str(args.python),
        "-B",
        str(runtime.root / "four_wall_task.py"),
        "--lerobot-root",
        str(runtime.root),
        "--run-name",
        str(getattr(args, "run_name", "") or "first_layer"),
        "--render-mode",
        render_mode,
        "--jimu-build-layers",
        build_layers,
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
    profile_dir = args.planning_profile_dir
    if profile_dir is None and assets.run_dir.parent != ROOT / "runs":
        profile_dir = assets.run_dir / "planning_profile_logs"
    if profile_dir is not None:
        cmd.extend(["--planning-profile-dir", str(profile_dir.expanduser())])
    if bool(getattr(args, "jimu_center_floor_expanded_roof", False)):
        cmd.append("--jimu-center-floor-expanded-roof")
        cmd.extend(["--curobo-table-z-offset", "0.0"])
    cmd.extend(["--jimu-build-stage", str(getattr(args, "jimu_build_stage", "all") or "all")])
    cmd.append(
        "--planning-profile-in-memory-only"
        if bool(getattr(args, "planning_profile_in_memory_only", False))
        else "--no-planning-profile-in-memory-only"
    )
    if bool(getattr(args, "jimu_second_layer_triangle_profile", False)):
        cmd.append("--jimu-second-layer-triangle-profile")
        if bool(getattr(args, "jimu_triangle_side_grasp_enabled", True)):
            cmd.append("--jimu-triangle-side-grasp-enabled")
        else:
            cmd.append("--no-jimu-triangle-side-grasp-enabled")
        if bool(getattr(args, "jimu_triangle_apex_horizontal_grasp_enabled", True)):
            cmd.append("--jimu-triangle-apex-horizontal-grasp-enabled")
        else:
            cmd.append("--no-jimu-triangle-apex-horizontal-grasp-enabled")
        for option, values in (
            ("--jimu-triangle-side-grasp-offsets-m", getattr(args, "jimu_triangle_side_grasp_offsets_m", [])),
            ("--jimu-triangle-side-grasp-height-shifts-m", getattr(args, "jimu_triangle_side_grasp_height_shifts_m", [])),
            ("--jimu-triangle-side-grasp-width-offsets-m", getattr(args, "jimu_triangle_side_grasp_width_offsets_m", [])),
            ("--jimu-triangle-apex-horizontal-grasp-down-offsets-m", getattr(args, "jimu_triangle_apex_horizontal_grasp_down_offsets_m", [])),
            ("--jimu-triangle-apex-horizontal-grasp-standoffs-m", getattr(args, "jimu_triangle_apex_horizontal_grasp_standoffs_m", [])),
            ("--jimu-triangle-apex-horizontal-grasp-width-compensations-m", getattr(args, "jimu_triangle_apex_horizontal_grasp_width_compensations_m", [])),
            ("--jimu-triangle-topdown-apex-down-offsets-m", getattr(args, "jimu_triangle_topdown_apex_down_offsets_m", [])),
            ("--jimu-triangle-topdown-width-offsets-m", getattr(args, "jimu_triangle_topdown_width_offsets_m", [])),
            ("--jimu-triangle-topdown-approach-offsets-m", getattr(args, "jimu_triangle_topdown_approach_offsets_m", [])),
            ("--jimu-triangle-topdown-tcp-up-offsets-m", getattr(args, "jimu_triangle_topdown_tcp_up_offsets_m", [])),
            ("--jimu-triangle-place-side-distances-m", getattr(args, "jimu_triangle_place_side_distances_m", [])),
            ("--jimu-triangle-side-place-apex-down-offsets-m", getattr(args, "jimu_triangle_side_place_apex_down_offsets_m", [])),
            ("--jimu-triangle-place-oblique-z-offsets-m", getattr(args, "jimu_triangle_place_oblique_z_offsets_m", [])),
            ("--jimu-triangle-place-topdown-heights-m", getattr(args, "jimu_triangle_place_topdown_heights_m", [])),
            ("--jimu-triangle-outside-path-tcp-insets-m", getattr(args, "jimu_triangle_outside_path_tcp_insets_m", [])),
            ("--jimu-triangle-outside-path-tcp-up-offsets-m", getattr(args, "jimu_triangle_outside_path_tcp_up_offsets_m", [])),
            ("--jimu-triangle-start-lift-distances-m", getattr(args, "jimu_triangle_start_lift_distances_m", [])),
        ):
            cmd.append(option)
            cmd.extend(str(value) for value in (values or []))
        triangle_fast_onepass = bool(getattr(args, "jimu_triangle_fast_onepass", True))
        target_paired_limit = int(getattr(args, "jimu_triangle_target_paired_candidate_limit", 320) or 320)
        per_grasp_sources = int(getattr(args, "jimu_triangle_parallel_place_sources_per_grasp", 16) or 16)
        if triangle_fast_onepass:
            target_paired_limit = min(max(target_paired_limit, 1), 96)
            per_grasp_sources = min(max(per_grasp_sources, 1), 6)
        cmd.extend([
            "--jimu-triangle-target-paired-candidate-limit",
            str(target_paired_limit),
        ])
        cmd.extend(["--jimu-triangle-parallel-place-sources-per-grasp", str(per_grasp_sources)])
        cmd.extend([
            "--jimu-triangle-apex-horizontal-grasp-min-contact-half-width-m",
            str(float(getattr(args, "jimu_triangle_apex_horizontal_grasp_min_contact_half_width_m", 0.0060) or 0.0060)),
        ])
        cmd.append(
            "--jimu-triangle-strict-post-place-clearance"
            if bool(getattr(args, "jimu_triangle_strict_post_place_clearance", True))
            else "--no-jimu-triangle-strict-post-place-clearance"
        )
        cmd.append("--jimu-triangle-robust-v3" if bool(getattr(args, "jimu_triangle_robust_v3", True)) else "--no-jimu-triangle-robust-v3")
        cmd.append("--jimu-triangle-robust-v4" if bool(getattr(args, "jimu_triangle_robust_v4", True)) else "--no-jimu-triangle-robust-v4")
        cmd.extend(["--jimu-triangle-robust-complete-chains", str(int(getattr(args, "jimu_triangle_robust_complete_chains", 3) or 3))])
        cmd.extend(["--jimu-triangle-robust-min-complete-chains", str(int(getattr(args, "jimu_triangle_robust_min_complete_chains", 2) or 2))])
        cmd.extend(["--jimu-triangle-robust-adaptive-chain-cap", str(int(getattr(args, "jimu_triangle_robust_adaptive_chain_cap", 5) or 5))])
        cmd.extend(["--jimu-triangle-robust-held-sweep-expand-threshold", str(int(getattr(args, "jimu_triangle_robust_held_sweep_expand_threshold", 3) or 3))])
        cmd.extend(["--jimu-triangle-robust-final-contact-checks", str(int(getattr(args, "jimu_triangle_robust_final_contact_checks", 8) or 8))])
        cmd.extend(["--jimu-triangle-robust-held-sweep-reject-penalty", str(float(getattr(args, "jimu_triangle_robust_held_sweep_reject_penalty", 2.0) or 2.0))])
        cmd.extend(["--jimu-triangle-robust-report-dir", str(getattr(args, "jimu_triangle_robust_report_dir", Path("D:/codex_media/jimu")))])
        cmd.append("--jimu-triangle-robust-report" if bool(getattr(args, "jimu_triangle_robust_report", True)) else "--no-jimu-triangle-robust-report")
        cmd.append(
            "--jimu-triangle-fast-onepass"
            if triangle_fast_onepass
            else "--no-jimu-triangle-fast-onepass"
        )
        cmd.append(
            "--jimu-triangle-fast-v6"
            if bool(getattr(args, "jimu_triangle_fast_v6", True))
            else "--no-jimu-triangle-fast-v6"
        )
        cmd.append(
            "--jimu-triangle-fast-primary-only-first-pass"
            if bool(getattr(args, "jimu_triangle_fast_primary_only_first_pass", False))
            else "--no-jimu-triangle-fast-primary-only-first-pass"
        )
        cmd.extend([
            "--jimu-triangle-fast-v6-relation-slots",
            str(max(1, int(getattr(args, "jimu_triangle_fast_v6_relation_slots", 48) or 48))),
        ])
        cmd.extend([
            "--jimu-triangle-fast-max-motiongen-chains",
            str(max(1, int(getattr(args, "jimu_triangle_fast_max_motiongen_chains", 4) or 4))),
        ])
        cmd.append(
            "--jimu-triangle-fast-wide-fallback-families"
            if bool(getattr(args, "jimu_triangle_fast_wide_fallback_families", False))
            else "--no-jimu-triangle-fast-wide-fallback-families"
        )
        cmd.append(
            "--jimu-triangle-diagnostic-broad-scan"
            if bool(getattr(args, "jimu_triangle_diagnostic_broad_scan", False))
            else "--no-jimu-triangle-diagnostic-broad-scan"
        )
    if bool(getattr(args, "jimu_start_from_built_first_layer", False)):
        cmd.append("--jimu-start-from-built-first-layer")
    if bool(getattr(args, "jimu_full_roof_fast_v7", False)):
        cmd.append("--jimu-full-roof-fast-v7")
        if bool(getattr(args, "jimu_full_roof_robust_fast_v9", False)):
            cmd.append("--jimu-full-roof-robust-fast-v9")
            if bool(getattr(args, "jimu_full_roof_robust_fast_v10", False)):
                cmd.append("--jimu-full-roof-robust-fast-v10")
            if bool(getattr(args, "jimu_full_roof_robust_reliable_v11", False)):
                cmd.append("--jimu-full-roof-robust-reliable-v11")
            if bool(getattr(args, "jimu_full_roof_robust_reliable_v12", False)):
                cmd.append("--jimu-full-roof-robust-reliable-v12")
            cmd.append(
                "--jimu-stable-native-v14-hard-refresh"
                if bool(getattr(args, "jimu_stable_native_v14_hard_refresh", False))
                else "--no-jimu-stable-native-v14-hard-refresh"
            )
            cmd.append(
                "--jimu-stable-native-v14-subprocess-motiongen"
                if bool(getattr(args, "jimu_stable_native_v14_subprocess_motiongen", False))
                else "--no-jimu-stable-native-v14-subprocess-motiongen"
            )
            cmd.extend(
                [
                    "--jimu-stable-native-v14-subprocess-motiongen-max-candidates",
                    str(max(1, int(getattr(args, "jimu_stable_native_v14_subprocess_motiongen_max_candidates", 1) or 1))),
                    "--jimu-stable-native-v14-subprocess-motiongen-timeout-s",
                    str(max(1.0, float(getattr(args, "jimu_stable_native_v14_subprocess_motiongen_timeout_s", 90.0) or 90.0))),
                ]
            )
            cmd.append(
                "--jimu-stable-native-v14-skip-pose-batch-after-q-goal-fail"
                if bool(getattr(args, "jimu_stable_native_v14_skip_pose_batch_after_q_goal_fail", False))
                else "--no-jimu-stable-native-v14-skip-pose-batch-after-q-goal-fail"
            )
            cmd.extend(
                [
                    "--jimu-stable-native-v14-skip-pose-batch-max-candidates",
                    str(max(1, int(getattr(args, "jimu_stable_native_v14_skip_pose_batch_max_candidates", 1) or 1))),
                ]
            )
            cmd.append(
                "--jimu-stable-native-v14-skip-tiny-triangle-transport-motiongen"
                if bool(getattr(args, "jimu_stable_native_v14_skip_tiny_triangle_transport_motiongen", False))
                else "--no-jimu-stable-native-v14-skip-tiny-triangle-transport-motiongen"
            )
            cmd.extend(
                [
                    "--jimu-stable-native-v14-skip-tiny-triangle-transport-motiongen-max-candidates",
                    str(max(1, int(getattr(args, "jimu_stable_native_v14_skip_tiny_triangle_transport_motiongen_max_candidates", 1) or 1))),
                ]
            )
            cmd.append(
                "--jimu-stable-native-v15-session-reset-before-triangle-transport"
                if bool(getattr(args, "jimu_stable_native_v15_session_reset_before_triangle_transport", False))
                else "--no-jimu-stable-native-v15-session-reset-before-triangle-transport"
            )
            if bool(getattr(args, "jimu_stable_native_v16_phase_child", False)):
                cmd.append("--jimu-stable-native-v16-phase-child")
            cmd.append(
                "--jimu-full-roof-v9-disable-native-fd-stdout-suppression"
                if bool(getattr(args, "jimu_full_roof_v9_disable_native_fd_stdout_suppression", True))
                else "--no-jimu-full-roof-v9-disable-native-fd-stdout-suppression"
            )
            cmd.append(
                "--jimu-full-roof-disable-native-fd-stdout-suppression"
                if bool(getattr(args, "jimu_full_roof_disable_native_fd_stdout_suppression", True))
                else "--no-jimu-full-roof-disable-native-fd-stdout-suppression"
            )
        cmd.extend(
            [
                "--jimu-full-roof-fast-report-dir",
                str(getattr(args, "jimu_full_roof_fast_report_dir", Path("D:/codex_media/jimu"))),
            ]
        )
        cmd.append(
            "--jimu-full-roof-fast-quiet-child-stdout"
            if bool(getattr(args, "jimu_full_roof_fast_quiet_child_stdout", True))
            else "--no-jimu-full-roof-fast-quiet-child-stdout"
        )
        cmd.append(
            "--jimu-full-roof-fast-write-detail-log"
            if bool(getattr(args, "jimu_full_roof_fast_write_detail_log", False))
            else "--no-jimu-full-roof-fast-write-detail-log"
        )
        cmd.append(
            "--jimu-triangle-pair-first-direct-transport-before-lift"
            if bool(getattr(args, "jimu_triangle_pair_first_direct_transport_before_lift", False))
            else "--no-jimu-triangle-pair-first-direct-transport-before-lift"
        )
    cmd.append(
        "--jimu-square-wall-xy-robust-v1"
        if bool(getattr(args, "jimu_square_wall_xy_robust_v1", False))
        else "--no-jimu-square-wall-xy-robust-v1"
    )
    cmd.extend(
        [
            "--jimu-square-wall-robust-report-dir",
            str(getattr(args, "jimu_square_wall_robust_report_dir", Path("D:/codex_media/jimu"))),
            "--jimu-square-wall-robust-wide-budget",
            str(getattr(args, "jimu_square_wall_robust_wide_budget", "auto") or "auto"),
            "--jimu-square-wall-robust-fast-v2"
            if bool(getattr(args, "jimu_square_wall_robust_fast_v2", True))
            else "--no-jimu-square-wall-robust-fast-v2",
            "--jimu-square-wall-robust-fast-top-pairs",
            str(max(1, int(getattr(args, "jimu_square_wall_robust_fast_top_pairs", 8) or 8))),
        ]
    )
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
    validate_fused_place_before_playback = bool(args.jimu_validate_fused_place_before_playback)
    if (
        bool(getattr(args, "jimu_second_layer_triangle_profile", False))
        and bool(getattr(args, "jimu_triangle_fast_onepass", True))
    ):
        validate_fused_place_before_playback = False
    square_wall_robust = bool(getattr(args, "jimu_square_wall_xy_robust_v1", False))
    outside_approach_distances = list(args.jimu_wall_outside_approach_distances_m or [])
    transport_hover_extra_heights = list(args.jimu_transport_hover_extra_heights_m or [])
    if square_wall_robust:
        outside_approach_distances = _merge_preferred_float_values(
            outside_approach_distances,
            [0.010, 0.015, 0.020, 0.025, 0.030, 0.040, 0.050, 0.060],
        )
        transport_hover_extra_heights = _merge_preferred_float_values(
            transport_hover_extra_heights,
            [0.0, 0.020, 0.030, 0.050],
        )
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
            "--sim-motion-suppress-solver-stdout"
            if bool(getattr(args, "sim_motion_suppress_solver_stdout", False))
            else "--no-sim-motion-suppress-solver-stdout",
            "--sim-motion-suppress-step-stdout"
            if bool(getattr(args, "sim_motion_suppress_step_stdout", False))
            else "--no-sim-motion-suppress-step-stdout",
            "--jimu-validate-fused-place-before-playback"
            if validate_fused_place_before_playback
            else "--no-jimu-validate-fused-place-before-playback",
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
            *[str(value) for value in outside_approach_distances],
            "--transport-hover-extra-heights-m",
            *[str(value) for value in transport_hover_extra_heights],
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
    if bool(getattr(args, "jimu_table_floor_grasp_only", False)):
        cmd.append("--skip-goal-motion")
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
    forced_cycle_roles = getattr(args, "_force_cycle_object_names", None)
    cycle_roles = tuple(forced_cycle_roles) if forced_cycle_roles else filtered_cycle_roles(preset, args)
    if tuple(cycle_roles) != tuple(preset.pick_roles):
        cmd.extend(["--cycle-object-names", ",".join(cycle_roles)])
    floor_obstacles = preplaced_floor_roles(preset, args)
    if floor_obstacles:
        cycle_role_set = set(cycle_roles)
        obstacle_names = [name for name in ("floor", *floor_obstacles) if name not in cycle_role_set]
        if obstacle_names:
            cmd.extend(["--selected-obstacle-object-names", *obstacle_names])
    if bool(getattr(args, "goal_preview_only", False)):
        cmd.append("--goal-preview-only")
    if bool(getattr(args, "show_goal_preview", False)):
        cmd.append("--show-goal-preview")

    if args.save_final_render_path is not None:
        cmd.extend(["--save-final-render-path", str(args.save_final_render_path)])
    cmd.append(
        "--jimu-source-stack-mode"
        if bool(getattr(args, "jimu_source_stack_mode", True))
        else "--no-jimu-source-stack-mode"
    )
    if bool(getattr(args, "jimu_refill_source_enabled", False)):
        cmd.append("--jimu-refill-source-enabled")
        cmd.extend(["--jimu-refill-slot-xy", str(args.jimu_refill_slot_xy[0]), str(args.jimu_refill_slot_xy[1])])
        if args.jimu_triangle_refill_slot_xy is not None:
            cmd.extend(
                [
                    "--jimu-triangle-refill-slot-xy",
                    str(args.jimu_triangle_refill_slot_xy[0]),
                    str(args.jimu_triangle_refill_slot_xy[1]),
                ]
            )
        cmd.extend(["--jimu-refill-inventory-xy", str(args.jimu_refill_inventory_xy[0]), str(args.jimu_refill_inventory_xy[1])])
        cmd.extend(["--jimu-refill-inventory-count", str(args.jimu_refill_inventory_count)])
        cmd.extend(["--jimu-refill-inventory-cols", str(args.jimu_refill_inventory_cols)])
        cmd.extend(["--jimu-refill-inventory-spacing", str(args.jimu_refill_inventory_spacing)])
    else:
        cmd.append("--no-jimu-refill-source-enabled")
    if bool(getattr(args, "jimu_show_source_slot_preview", False)):
        cmd.append("--jimu-show-source-slot-preview")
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
    if bool(getattr(args, "jimu_fail_on_held_piece_placed_piece_overlap", True)):
        cmd.append("--jimu-fail-on-held-piece-placed-piece-overlap")
    else:
        cmd.append("--no-jimu-fail-on-held-piece-placed-piece-overlap")
    if bool(getattr(args, "jimu_fail_on_robot_table_collision", True)):
        cmd.append("--jimu-fail-on-robot-table-collision")
    else:
        cmd.append("--no-jimu-fail-on-robot-table-collision")
    cmd.extend(
        [
            "--jimu-robot-table-collision-z-m",
            str(float(getattr(args, "jimu_robot_table_collision_z_m", 0.0) or 0.0)),
            "--jimu-robot-table-collision-clearance-m",
            str(float(getattr(args, "jimu_robot_table_collision_clearance_m", 0.00025) or 0.00025)),
        ]
    )
    if bool(getattr(args, "jimu_check_held_piece_overlap_during_release", True)):
        cmd.append("--jimu-check-held-piece-overlap-during-release")
    else:
        cmd.append("--no-jimu-check-held-piece-overlap-during-release")
    cmd.extend(
        [
            "--jimu-held-piece-overlap-penetration-tol-m",
            str(float(getattr(args, "jimu_held_piece_overlap_penetration_tol_m", 0.00025))),
        ]
    )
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
        if bool(getattr(args, "jimu_square_wall_xy_robust_v1", False)):
            square_budget = str(getattr(args, "jimu_square_wall_robust_wide_budget", "auto") or "auto").lower()
            square_fast_v2 = bool(getattr(args, "jimu_square_wall_robust_fast_v2", True))
            if bool(getattr(args, "jimu_full_roof_fast_v7", False)):
                grid_relation_count = min(max(grid_relation_count, 16), 32)
                max_complete_chains = 1
            elif square_budget == "on":
                grid_relation_count = max(grid_relation_count, 64)
                max_complete_chains = max(max_complete_chains, 6)
            elif square_fast_v2 and square_budget == "auto":
                grid_relation_count = 48
            elif square_budget != "off":
                grid_relation_count = max(grid_relation_count, 64)
        triangle_fast_onepass = bool(
            getattr(args, "jimu_second_layer_triangle_profile", False)
            and getattr(args, "jimu_triangle_fast_onepass", True)
        )
        if (
            bool(getattr(args, "jimu_second_layer_triangle_profile", False))
            and bool(getattr(args, "jimu_triangle_robust_v3", True))
            and not triangle_fast_onepass
        ):
            max_complete_chains = max(
                max_complete_chains,
                int(getattr(args, "jimu_triangle_robust_adaptive_chain_cap", 5) or 5),
            )
        if triangle_fast_onepass:
            max_complete_chains = 1
        cmd.append("--jimu-curobo-batch-fast-profile")
        cmd.append("--jimu-grid16-relation-profile")
        cmd.extend(["--jimu-grid-relation-count", str(grid_relation_count)])
        cmd.extend(["--jimu-batch-fast-max-complete-chains", str(max_complete_chains)])
        fixed_batch_size = getattr(args, "fast_chain_cuda_graph_ik_fixed_batch_size", None)
        if fixed_batch_size is not None:
            cmd.extend(
                [
                    "--fast-chain-cuda-graph-ik-fixed-batch-size",
                    str(max(1, int(fixed_batch_size or 1))),
                ]
            )
        if bool(getattr(args, "jimu_batch_fast_adaptive_complete_chains", True)):
            cmd.append("--jimu-batch-fast-adaptive-complete-chains")
        else:
            cmd.append("--no-jimu-batch-fast-adaptive-complete-chains")
        fast_top_pairs = (
            grid_relation_count
            if bool(getattr(args, "jimu_full_roof_fast_v7", False))
            else (
                max(1, int(getattr(args, "jimu_triangle_fast_max_motiongen_chains", 4) or 4))
                if triangle_fast_onepass
                else grid_relation_count
            )
        )
        if bool(getattr(args, "jimu_square_wall_xy_robust_v1", False)):
            square_top_pairs = max(1, int(getattr(args, "jimu_square_wall_robust_fast_top_pairs", 8) or 8))
            fast_top_pairs = min(grid_relation_count, square_top_pairs)
        cmd.extend(
            [
                "--fast-chain-top-pairs",
                str(fast_top_pairs),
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
    cmd.extend(["--jimu-release-pos-tol-m", str(getattr(args, "jimu_release_pos_tol_m", 0.005))])
    cmd.extend(["--jimu-release-rot-tol-deg", str(getattr(args, "jimu_release_rot_tol_deg", 5.0))])
    cmd.append(
        "--jimu-partial-open-during-post-place-clearance"
        if bool(getattr(args, "jimu_partial_open_during_post_place_clearance", False))
        else "--no-jimu-partial-open-during-post-place-clearance"
    )
    cmd.extend(["--jimu-release-partial-open-fraction", str(float(getattr(args, "jimu_release_partial_open_fraction", 0.70) or 0.70))])
    cmd.extend(["--jimu-partial-open-target-width-factor", str(float(getattr(args, "jimu_partial_open_target_width_factor", 2.0) or 2.0))])
    cmd.append(
        "--jimu-floor-front-face-flat-place"
        if bool(getattr(args, "jimu_floor_front_face_flat_place", False))
        else "--no-jimu-floor-front-face-flat-place"
    )
    cmd.extend(
        [
            "--jimu-floor-front-face-pad-gap-tol-m",
            str(float(getattr(args, "jimu_floor_front_face_pad_gap_tol_m", 0.0015) or 0.0015)),
            "--jimu-floor-front-face-pad-origin-inner-offset-m",
            str(float(getattr(args, "jimu_floor_front_face_pad_origin_inner_offset_m", 0.009) or 0.009)),
            "--jimu-floor-front-face-tip-clearance-tol-m",
            str(float(getattr(args, "jimu_floor_front_face_tip_clearance_tol_m", 0.001) or 0.001)),
            "--jimu-floor-front-face-center-approach-min-dot",
            str(float(getattr(args, "jimu_floor_front_face_center_approach_min_dot", 0.98) or 0.98)),
            "--jimu-floor-front-face-pad-half-size-m",
            str(float(getattr(args, "jimu_floor_front_face_pad_half_size_m", 0.0030) or 0.0030)),
            "--jimu-floor-front-face-max-sim-close-value",
            str(float(getattr(args, "jimu_floor_front_face_max_sim_close_value", 0.98) or 0.98)),
            "--jimu-floor-front-face-max-close-fraction",
            str(float(getattr(args, "jimu_floor_front_face_max_close_fraction", 0.85) or 0.85)),
        ]
    )
    fixed_floor_close = getattr(args, "jimu_floor_front_face_fixed_sim_close_value", None)
    if fixed_floor_close is not None:
        cmd.extend(["--jimu-floor-front-face-fixed-sim-close-value", str(float(fixed_floor_close))])
    if bool(getattr(args, "jimu_floor_front_face_visual_debug_continue_after_grasp_gate", False)):
        cmd.append("--jimu-floor-front-face-visual-debug-continue-after-grasp-gate")
    cmd.append(
        "--jimu-floor-front-face-real-contact-probe"
        if bool(getattr(args, "jimu_floor_front_face_real_contact_probe", True))
        else "--no-jimu-floor-front-face-real-contact-probe"
    )
    cmd.append(
        "--jimu-floor-front-face-real-contact-gate"
        if bool(getattr(args, "jimu_floor_front_face_real_contact_gate", True))
        else "--no-jimu-floor-front-face-real-contact-gate"
    )
    for option, attr in (
        ("--jimu-floor-front-face-real-contact-height-offsets-m", "jimu_floor_front_face_real_contact_height_offsets_m"),
        ("--jimu-floor-front-face-real-contact-approach-offsets-m", "jimu_floor_front_face_real_contact_approach_offsets_m"),
        ("--jimu-floor-front-face-real-contact-close-offsets", "jimu_floor_front_face_real_contact_close_offsets"),
    ):
        values = getattr(args, attr, None)
        if values:
            cmd.append(option)
            cmd.extend(str(float(v)) for v in values)
    cmd.extend(
        [
            "--jimu-floor-front-face-real-contact-min-force-n",
            str(float(getattr(args, "jimu_floor_front_face_real_contact_min_force_n", 0.05) or 0.05)),
            "--jimu-floor-front-face-real-contact-max-object-shift-m",
            str(float(getattr(args, "jimu_floor_front_face_real_contact_max_object_shift_m", 0.012) or 0.012)),
        ]
    )
    cmd.append(
        "--jimu-floor-front-face-real-contact-allow-gap-proxy"
        if bool(getattr(args, "jimu_floor_front_face_real_contact_allow_gap_proxy", True))
        else "--no-jimu-floor-front-face-real-contact-allow-gap-proxy"
    )
    cmd.extend(
        [
            "--jimu-floor-front-face-real-contact-max-clamp-margin-m",
            str(float(getattr(args, "jimu_floor_front_face_real_contact_max_clamp_margin_m", 0.0015) or 0.0015)),
            "--jimu-floor-front-face-real-contact-max-air-gap-m",
            str(float(getattr(args, "jimu_floor_front_face_real_contact_max_air_gap_m", 0.00010) or 0.00010)),
        ]
    )
    if bool(getattr(args, "jimu_table_floor_physics_lift_probe", False)):
        cmd.extend(
            [
                "--jimu-table-floor-physics-lift-probe",
                "--jimu-table-floor-physics-lift-height-m",
                str(float(getattr(args, "jimu_table_floor_physics_lift_height_m", 0.050) or 0.050)),
                "--jimu-table-floor-physics-min-object-lift-m",
                str(float(getattr(args, "jimu_table_floor_physics_min_object_lift_m", 0.015) or 0.015)),
                "--jimu-table-floor-physics-min-grasp-force-n",
                str(float(getattr(args, "jimu_table_floor_physics_min_grasp_force_n", 0.05) or 0.05)),
            ]
        )
        if bool(getattr(args, "jimu_table_floor_physics_close_only_probe", False)):
            cmd.append("--jimu-table-floor-physics-close-only-probe")
    if bool(getattr(args, "jimu_table_floor_physics_sustain_close_force_probe", False)):
        cmd.append("--jimu-table-floor-physics-sustain-close-force-probe")
    values = getattr(args, "jimu_table_floor_physics_visual_height_offsets_m", None)
    if values:
        cmd.append("--jimu-table-floor-physics-visual-height-offsets-m")
        cmd.extend(str(float(v)) for v in values)
    values = getattr(args, "jimu_table_floor_physics_visual_lateral_offsets_m", None)
    if values:
        cmd.append("--jimu-table-floor-physics-visual-lateral-offsets-m")
        cmd.extend(str(float(v)) for v in values)
    values = getattr(args, "jimu_table_floor_physics_visual_approach_offsets_m", None)
    if values:
        cmd.append("--jimu-table-floor-physics-visual-approach-offsets-m")
        cmd.extend(str(float(v)) for v in values)
    cmd.extend(
        [
            "--jimu-table-floor-physics-object-z-offset-m",
            str(float(getattr(args, "jimu_table_floor_physics_object_z_offset_m", 0.0) or 0.0)),
        ]
    )
    for option, attr in (
        ("--jimu-floor-edge-drop-tilt-degs", "jimu_floor_edge_drop_tilt_degs"),
        ("--jimu-floor-edge-drop-axis-offsets-m", "jimu_floor_edge_drop_axis_offsets_m"),
        ("--jimu-floor-edge-drop-gap-offsets-m", "jimu_floor_edge_drop_gap_offsets_m"),
        ("--jimu-floor-edge-drop-pre-place-distances-m", "jimu_floor_edge_drop_pre_place_distances_m"),
    ):
        values = getattr(args, attr, None)
        if values:
            cmd.append(option)
            cmd.extend(str(float(value)) for value in values)
    cmd.extend([
        "--jimu-floor-edge-drop-min-edge-overlap-ratio",
        str(float(getattr(args, "jimu_floor_edge_drop_min_edge_overlap_ratio", 0.85) or 0.85)),
    ])
    cmd.extend([
        "--jimu-floor-edge-drop-max-target-deviation-m",
        str(float(getattr(args, "jimu_floor_edge_drop_max_target_deviation_m", 0.020) or 0.020)),
    ])
    cmd.append(
        "--jimu-floor-edge-drop-expanded-sampler"
        if bool(getattr(args, "jimu_floor_edge_drop_expanded_sampler", False))
        else "--no-jimu-floor-edge-drop-expanded-sampler"
    )
    cmd.extend([
        "--jimu-floor-edge-drop-primary-contact-limit",
        str(max(1, int(getattr(args, "jimu_floor_edge_drop_primary_contact_limit", 1) or 1))),
        "--jimu-floor-edge-drop-expanded-contact-limit",
        str(max(1, int(getattr(args, "jimu_floor_edge_drop_expanded_contact_limit", 6) or 6))),
        "--jimu-floor-edge-drop-max-release-variants",
        str(max(1, int(getattr(args, "jimu_floor_edge_drop_max_release_variants", 12) or 12))),
        "--jimu-floor-edge-drop-transport-batch-size",
        str(max(1, int(getattr(args, "jimu_floor_edge_drop_transport_batch_size", 1) or 1))),
    ])
    cmd.append(
        "--jimu-full-open-after-post-place-clearance"
        if bool(getattr(args, "jimu_full_open_after_post_place_clearance", True))
        else "--no-jimu-full-open-after-post-place-clearance"
    )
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


def write_full_roof_fast_parent_report(
    args: argparse.Namespace,
    assets: RuntimeAssets,
    *,
    wall_clock_s: float,
    child_code: int,
    command: list[str],
) -> None:
    if not (
        bool(getattr(args, "jimu_full_roof_fast_v7", False))
        or bool(getattr(args, "jimu_full_roof_robust_fast_v9", False))
        or bool(getattr(args, "jimu_full_roof_robust_fast_v10", False))
    ):
        return
    report_dir = Path(getattr(args, "jimu_full_roof_fast_report_dir", Path("D:/codex_media/jimu"))).expanduser()
    try:
        report_dir.mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        print(f"[full-roof-fast-v7] warning: cannot create report dir {report_dir}: {exc}")
        return
    run_name = str(getattr(args, "run_name", "") or "full_roof_fast_v7").strip() or "full_roof_fast_v7"
    safe_run = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_name).strip("._") or "full_roof_fast_v7"
    child_report_path = ""
    child_payload = {}
    child_wall_clock_s = None
    child_final_success = None
    child_penetration_violations = None
    child_candidates = sorted(
        report_dir.glob(f"{safe_run}_*_full_roof_fast_v7_report.json"),
        key=lambda item: item.stat().st_mtime if item.exists() else 0.0,
        reverse=True,
    )
    if child_candidates:
        child_report_path = str(child_candidates[0])
        try:
            child_payload = json.loads(child_candidates[0].read_text(encoding="utf-8"))
            child_wall_clock_s = child_payload.get("wall_clock_s")
            child_final_success = bool(child_payload.get("final_success", False))
            child_penetration_violations = _final_penetration_violations(child_payload)
        except Exception as exc:
            print(f"[full-roof-fast-v7] warning: failed to read child report {child_candidates[0]}: {exc}")
            child_wall_clock_s = None
    parent_overhead_s = None
    try:
        if child_wall_clock_s is not None:
            parent_overhead_s = round(float(wall_clock_s) - float(child_wall_clock_s), 3)
    except Exception:
        parent_overhead_s = None
    failure_class = "success" if int(child_code) == 0 else "child_failed"
    if int(child_code) == 3221225477:
        failure_class = "NATIVE_CUROBO_CRASH"
    elif int(child_code) == 124:
        failure_class = "TIMEOUT"
    elif int(child_code) == 0 and child_final_success is False:
        failure_class = "STRICT_GATE_FAILURE"
    elif child_penetration_violations is not None and child_penetration_violations > 0:
        failure_class = "COLLISION_FAILURE"
    native_checkpoint_path = ""
    native_checkpoint = {}
    native_failure_stage = ""
    native_failure_phase = ""
    if int(child_code) == 3221225477:
        native_checkpoint_path, native_checkpoint = _read_native_stage_checkpoint(assets)
        native_failure_stage = _classify_native_failure_stage(native_checkpoint)
        native_failure_phase = str(native_checkpoint.get("phase", "") or "")
    path = report_dir / f"{safe_run}_{time.strftime('%Y%m%d_%H%M%S')}_parent_wall_clock.json"
    payload = {
        "run_name": run_name,
        "created_at": time.strftime("%Y%m%d_%H%M%S"),
        "jimu_full_roof_fast_v7": True,
        "jimu_full_roof_robust_fast_v9": bool(getattr(args, "jimu_full_roof_robust_fast_v9", False)),
        "jimu_full_roof_robust_fast_v10": bool(getattr(args, "jimu_full_roof_robust_fast_v10", False)),
        "jimu_full_roof_robust_reliable_v11": bool(getattr(args, "jimu_full_roof_robust_reliable_v11", False)),
        "jimu_full_roof_robust_reliable_v12": bool(getattr(args, "jimu_full_roof_robust_reliable_v12", False)),
        "jimu_stable_native_v15_session_reset_before_triangle_transport": bool(
            getattr(args, "jimu_stable_native_v15_session_reset_before_triangle_transport", False)
        ),
        "profile_name": (
            "robust_reliable_v12"
            if bool(getattr(args, "jimu_full_roof_robust_reliable_v12", False))
            else "robust_reliable_v11"
            if bool(getattr(args, "jimu_full_roof_robust_reliable_v11", False))
            else "robust_fast_v10"
            if bool(getattr(args, "jimu_full_roof_robust_fast_v10", False))
            else ("robust_fast_v9" if bool(getattr(args, "jimu_full_roof_robust_fast_v9", False)) else "fast_v7")
        ),
        "child_returncode": int(child_code),
        "failure_class": failure_class,
        "native_crash": int(child_code) == 3221225477,
        "native_stage_checkpoint_path": native_checkpoint_path,
        "native_stage_checkpoint": native_checkpoint,
        "native_failure_stage": native_failure_stage,
        "native_failure_phase": native_failure_phase,
        "collision_world_replay_path": str(native_checkpoint.get("replay_artifact", "") or ""),
        "native_session_reset_count": int((child_payload or {}).get("native_session_reset_count", 0) or 0),
        "native_session_reset_reasons": (child_payload or {}).get("native_session_reset_reasons", []),
        "child_final_success": child_final_success,
        "child_penetration_violations": child_penetration_violations,
        "v9_disable_native_fd_stdout_suppression": bool(
            getattr(args, "jimu_full_roof_v9_disable_native_fd_stdout_suppression", True)
        ),
        "disable_native_fd_stdout_suppression": bool(
            getattr(args, "jimu_full_roof_disable_native_fd_stdout_suppression", True)
        ),
        "wall_clock_s": round(float(wall_clock_s), 3),
        "child_wall_clock_s": None if child_wall_clock_s is None else round(float(child_wall_clock_s), 3),
        "parent_overhead_s": parent_overhead_s,
        "child_report_path": child_report_path,
        "target_wall_clock_s": 100.0,
        "effective_grid_relation_count": int(getattr(args, "jimu_grid_relation_count", 0) or 0),
        "effective_triangle_relation_slots": int(getattr(args, "jimu_triangle_fast_v6_relation_slots", 0) or 0),
        "fast_fixed_batch_size": (
            32
            if bool(getattr(args, "jimu_full_roof_fast_v7", False))
            else int(min(max(int(getattr(args, "jimu_grid_relation_count", 16) or 16), 16), 64))
        ),
        "effective_transport_q_goal_trials": int(getattr(args, "transport_prefilter_q_goal_max_trials", 1) or 1),
        "effective_square_top_pairs": int(getattr(args, "jimu_square_wall_robust_fast_top_pairs", 0) or 0),
        "effective_max_complete_chains": int(getattr(args, "jimu_batch_fast_max_complete_chains", 0) or 0),
        "render_mode": str(getattr(args, "render_mode", "")),
        "record_sim_motion_video": bool(getattr(args, "record_sim_motion_video", False)),
        "parallel_phases": bool(getattr(args, "jimu_stable_native_v16_parallel_phases", False)),
        "video_excluded_from_timing": (
            str(getattr(args, "render_mode", "") or "").lower() == "none"
            and not bool(getattr(args, "record_sim_motion_video", False))
        ),
        "target_floor_xy": [float(v) for v in list(getattr(args, "target_floor_xy", []) or [])],
        "run_dir": str(assets.run_dir),
        "command": subprocess.list2cmdline(command),
    }
    try:
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[full-roof-fast-v7] parent wall_clock_s={float(wall_clock_s):.3f}, "
            f"target=100.000, child_returncode={int(child_code)}, report={path}"
        )
    except Exception as exc:
        print(f"[full-roof-fast-v7] warning: failed to write parent report {path}: {exc}")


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


def compose_sim_motion_video_from_frame_dirs(video_path: Path, frame_dirs: list[Path], *, fps: float) -> int:
    frame_paths: list[Path] = []
    for frames_dir in frame_dirs:
        frame_paths.extend(sorted(frames_dir.glob("step_*.png")))
    if not frame_paths:
        print(f"[sim video] no step frames found in phase frame dirs: {[str(p) for p in frame_dirs]}")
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
        print(f"[sim video] saved combined {len(frame_paths)} frame(s): {video_path}")
        return 0
    except Exception as exc:
        print(f"[sim video] failed to compose combined mp4: {type(exc).__name__}: {exc}")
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


def _v16_phase_args(args: argparse.Namespace, phase: str) -> argparse.Namespace:
    phase_args = copy.deepcopy(args)
    phase_args.jimu_stable_native_v16_layer_process_isolation = False
    phase_args.jimu_full_roof_fast_v7 = True
    phase_args.jimu_full_roof_robust_fast_v9 = True
    phase_args.jimu_full_roof_robust_fast_v10 = True
    phase_args.jimu_full_roof_robust_reliable_v11 = True
    phase_args.jimu_stable_native_v16_phase_child = True
    phase_args.jimu_stable_native_v14_hard_refresh = False
    phase_args.jimu_stable_native_v14_subprocess_motiongen = False
    phase_args.jimu_stable_native_v14_skip_pose_batch_after_q_goal_fail = False
    phase_args.jimu_stable_native_v14_skip_tiny_triangle_transport_motiongen = False
    phase_args.jimu_stable_native_v15_session_reset_before_triangle_transport = False
    phase_args.structure_preset = "four_wall"
    if phase == "layer1":
        phase_args.jimu_build_layers = "two"
        phase_args.jimu_second_layer_triangle_profile = True
        phase_args.jimu_start_from_built_first_layer = False
        phase_args.fast_chain_cuda_graph_ik_fixed_batch_size = 32
        first_layer_roles = ("right_wall", "back_wall", "left_wall", "front_wall")
        if bool(getattr(args, "jimu_center_floor_expanded_roof", False)):
            phase_args._force_cycle_object_names = (*center_floor_expansion_roles(), *first_layer_roles)
        else:
            phase_args._force_cycle_object_names = first_layer_roles
        phase_args.run_name = f"{str(getattr(args, 'run_name', '') or 'full_roof_v16')}_layer1"
    elif phase == "layer2":
        phase_args.jimu_build_layers = "two"
        phase_args.jimu_second_layer_triangle_profile = True
        phase_args.jimu_start_from_built_first_layer = True
        phase_args.fast_chain_cuda_graph_ik_fixed_batch_size = 32
        phase_args.run_name = f"{str(getattr(args, 'run_name', '') or 'full_roof_v16')}_layer2"
    else:
        raise ValueError(f"unknown v16 phase: {phase}")
    return phase_args


def _read_v16_phase_child_report(
    args: argparse.Namespace,
    phase_run_name: str,
    *,
    phase_start: float,
) -> tuple[str, dict[str, object]]:
    report_dir = Path(getattr(args, "jimu_full_roof_fast_report_dir", Path("D:/codex_media/jimu"))).expanduser()
    safe_run = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(phase_run_name or "full_roof_v16")).strip("._") or "full_roof_v16"
    candidates = sorted(
        report_dir.glob(f"{safe_run}_*_full_roof_fast_v7_report.json"),
        key=lambda item: item.stat().st_mtime if item.exists() else 0.0,
        reverse=True,
    )
    min_mtime = float(phase_start) - 2.0
    for candidate in candidates:
        try:
            if candidate.stat().st_mtime < min_mtime:
                continue
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(payload, dict):
            return str(candidate), payload
    return "", {}


def _summarize_v16_phase_child_report(payload: dict[str, object]) -> dict[str, object]:
    final_collision = payload.get("final_collision")
    penetration_violations = None
    if isinstance(final_collision, dict):
        for key in ("penetration_violations", "violations"):
            if key in final_collision:
                try:
                    penetration_violations = int(final_collision.get(key) or 0)
                except Exception:
                    penetration_violations = None
                break
    return {
        "child_final_success": bool(payload.get("final_success", False)),
        "child_penetration_violations": penetration_violations,
        "floor_expansion_success_count": payload.get("floor_expansion_success_count"),
        "center_shared_wall_success_count": payload.get("center_shared_wall_success_count"),
        "triangle_second_layer_success_count": payload.get("triangle_second_layer_success_count"),
        "floor_real_contact_probe_record_count": payload.get("floor_real_contact_probe_record_count"),
        "floor_real_contact_probe_success_count": payload.get("floor_real_contact_probe_success_count"),
        "floor_real_contact_min_force_min_n": payload.get("floor_real_contact_min_force_min_n"),
        "floor_real_contact_object_shift_max_m": payload.get("floor_real_contact_object_shift_max_m"),
        "floor_grasp_pad_gap_error_max_m": payload.get("floor_grasp_pad_gap_error_max_m"),
        "floor_grasp_tip_clearance_min_m": payload.get("floor_grasp_tip_clearance_min_m"),
        "floor_grasp_center_approach_dot_min": payload.get("floor_grasp_center_approach_dot_min"),
    }


def _write_v16_layer_process_report(
    args: argparse.Namespace,
    assets: RuntimeAssets,
    *,
    phase_rows: list[dict[str, object]],
    total_wall_clock_s: float,
) -> None:
    report_dir = Path(getattr(args, "jimu_full_roof_fast_report_dir", Path("D:/codex_media/jimu"))).expanduser()
    try:
        report_dir.mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        print(f"[stable-native-v16] warning: cannot create report dir {report_dir}: {exc}")
        return
    run_name = str(getattr(args, "run_name", "") or "full_roof_stable_native_v16").strip() or "full_roof_stable_native_v16"
    safe_run = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_name).strip("._") or "full_roof_stable_native_v16"
    phase1 = phase_rows[0] if phase_rows else {}
    phase2 = phase_rows[1] if len(phase_rows) > 1 else {}
    phase1_code = int(phase1.get("returncode", 1) or 0)
    phase2_code = int(phase2.get("returncode", 1) or 0) if phase2 else None
    phase_successes = [
        bool(row.get("phase_success", int(row.get("returncode", 1) or 0) == 0))
        for row in phase_rows
    ]
    strict_success = len(phase_rows) == 2 and bool(phase_successes) and all(phase_successes)
    failure_class = "success" if strict_success else "child_failed"
    if phase1_code == 3221225477 or phase2_code == 3221225477:
        failure_class = "NATIVE_CUROBO_CRASH"
    elif phase1_code == 124 or phase2_code == 124:
        failure_class = "TIMEOUT"
    elif not strict_success and any(row.get("child_final_success") is False for row in phase_rows):
        failure_class = "STRICT_GATE_FAILURE"
    elif not strict_success and any(
        row.get("child_penetration_violations") is not None
        and int(row.get("child_penetration_violations") or 0) > 0
        for row in phase_rows
    ):
        failure_class = "COLLISION_FAILURE"
    child_penetration_values = [
        int(row.get("child_penetration_violations") or 0)
        for row in phase_rows
        if row.get("child_penetration_violations") is not None
    ]
    final_penetration_violations = max(child_penetration_values) if child_penetration_values else (0 if strict_success else None)
    native_checkpoint_path = ""
    native_checkpoint = {}
    native_failure_stage = ""
    native_failure_phase = ""
    if failure_class == "NATIVE_CUROBO_CRASH":
        native_checkpoint_path, native_checkpoint = _read_native_stage_checkpoint(assets)
        native_failure_stage = _classify_native_failure_stage(native_checkpoint)
        native_failure_phase = str(native_checkpoint.get("phase", "") or "")
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    path = report_dir / f"{safe_run}_{timestamp}_v16_layer_process_isolation_report.json"
    compatibility_path = report_dir / f"{safe_run}_{timestamp}_parent_wall_clock.json"
    child_returncode = 0 if strict_success else (phase2_code if phase1_code == 0 and phase2_code is not None else phase1_code)
    if not strict_success and int(child_returncode or 0) == 0:
        child_returncode = 1
    payload = {
        "run_name": run_name,
        "created_at": timestamp,
        "profile_name": "stable_native_v16_layer_process_isolation",
        "strict_success": bool(strict_success),
        "final_success": bool(strict_success),
        "child_final_success": bool(strict_success),
        "child_returncode": int(child_returncode),
        "child_penetration_violations": final_penetration_violations,
        "final_penetration_violations": final_penetration_violations,
        "failure_class": failure_class,
        "native_crash": failure_class == "NATIVE_CUROBO_CRASH",
        "phase1_returncode": phase1_code,
        "phase2_returncode": phase2_code,
        "phase1_wall_clock_s": phase1.get("wall_clock_s"),
        "phase2_wall_clock_s": phase2.get("wall_clock_s"),
        "total_wall_clock_s": round(float(total_wall_clock_s), 3),
        "wall_clock_s": round(float(total_wall_clock_s), 3),
        "target_floor_xy": [float(v) for v in list(getattr(args, "target_floor_xy", []) or [])],
        "native_stage_checkpoint_path": native_checkpoint_path,
        "native_stage_checkpoint": native_checkpoint,
        "native_failure_stage": native_failure_stage,
        "native_failure_phase": native_failure_phase,
        "effective_grid_relation_count": int(getattr(args, "jimu_grid_relation_count", 0) or 0),
        "effective_triangle_relation_slots": int(getattr(args, "jimu_triangle_fast_v6_relation_slots", 0) or 0),
        "fast_fixed_batch_size": 32,
        "phase_fixed_batch_sizes": {"layer1": 32, "layer2": 32},
        "effective_transport_q_goal_trials": int(getattr(args, "transport_prefilter_q_goal_max_trials", 1) or 1),
        "effective_square_top_pairs": int(getattr(args, "jimu_square_wall_robust_fast_top_pairs", 0) or 0),
        "effective_max_complete_chains": int(getattr(args, "jimu_batch_fast_max_complete_chains", 0) or 0),
        "record_sim_motion_video": bool(getattr(args, "record_sim_motion_video", False)),
        "parallel_phases": bool(getattr(args, "jimu_stable_native_v16_parallel_phases", False)),
        "video_excluded_from_timing": (
            str(getattr(args, "render_mode", "") or "").lower() == "none"
            and not bool(getattr(args, "record_sim_motion_video", False))
        ),
        "video_path": str(getattr(args, "sim_motion_video_path", "") or ""),
        "run_dir": str(assets.run_dir),
        "phases": phase_rows,
    }
    try:
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        compatibility_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print(
            f"[stable-native-v16] total_wall_clock_s={float(total_wall_clock_s):.3f}, "
            f"phase1={phase1_code}, phase2={phase2_code}, report={path}"
        )
    except Exception as exc:
        print(f"[stable-native-v16] warning: failed to write report {path}: {exc}")


def run_v16_layer_process_isolation(args: argparse.Namespace, assets: RuntimeAssets) -> int:
    phase_rows: list[dict[str, object]] = []
    phase_frame_dirs: list[Path] = []
    total_start = time.perf_counter()
    final_code = 1
    parallel_phases = (
        bool(getattr(args, "jimu_stable_native_v16_parallel_phases", False))
        and not bool(getattr(args, "record_sim_motion_video", False))
    )
    if parallel_phases:
        running: list[dict[str, object]] = []
        for phase in ("layer1", "layer2"):
            phase_args = _v16_phase_args(args, phase)
            phase_args._active_run_dir = str(assets.run_dir)
            phase_preset = structure_preset_from_args(phase_args)
            runtime_root = assets.run_dir / f"v16_{phase}_runtime_{time.strftime('%Y%m%d_%H%M%S')}"
            runtime_root.mkdir(parents=True, exist_ok=True)
            runtime = prepare_runtime_files(runtime_root, phase_args, assets, phase_preset)
            cmd = build_child_command(phase_args, assets, runtime)
            command_path = assets.run_dir / f"v16_{phase}_child_command.txt"
            command_path.write_text(subprocess.list2cmdline(cmd), encoding="utf-8")
            env = build_child_env(phase_args, assets)
            print(f"[stable-native-v16] starting parallel {phase}: run_name={phase_args.run_name}")
            phase_start = time.perf_counter()
            proc = subprocess.Popen(cmd, env=env)
            running.append(
                {
                    "phase": phase,
                    "phase_args": phase_args,
                    "runtime": runtime,
                    "cmd": cmd,
                    "command_path": command_path,
                    "proc": proc,
                    "phase_start": phase_start,
                }
            )
        for item in running:
            phase = str(item["phase"])
            phase_args = item["phase_args"]
            proc = item["proc"]
            timeout_s = float(max(getattr(phase_args, "case_timeout_s", 0.0) or 0.0, 0.0))
            try:
                code = int(proc.wait(timeout=timeout_s if timeout_s > 0 else None))
            except subprocess.TimeoutExpired:
                print(f"[timeout] parallel v16 {phase} exceeded case timeout {timeout_s:.1f}s; terminating process")
                proc.kill()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
                code = 124
            phase_elapsed = time.perf_counter() - float(item["phase_start"])
            child_report_path, child_payload = _read_v16_phase_child_report(
                phase_args,
                str(getattr(phase_args, "run_name", "")),
                phase_start=float(item["phase_start"]),
            )
            child_summary = _summarize_v16_phase_child_report(child_payload)
            child_penetration = child_summary.get("child_penetration_violations")
            phase_success = (
                int(code) == 0
                and child_summary.get("child_final_success") is True
                and (child_penetration is None or int(child_penetration or 0) == 0)
            )
            row = {
                "phase": phase,
                "run_name": str(getattr(phase_args, "run_name", "")),
                "returncode": int(code),
                "phase_success": bool(phase_success),
                "child_report_path": child_report_path,
                "video_compose_returncode": None,
                "phase_video_path": "",
                "phase_frames_dir": "",
                "wall_clock_s": round(float(phase_elapsed), 3),
                "runtime_root": str(item["runtime"].root),
                "command_path": str(item["command_path"]),
                "command": subprocess.list2cmdline(item["cmd"]),
                "jimu_build_layers": str(getattr(phase_args, "jimu_build_layers", "")),
                "jimu_second_layer_triangle_profile": bool(
                    getattr(phase_args, "jimu_second_layer_triangle_profile", False)
                ),
                "jimu_start_from_built_first_layer": bool(
                    getattr(phase_args, "jimu_start_from_built_first_layer", False)
                ),
                "parallel_phase": True,
            }
            row.update(child_summary)
            phase_rows.append(row)
            print(f"[stable-native-v16] finished parallel {phase}: returncode={int(code)}, wall_clock_s={phase_elapsed:.3f}")
        final_code = 0 if all(bool(row.get("phase_success", False)) for row in phase_rows) else int(
            next((row.get("returncode", 1) for row in phase_rows if int(row.get("returncode", 1) or 0) != 0), 1)
            or 1
        )
        total_elapsed = time.perf_counter() - total_start
        _write_v16_layer_process_report(args, assets, phase_rows=phase_rows, total_wall_clock_s=total_elapsed)
        return final_code
    for phase in ("layer1", "layer2"):
        phase_args = _v16_phase_args(args, phase)
        phase_args._active_run_dir = str(assets.run_dir)
        phase_preset = structure_preset_from_args(phase_args)
        runtime_root = assets.run_dir / f"v16_{phase}_runtime_{time.strftime('%Y%m%d_%H%M%S')}"
        runtime_root.mkdir(parents=True, exist_ok=True)
        trace_path = assets.run_dir / f"v16_{phase}_motion_trace.jsonl"
        video_path, _ = sim_motion_video_paths(assets, args)
        phase_video_path = video_path.with_name(f"{video_path.stem}_{phase}{video_path.suffix}")
        phase_frames_dir = phase_video_path.with_suffix("")
        phase_frames_dir = phase_frames_dir.parent / f"{phase_frames_dir.name}_frames"
        if bool(getattr(args, "record_sim_motion_video", False)):
            phase_args.sim_motion_video_path = phase_video_path
            if trace_path.exists():
                trace_path.unlink()
            if phase_frames_dir.exists():
                for frame_path in phase_frames_dir.glob("step_*.png"):
                    frame_path.unlink()
        runtime = prepare_runtime_files(runtime_root, phase_args, assets, phase_preset)
        cmd = build_child_command(phase_args, assets, runtime)
        if bool(getattr(args, "record_sim_motion_video", False)):
            cmd.extend(["--sim-motion-trace-path", str(trace_path)])
        command_path = assets.run_dir / f"v16_{phase}_child_command.txt"
        command_path.write_text(subprocess.list2cmdline(cmd), encoding="utf-8")
        env = build_child_env(phase_args, assets)
        if bool(getattr(args, "record_sim_motion_video", False)):
            env["JIMU_SIM_MOTION_STEP_FRAMES_DIR"] = str(phase_frames_dir)
            env["JIMU_SIM_MOTION_VIDEO_EVERY_N"] = str(args.sim_motion_video_every_n)
        print(f"[stable-native-v16] starting {phase}: run_name={phase_args.run_name}")
        phase_start = time.perf_counter()
        code = run_child_process(cmd, env, phase_args)
        phase_elapsed = time.perf_counter() - phase_start
        video_compose_code = None
        if bool(getattr(args, "record_sim_motion_video", False)):
            video_compose_code = finalize_sim_motion_video(runtime, assets, phase_args, env, trace_path, int(code))
            phase_frame_dirs.append(phase_frames_dir)
        child_report_path, child_payload = _read_v16_phase_child_report(
            phase_args,
            str(getattr(phase_args, "run_name", "")),
            phase_start=phase_start,
        )
        child_summary = _summarize_v16_phase_child_report(child_payload)
        child_penetration = child_summary.get("child_penetration_violations")
        phase_success = (
            int(code) == 0
            and child_summary.get("child_final_success") is True
            and (child_penetration is None or int(child_penetration or 0) == 0)
        )
        row = {
            "phase": phase,
            "run_name": str(getattr(phase_args, "run_name", "")),
            "returncode": int(code),
            "phase_success": bool(phase_success),
            "child_report_path": child_report_path,
            "video_compose_returncode": video_compose_code,
            "phase_video_path": str(phase_video_path) if bool(getattr(args, "record_sim_motion_video", False)) else "",
            "phase_frames_dir": str(phase_frames_dir) if bool(getattr(args, "record_sim_motion_video", False)) else "",
            "wall_clock_s": round(float(phase_elapsed), 3),
            "runtime_root": str(runtime.root),
            "command_path": str(command_path),
            "command": subprocess.list2cmdline(cmd),
            "jimu_build_layers": str(getattr(phase_args, "jimu_build_layers", "")),
            "jimu_second_layer_triangle_profile": bool(
                getattr(phase_args, "jimu_second_layer_triangle_profile", False)
            ),
            "jimu_start_from_built_first_layer": bool(
                getattr(phase_args, "jimu_start_from_built_first_layer", False)
            ),
        }
        row.update(child_summary)
        phase_rows.append(row)
        print(f"[stable-native-v16] finished {phase}: returncode={int(code)}, wall_clock_s={phase_elapsed:.3f}")
        if not phase_success:
            final_code = int(code) if int(code) != 0 else 1
            break
        final_code = 0
    total_elapsed = time.perf_counter() - total_start
    if bool(getattr(args, "record_sim_motion_video", False)) and final_code == 0:
        video_path, _ = sim_motion_video_paths(assets, args)
        compose_code = compose_sim_motion_video_from_frame_dirs(video_path, phase_frame_dirs, fps=args.sim_motion_video_fps)
        if compose_code != 0:
            final_code = compose_code
    _write_v16_layer_process_report(args, assets, phase_rows=phase_rows, total_wall_clock_s=total_elapsed)
    return final_code


def run_four_wall(args: argparse.Namespace) -> int:
    assets = resolve_assets(args)
    preset = structure_preset_from_args(args)
    validate_inputs(args, assets)
    assets.run_dir.mkdir(parents=True, exist_ok=True)
    args._active_run_dir = str(assets.run_dir)
    if bool(getattr(args, "jimu_stable_native_v16_layer_process_isolation", False)):
        return run_v16_layer_process_isolation(args, assets)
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
        wall_start = time.perf_counter()
        code = run_child_process(cmd, env, args)
        wall_clock_s = time.perf_counter() - wall_start
        write_full_roof_fast_parent_report(args, assets, wall_clock_s=wall_clock_s, child_code=code, command=cmd)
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
        wall_start = time.perf_counter()
        code = run_child_process(cmd, env, args)
        wall_clock_s = time.perf_counter() - wall_start
        write_full_roof_fast_parent_report(args, assets, wall_clock_s=wall_clock_s, child_code=code, command=cmd)
        if args.record_sim_motion_video:
            return finalize_sim_motion_video(runtime, assets, args, env, trace_path, code)
        return code


def _safe_run_name(value: str, fallback: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or fallback)).strip("._") or fallback


def _latest_parent_report(report_dir: Path, run_name: str) -> Path | None:
    safe_run = _safe_run_name(run_name, "full_roof_robust_fast_v9")
    candidates = sorted(
        report_dir.glob(f"{safe_run}_*_parent_wall_clock.json"),
        key=lambda item: item.stat().st_mtime if item.exists() else 0.0,
        reverse=True,
    )
    return candidates[0] if candidates else None


def _read_json_path(path: str | Path | None) -> dict:
    if not path:
        return {}
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _final_penetration_violations(child_payload: dict) -> int | None:
    final_collision = child_payload.get("final_collision")
    if not isinstance(final_collision, dict):
        return None
    for key in ("penetration_violations", "violations"):
        if key in final_collision:
            try:
                return int(final_collision.get(key) or 0)
            except Exception:
                return None
    return None


def _read_native_stage_checkpoint(assets: RuntimeAssets) -> tuple[str, dict]:
    path = assets.run_dir / "native_stage_checkpoint.json"
    if not path.exists():
        return str(path), {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return str(path), {}
    return str(path), payload if isinstance(payload, dict) else {}


def _classify_native_failure_stage(checkpoint: dict) -> str:
    stage = str(checkpoint.get("stage", "") or "").lower()
    if "cuda_graph_ik" in stage or "winner_chain_ik" in stage:
        return "cuda_graph_ik"
    if (
        "motiongen" in stage
        or "transport" in stage
        or "final_contact" in stage
        or "plan_to_pose" in stage
        or "plan_to_joint" in stage
        or "goalset" in stage
    ):
        return "motiongen"
    if "collision_world" in stage or "refresh_curobo_world" in stage or "collision_link_toggle" in stage:
        return "collision_world_update"
    if "scene_actor_switch" in stage or "single_scene_activate" in stage:
        return "scene_actor_switch"
    return "unknown_native_stage"


def _classify_scan_attempt(parent_payload: dict, child_payload: dict) -> str:
    raw_child_code = parent_payload.get("child_returncode", None)
    child_code = 1 if raw_child_code is None else int(raw_child_code)
    if child_code == 3221225477:
        return "native_crash"
    if child_code == 124:
        return "timeout"
    penetration_violations = _final_penetration_violations(child_payload)
    child_success = bool(child_payload.get("final_success", False)) or bool(parent_payload.get("child_final_success", False))
    parent_penetration = parent_payload.get("child_penetration_violations", None)
    if penetration_violations is None and parent_penetration is not None:
        try:
            penetration_violations = int(parent_penetration)
        except Exception:
            penetration_violations = None
    if child_code == 0 and child_success and penetration_violations == 0:
        return "strict_success"
    if penetration_violations is not None and penetration_violations > 0:
        return "collision_failure"
    text = json.dumps(child_payload, ensure_ascii=False, default=str).lower()
    if (
        "no_valid_paired_relation" in text
        or "no_preselected_pair" in text
        or "no_full_ik" in text
        or "full 0/" in text
        or "full_chain_count\": 0" in text
    ):
        return "no_full_ik_boundary"
    if "clearance" in text and ("fail" in text or "no_safe" in text or "unsafe" in text):
        return "clearance_failure"
    if "floor_edge_contact_failure" in text or ("floor_edge_contact_success" in text and "false" in text):
        return "floor_edge_contact_failure"
    if "floor_flatten_correction_failure" in text or ("floor_flatten_correction_valid" in text and "false" in text):
        return "floor_flatten_correction_failure"
    if "triangle_partial_retreat_collision" in text:
        return "triangle_partial_retreat_collision"
    if "floor_partial_retreat_collision" in text:
        return "floor_partial_retreat_collision"
    if (
        "release_pose_error" in text
        or "release gate" in text
        or "release_gate" in text
        or "fail_on_release_pose_error" in text
        or ("placed_pose_prediction_compare" in text and "fail" in text)
    ):
        return "release_failure"
    if "motiongen" in text or "trajopt" in text or "ik_fail" in text:
        return "motiongen_failure"
    if child_code == 0:
        return "strict_gate_failure"
    return "child_failed"


def _scan_classification_reason(parent_payload: dict, child_payload: dict, classification: str) -> str:
    if classification == "native_crash":
        return str(parent_payload.get("native_failure_stage", "") or "native_crash")
    if classification == "strict_success":
        return "child_final_success_and_zero_final_penetration"
    if classification == "collision_failure":
        return "final_penetration_violations"
    if classification == "release_failure":
        return "release_gate_or_release_pose_error"
    if classification == "clearance_failure":
        return "clearance_gate_failure"
    if classification == "floor_edge_contact_failure":
        return "floor_edge_contact_gate_failure"
    if classification == "floor_flatten_correction_failure":
        return "floor_flatten_correction_gate_failure"
    if classification in {"floor_partial_retreat_collision", "triangle_partial_retreat_collision"}:
        return "partial_open_retreat_collision"
    if classification == "no_full_ik_boundary":
        return "no_complete_pregrasp_grasp_preplace_place_relation"
    if classification == "motiongen_failure":
        return "motiongen_or_trajopt_failure"
    return str(parent_payload.get("failure_class", "") or classification)


def _robust_scan_cases(mode: str) -> list[dict[str, object]]:
    cases: list[dict[str, object]] = []
    modes = ["hard3cm", "diag5cm"] if mode == "both" else [mode]
    for item in modes:
        if item == "hard3cm":
            offsets = [-0.03, 0.0, 0.03]
            domain = "hard3cm"
        elif item == "diag5cm":
            offsets = [-0.05, 0.0, 0.05]
            domain = "diag5cm"
        elif item == "diag8cm":
            offsets = [-0.08, 0.0, 0.08]
            domain = "diag8cm"
        else:
            continue
        for dx in offsets:
            for dy in offsets:
                cases.append({"domain": domain, "dx": dx, "dy": dy})
    return cases


def _offset_token(value: float) -> str:
    mm = int(round(float(value) * 1000.0))
    if mm > 0:
        return f"p{mm:03d}"
    if mm < 0:
        return f"m{abs(mm):03d}"
    return "z000"


def _write_scan_summary(report_dir: Path, run_name: str, rows: list[dict[str, object]], summary: dict[str, object]) -> tuple[Path, Path]:
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    safe_run = _safe_run_name(run_name, "full_roof_robust_fast_v9_scan")
    json_path = report_dir / f"{safe_run}_{timestamp}_robust_scan_summary.json"
    csv_path = report_dir / f"{safe_run}_{timestamp}_robust_scan_summary.csv"
    payload = {"run_name": run_name, "created_at": timestamp, "summary": summary, "attempts": rows}
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    fieldnames = [
        "domain",
        "repeat_index",
        "dx",
        "dy",
        "target_x",
        "target_y",
        "classification",
        "corrected_classification",
        "raw_classification_reason",
        "returncode",
        "parent_wall_clock_s",
        "child_wall_clock_s",
        "parent_overhead_s",
        "native_failure_stage",
        "native_stage_checkpoint_path",
        "penetration_violations",
        "low_redundancy",
        "run_name",
        "parent_report_path",
        "child_report_path",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return json_path, csv_path


def run_robust_scan(args: argparse.Namespace) -> int:
    report_dir = Path(getattr(args, "jimu_robust_scan_report_dir", Path("D:/codex_media/jimu"))).expanduser()
    report_dir.mkdir(parents=True, exist_ok=True)
    if bool(getattr(args, "jimu_full_roof_robust_reliable_v12", False)):
        args.jimu_full_roof_robust_reliable_v11 = True
    if bool(getattr(args, "jimu_full_roof_robust_reliable_v11", False)):
        args.jimu_full_roof_robust_fast_v10 = True
    if bool(getattr(args, "jimu_full_roof_robust_fast_v10", False)):
        args.jimu_full_roof_robust_fast_v9 = True
    else:
        args.jimu_full_roof_robust_fast_v9 = True
    args.jimu_full_roof_fast_v7 = True
    args.render_mode = "none"
    args.record_sim_motion_video = False
    args.jimu_start_from_built_first_layer = False
    base_xy = list(getattr(args, "target_floor_xy", None) or [0.075, 0.0])
    default_scan_name = (
        "full_roof_robust_reliable_v12_scan"
        if bool(getattr(args, "jimu_full_roof_robust_reliable_v12", False))
        else "full_roof_robust_reliable_v11_scan"
        if bool(getattr(args, "jimu_full_roof_robust_reliable_v11", False))
        else "full_roof_robust_fast_v10_scan"
        if bool(getattr(args, "jimu_full_roof_robust_fast_v10", False))
        else "full_roof_robust_fast_v9_scan"
    )
    base_run = str(getattr(args, "run_name", "") or default_scan_name)
    repeats = max(1, int(getattr(args, "jimu_robust_scan_repeats", 3) or 3))
    native_retry_budget = max(0, int(getattr(args, "jimu_robust_scan_native_crash_retry", 1) or 0))
    rows: list[dict[str, object]] = []
    for case in _robust_scan_cases(str(getattr(args, "jimu_robust_scan_grid", "hard3cm") or "hard3cm")):
        dx = float(case["dx"])
        dy = float(case["dy"])
        for repeat_index in range(1, repeats + 1):
            child_args = copy.deepcopy(args)
            child_args.jimu_robust_scan_grid = "none"
            child_args.jimu_full_roof_robust_fast_v10 = bool(getattr(args, "jimu_full_roof_robust_fast_v10", False))
            child_args.jimu_full_roof_robust_reliable_v11 = bool(getattr(args, "jimu_full_roof_robust_reliable_v11", False))
            child_args.jimu_full_roof_robust_reliable_v12 = bool(getattr(args, "jimu_full_roof_robust_reliable_v12", False))
            child_args.jimu_full_roof_robust_fast_v9 = True
            child_args.jimu_full_roof_fast_v7 = True
            child_args.target_floor_xy = [float(base_xy[0]) + dx, float(base_xy[1]) + dy]
            child_args.run_name = (
                f"{base_run}_{case['domain']}_x{_offset_token(dx)}_y{_offset_token(dy)}_r{repeat_index:02d}"
            )
            print(
                f"[robust-scan] domain={case['domain']} repeat={repeat_index}/{repeats} "
                f"target=({child_args.target_floor_xy[0]:.3f}, {child_args.target_floor_xy[1]:.3f})"
            )
            code = run_four_wall(child_args)
            parent_path = _latest_parent_report(Path(getattr(child_args, "jimu_full_roof_fast_report_dir", report_dir)), child_args.run_name)
            parent_payload = _read_json_path(parent_path)
            child_payload = _read_json_path(parent_payload.get("child_report_path"))
            classification = _classify_scan_attempt(parent_payload, child_payload)
            classification_reason = _scan_classification_reason(parent_payload, child_payload, classification)
            row = {
                "domain": case["domain"],
                "repeat_index": repeat_index,
                "dx": round(dx, 4),
                "dy": round(dy, 4),
                "target_x": round(float(child_args.target_floor_xy[0]), 4),
                "target_y": round(float(child_args.target_floor_xy[1]), 4),
                "classification": classification,
                "corrected_classification": classification,
                "raw_classification_reason": classification_reason,
                "returncode": int(code),
                "parent_wall_clock_s": parent_payload.get("wall_clock_s"),
                "child_wall_clock_s": parent_payload.get("child_wall_clock_s"),
                "parent_overhead_s": parent_payload.get("parent_overhead_s"),
                "native_failure_stage": parent_payload.get("native_failure_stage", ""),
                "native_stage_checkpoint_path": parent_payload.get("native_stage_checkpoint_path", ""),
                "penetration_violations": _final_penetration_violations(child_payload),
                "low_redundancy": "low_redundancy" in json.dumps(child_payload, ensure_ascii=False, default=str).lower(),
                "run_name": child_args.run_name,
                "parent_report_path": "" if parent_path is None else str(parent_path),
                "child_report_path": str(parent_payload.get("child_report_path", "") or ""),
            }
            rows.append(row)
            if classification == "native_crash" and native_retry_budget > 0:
                retry_args = copy.deepcopy(child_args)
                retry_args.run_name = f"{child_args.run_name}_native_retry"
                print(f"[robust-scan] native crash diagnostic retry: {retry_args.run_name}")
                retry_code = run_four_wall(retry_args)
                retry_parent_path = _latest_parent_report(
                    Path(getattr(retry_args, "jimu_full_roof_fast_report_dir", report_dir)),
                    retry_args.run_name,
                )
                retry_parent_payload = _read_json_path(retry_parent_path)
                retry_child_payload = _read_json_path(retry_parent_payload.get("child_report_path"))
                retry_classification = _classify_scan_attempt(retry_parent_payload, retry_child_payload)
                retry_reason = _scan_classification_reason(retry_parent_payload, retry_child_payload, retry_classification)
                rows.append(
                    {
                        "domain": case["domain"],
                        "repeat_index": f"{repeat_index}_native_retry",
                        "dx": round(dx, 4),
                        "dy": round(dy, 4),
                        "target_x": round(float(retry_args.target_floor_xy[0]), 4),
                        "target_y": round(float(retry_args.target_floor_xy[1]), 4),
                        "classification": retry_classification,
                        "corrected_classification": retry_classification,
                        "raw_classification_reason": retry_reason,
                        "returncode": int(retry_code),
                        "parent_wall_clock_s": retry_parent_payload.get("wall_clock_s"),
                        "child_wall_clock_s": retry_parent_payload.get("child_wall_clock_s"),
                        "parent_overhead_s": retry_parent_payload.get("parent_overhead_s"),
                        "native_failure_stage": retry_parent_payload.get("native_failure_stage", ""),
                        "native_stage_checkpoint_path": retry_parent_payload.get("native_stage_checkpoint_path", ""),
                        "penetration_violations": _final_penetration_violations(retry_child_payload),
                        "low_redundancy": "low_redundancy" in json.dumps(retry_child_payload, ensure_ascii=False, default=str).lower(),
                        "run_name": retry_args.run_name,
                        "parent_report_path": "" if retry_parent_path is None else str(retry_parent_path),
                        "child_report_path": str(retry_parent_payload.get("child_report_path", "") or ""),
                    }
                )
    counted_rows = [row for row in rows if not str(row.get("repeat_index", "")).endswith("_native_retry")]
    success_count = sum(1 for row in counted_rows if row.get("classification") == "strict_success")
    required_rows = [row for row in counted_rows if row.get("domain") == "hard3cm"]
    required_success_count = sum(1 for row in required_rows if row.get("classification") == "strict_success")
    parent_times = [
        float(row["parent_wall_clock_s"])
        for row in counted_rows
        if row.get("classification") == "strict_success" and row.get("parent_wall_clock_s") is not None
    ]
    parent_times.sort()
    median_parent = None
    if parent_times:
        mid = len(parent_times) // 2
        median_parent = parent_times[mid] if len(parent_times) % 2 else round((parent_times[mid - 1] + parent_times[mid]) / 2.0, 3)
    summary = {
        "profile_name": (
            "robust_reliable_v12"
            if bool(getattr(args, "jimu_full_roof_robust_reliable_v12", False))
            else "robust_reliable_v11"
            if bool(getattr(args, "jimu_full_roof_robust_reliable_v11", False))
            else "robust_fast_v10"
            if bool(getattr(args, "jimu_full_roof_robust_fast_v10", False))
            else "robust_fast_v9"
        ),
        "jimu_full_roof_robust_fast_v10": bool(getattr(args, "jimu_full_roof_robust_fast_v10", False)),
        "jimu_full_roof_robust_reliable_v11": bool(getattr(args, "jimu_full_roof_robust_reliable_v11", False)),
        "jimu_full_roof_robust_reliable_v12": bool(getattr(args, "jimu_full_roof_robust_reliable_v12", False)),
        "scan_grid": str(getattr(args, "jimu_robust_scan_grid", "")),
        "base_target_floor_xy": [float(base_xy[0]), float(base_xy[1])],
        "counted_attempts": len(counted_rows),
        "strict_success_count": success_count,
        "hard3cm_required_attempts": len(required_rows),
        "hard3cm_required_success_count": required_success_count,
        "hard3cm_all_strict_success": (
            required_success_count == len(required_rows) if required_rows else None
        ),
        "all_counted_strict_success": success_count == len(counted_rows),
        "classification_counts": {
            key: sum(1 for row in counted_rows if row.get("classification") == key)
            for key in sorted({str(row.get("classification")) for row in counted_rows})
        },
        "strict_success_parent_median_s": median_parent,
    }
    json_path, csv_path = _write_scan_summary(report_dir, base_run, rows, summary)
    print(f"[robust-scan] summary={json_path}")
    print(f"[robust-scan] csv={csv_path}")
    if required_rows:
        return 0 if bool(summary["hard3cm_all_strict_success"]) else 1
    return 0


def main() -> int:
    args = parse_args()
    if args.list_structure_presets:
        print_structure_presets()
        return 0
    if bool(getattr(args, "jimu_table_floor_grasp_only", False)):
        args.jimu_center_floor_expanded_roof = True
        args.jimu_build_stage = "floor_expansion_only"
        args.jimu_floor_front_face_flat_place = True
        args._force_cycle_object_names = ("floor",)
    if bool(getattr(args, "jimu_table_floor_physics_lift_probe", False)):
        args.jimu_center_floor_expanded_roof = True
        args.jimu_build_stage = "floor_expansion_only"
        args.jimu_floor_front_face_flat_place = True
        args.jimu_source_stack_mode = False
        args.jimu_refill_source_enabled = False
        args.jimu_floor_front_face_real_contact_probe = False
        args.jimu_floor_front_face_real_contact_gate = False
        args.sim_motion_mode = "playback"
        args.sim_motion_playback_kinematic_render_sync = False
        args._force_cycle_object_names = ("floor",)
    if str(getattr(args, "jimu_robust_scan_grid", "none") or "none").lower() != "none":
        return run_robust_scan(args)
    return run_four_wall(args)


if __name__ == "__main__":
    raise SystemExit(main())
