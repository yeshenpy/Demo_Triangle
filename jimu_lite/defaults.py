from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_FOUR_WALL = REPO_ROOT / "run_four_wall.py"

DEFAULT_PYTHON = Path(os.environ.get("JIMU_PYTHON", sys.executable))
DEFAULT_VIDEO_DIR = Path("C:/codex_media/jimu")

TRIANGLE_ROOF_PRESET = "single_room_triangle_roof"
SUPPORTED_PRESETS = ("layer1_two_room_row", "layer1_three_room_row", TRIANGLE_ROOF_PRESET)
SUPPORTED_PROFILES = ("stable", "grid16_batch", "grid32_batch", "grid64_batch")

TARGET_FLOOR_X = 0.075
DEFAULT_Y_OFFSET = 0.0
DEFAULT_CASE_TIMEOUT_S = 200.0
TRIANGLE_ROOF_TRIANGLE_REFILL_XY = (-0.515, -0.25)

RELEASE_POS_TOL_M = 0.005
RELEASE_ROT_TOL_DEG = 5.0

GOAL_PREVIEW_ALPHA = 0.2
GOAL_PREVIEW_COLOR = (1.0, 1.0, 1.0)

SIDE_PUSH_PREPLACE_DISTANCE_M = 0.03
SIDE_PUSH_PREPLACE_DISTANCES_M = (0.015, 0.02, 0.025, 0.03, 0.04, 0.05)

SIM_VIDEO_FPS = 30.0
SIM_VIDEO_EVERY_N = 4
SIM_VIDEO_INITIAL_FRAMES = 12


@dataclass(frozen=True)
class LiteRunConfig:
    preset: str
    profile: str = "stable"
    y_offset: float = DEFAULT_Y_OFFSET
    render_mode: str = "none"
    record_video: bool = False
    video_path: Path | None = None
    case_timeout_s: float = DEFAULT_CASE_TIMEOUT_S
    python: Path = DEFAULT_PYTHON
    run_name: str | None = None
    dry_run: bool = False
    start_from_built_first_layer: bool = False

    @property
    def target_floor_xy(self) -> tuple[float, float]:
        return (TARGET_FLOOR_X, float(self.y_offset))


def default_run_name(preset: str, y_offset: float, *, record_video: bool, profile: str = "stable") -> str:
    y_mm = int(round(float(y_offset) * 1000.0))
    sign = "p" if y_mm >= 0 else "n"
    suffix = "video" if record_video else "novideo"
    if preset == "layer1_two_room_row":
        short = "two_floor"
    elif preset == "layer1_three_room_row":
        short = "three_floor"
    else:
        short = str(preset or "custom").replace("-", "_")
    profile_token = str(profile or "stable").replace("-", "_")
    return f"lite_{profile_token}_{short}_y{sign}{abs(y_mm):03d}_{suffix}"


def default_video_path(run_name: str) -> Path:
    return DEFAULT_VIDEO_DIR / f"{run_name}.mp4"
