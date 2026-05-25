from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from defaults import (
    DEFAULT_CASE_TIMEOUT_S,
    GOAL_PREVIEW_ALPHA,
    GOAL_PREVIEW_COLOR,
    RELEASE_POS_TOL_M,
    RELEASE_ROT_TOL_DEG,
    REPO_ROOT,
    RUN_FOUR_WALL,
    SIDE_PUSH_PREPLACE_DISTANCE_M,
    SIDE_PUSH_PREPLACE_DISTANCES_M,
    SIM_VIDEO_EVERY_N,
    SIM_VIDEO_FPS,
    SIM_VIDEO_INITIAL_FRAMES,
    LiteRunConfig,
    TRIANGLE_ROOF_PRESET,
    TRIANGLE_ROOF_TRIANGLE_REFILL_XY,
    default_run_name,
    default_video_path,
)
from structures import normalize_supported_preset


@dataclass(frozen=True)
class LiteRunResult:
    returncode: int
    run_name: str
    run_dir: Path
    video_path: Path | None
    command: tuple[str, ...]
    elapsed_s: float


def build_stable_command(config: LiteRunConfig) -> tuple[list[str], str, Path | None]:
    preset = normalize_supported_preset(config.preset)
    profile = str(config.profile or "stable").strip()
    if profile not in {"stable", "grid16_batch", "grid32_batch", "grid64_batch"}:
        raise ValueError(
            f"unsupported Jimu Lite profile {profile!r}; supported: stable, grid16_batch, grid32_batch, grid64_batch"
        )
    run_name = config.run_name or default_run_name(
        preset,
        config.y_offset,
        record_video=config.record_video,
        profile=profile,
    )
    video_path = config.video_path
    if config.record_video and video_path is None:
        video_path = default_video_path(run_name)

    x, y = config.target_floor_xy
    root_preset = "four_wall" if preset == TRIANGLE_ROOF_PRESET else preset
    cmd = [
        str(config.python),
        str(RUN_FOUR_WALL),
        "--python",
        str(config.python),
        "--run-name",
        run_name,
        "--structure-preset",
        root_preset,
        "--target-floor-xy",
        f"{x:.6f}",
        f"{y:.6f}",
        "--preplace-room-floors",
        "--jimu-wall-cycle-filter",
        "all",
        "--case-timeout-s",
        str(float(config.case_timeout_s or DEFAULT_CASE_TIMEOUT_S)),
        "--jimu-build-order",
        "shared_first_far_to_near",
        "--jimu-access-preserving-order",
        "--jimu-wall-approach-mode",
        "outside",
        "--jimu-exterior-wall-approach-mode",
        "outside",
        "--jimu-wall-outside-approach-distance-m",
        str(SIDE_PUSH_PREPLACE_DISTANCE_M),
        "--jimu-wall-outside-approach-distances-m",
        *[str(value) for value in SIDE_PUSH_PREPLACE_DISTANCES_M],
        "--render-mode",
        str(config.render_mode),
        "--sim-motion-mode",
        "playback",
        "--sim-motion-playback-sleep",
        "0.0",
        "--sim-motion-playback-hold-steps",
        "0",
        "--sim-motion-playback-goal-hold-max-steps",
        "0",
        "--sim-motion-render-sync-every-n",
        "0",
        "--show-goal-preview",
        "--goal-preview-alpha",
        str(GOAL_PREVIEW_ALPHA),
        "--goal-preview-color",
        str(GOAL_PREVIEW_COLOR[0]),
        str(GOAL_PREVIEW_COLOR[1]),
        str(GOAL_PREVIEW_COLOR[2]),
        "--jimu-release-pos-tol-m",
        str(RELEASE_POS_TOL_M),
        "--jimu-release-rot-tol-deg",
        str(RELEASE_ROT_TOL_DEG),
        "--jimu-snap-released-piece-to-goal-if-valid",
        "--jimu-final-state-collision-check",
        "--no-jimu-pin-released-piece-to-goal",
        "--no-scripted-sim-fallback",
    ]
    if preset == TRIANGLE_ROOF_PRESET:
        cmd.extend(
            [
                "--jimu-build-layers",
                "two",
                "--jimu-second-layer-triangle-profile",
                "--jimu-triangle-refill-slot-xy",
                str(TRIANGLE_ROOF_TRIANGLE_REFILL_XY[0]),
                str(TRIANGLE_ROOF_TRIANGLE_REFILL_XY[1]),
                "--jimu-refill-inventory-count",
                "4",
                "--jimu-refill-inventory-cols",
                "4",
                "--jimu-triangle-fast-onepass",
                "--jimu-triangle-fast-max-motiongen-chains",
                "4",
            ]
        )
        if bool(config.start_from_built_first_layer):
            cmd.append("--jimu-start-from-built-first-layer")
    if profile == "stable":
        cmd.append("--jimu-fast-standard-profile")
    elif profile in {"grid16_batch", "grid32_batch", "grid64_batch"}:
        grid_count = 64 if profile == "grid64_batch" else 32 if profile == "grid32_batch" else 16
        max_complete_chains = "4" if profile == "grid64_batch" else "2"
        cmd.extend(
            [
                "--jimu-curobo-batch-fast-profile",
                "--jimu-grid-relation-count",
                str(grid_count),
                "--jimu-batch-fast-max-complete-chains",
                max_complete_chains,
            ]
        )
        cmd.append("--jimu-batch-fast-adaptive-complete-chains")
    if config.record_video:
        assert video_path is not None
        cmd.extend(
            [
                "--record-sim-motion-video",
                "--video-render-mode",
                "rgb_array",
                "--sim-motion-video-path",
                str(video_path),
                "--sim-motion-video-fps",
                str(SIM_VIDEO_FPS),
                "--sim-motion-video-every-n",
                str(SIM_VIDEO_EVERY_N),
                "--sim-motion-video-initial-frames",
                str(SIM_VIDEO_INITIAL_FRAMES),
            ]
        )
    return cmd, run_name, video_path


def run_stable_backend(config: LiteRunConfig) -> LiteRunResult:
    if not RUN_FOUR_WALL.exists():
        raise FileNotFoundError(str(RUN_FOUR_WALL))
    cmd, run_name, video_path = build_stable_command(config)
    run_dir = REPO_ROOT / "runs" / run_name
    print(f"[jimu-lite] run_name={run_name}")
    print(f"[jimu-lite] run_dir={run_dir}")
    if video_path is not None:
        print(f"[jimu-lite] video_path={video_path}")
    print(f"[jimu-lite] command={subprocess.list2cmdline(cmd)}")
    if config.dry_run:
        return LiteRunResult(0, run_name, run_dir, video_path, tuple(cmd), 0.0)

    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    start = time.perf_counter()
    timeout_s = float(max(config.case_timeout_s or DEFAULT_CASE_TIMEOUT_S, 0.0))
    wrapper_timeout = timeout_s + 60.0 if timeout_s > 0 else None
    try:
        completed = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=False, timeout=wrapper_timeout)
        code = int(completed.returncode)
    except subprocess.TimeoutExpired:
        print(f"[jimu-lite] wrapper timeout after {wrapper_timeout:.1f}s")
        code = 124
    elapsed_s = time.perf_counter() - start
    print(f"[jimu-lite] returncode={code} elapsed_s={elapsed_s:.2f}")
    return LiteRunResult(code, run_name, run_dir, video_path, tuple(cmd), elapsed_s)
