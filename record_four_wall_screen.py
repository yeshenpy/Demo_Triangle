from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import ImageGrab


ROOT = Path(__file__).resolve().parent
DEFAULT_PYTHON = Path(os.environ.get("JIMU_PYTHON", sys.executable))


@dataclass(frozen=True)
class RecordingConfig:
    run_name: str
    run_dir: Path
    output: Path
    log_path: Path
    fps: float
    max_seconds: float
    start_delay: float


@dataclass
class RecordingResult:
    output: str
    log_path: str
    returncode: int
    frames: int
    seconds: float
    fps: float
    width: int
    height: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the four-wall playback and record the desktop to mp4.")
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--run-name", default="recorded_screen_flow")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--max-seconds", type=float, default=900.0)
    parser.add_argument("--start-delay", type=float, default=1.0)
    parser.add_argument("--max-delta", type=float, default=0.05)
    parser.add_argument("--playback-sleep", type=float, default=0.0)
    parser.add_argument("extra_args", nargs=argparse.REMAINDER)
    return parser.parse_args()


def normalized_extra_args(extra_args: list[str]) -> list[str]:
    if extra_args and extra_args[0] == "--":
        return list(extra_args[1:])
    return list(extra_args)


def resolve_recording_config(args: argparse.Namespace) -> RecordingConfig:
    run_dir = ROOT / "runs" / args.run_name
    output = args.output or (run_dir / "four_wall_screen.mp4")
    return RecordingConfig(
        run_name=args.run_name,
        run_dir=run_dir,
        output=output,
        log_path=run_dir / "screen_record_run.log",
        fps=float(args.fps),
        max_seconds=float(args.max_seconds),
        start_delay=float(args.start_delay),
    )


def build_child_command(args: argparse.Namespace) -> list[str]:
    cmd = [
        str(args.python),
        "-B",
        str(ROOT / "run_four_wall.py"),
        "--render-mode",
        "human",
        "--sim-motion-mode",
        "playback",
        "--sim-motion-playback-max-delta",
        str(args.max_delta),
        "--sim-motion-playback-sleep",
        str(args.playback_sleep),
        "--run-name",
        args.run_name,
    ]
    cmd.extend(normalized_extra_args(args.extra_args))
    return cmd


def open_writer(path: Path, fps: float, width: int, height: int) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (int(width), int(height)),
    )
    if not writer.isOpened():
        raise RuntimeError(f"failed to open video writer: {path}")
    return writer


def capture_desktop_bgr() -> np.ndarray:
    return cv2.cvtColor(np.asarray(ImageGrab.grab()), cv2.COLOR_RGB2BGR)


def start_child_process(cmd: list[str], log) -> subprocess.Popen:
    log.write(" ".join(cmd) + "\n")
    log.flush()
    return subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=log,
        stderr=subprocess.STDOUT,
    )


def stop_child_process(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()


def record_until_process_exits(process: subprocess.Popen, config: RecordingConfig) -> tuple[int, int, int]:
    time.sleep(max(config.start_delay, 0.0))
    first_frame = capture_desktop_bgr()
    height, width = first_frame.shape[:2]
    writer = open_writer(config.output, config.fps, width, height)
    deadline = time.time() + max(config.max_seconds, 1.0)
    frame_interval = 1.0 / max(config.fps, 1.0)
    frame_count = 0

    try:
        while time.time() < deadline:
            frame = capture_desktop_bgr()
            writer.write(frame)
            frame_count += 1
            if process.poll() is not None:
                for _ in range(int(config.fps * 2)):
                    writer.write(frame)
                    frame_count += 1
                break
            time.sleep(frame_interval)
    finally:
        writer.release()
    return frame_count, width, height


def write_result(config: RecordingConfig, result: RecordingResult) -> None:
    result_path = config.run_dir / "screen_record_result.json"
    payload = asdict(result)
    payload["run_name"] = config.run_name
    result_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_recording(args: argparse.Namespace) -> RecordingResult:
    config = resolve_recording_config(args)
    config.run_dir.mkdir(parents=True, exist_ok=True)
    cmd = build_child_command(args)
    started_at = time.time()
    frame_count = 0
    width = 0
    height = 0
    process: subprocess.Popen | None = None

    with config.log_path.open("w", encoding="utf-8") as log:
        try:
            process = start_child_process(cmd, log)
            frame_count, width, height = record_until_process_exits(process, config)
        finally:
            if process is not None:
                stop_child_process(process)
            returncode = int(process.returncode if process is not None and process.returncode is not None else -1)
            elapsed = time.time() - started_at
            log.write(f"\n[screen-record] frames={frame_count} output={config.output}\n")
            log.write(f"[screen-record] returncode={returncode}\n")
            log.write(f"[screen-record] seconds={elapsed:.2f}\n")
            log.flush()

    result = RecordingResult(
        output=str(config.output),
        log_path=str(config.log_path),
        returncode=returncode,
        frames=frame_count,
        seconds=round(elapsed, 2),
        fps=config.fps,
        width=width,
        height=height,
    )
    write_result(config, result)
    return result


def main() -> int:
    result = run_recording(parse_args())
    print(f"[screen-record] output={result.output}")
    print(f"[screen-record] log={result.log_path}")
    print(f"[screen-record] frames={result.frames}")
    print(f"[screen-record] seconds={result.seconds}")
    print(f"[screen-record] returncode={result.returncode}")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
