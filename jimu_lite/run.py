from __future__ import annotations

import argparse
from pathlib import Path

from backend import run_stable_backend
from defaults import DEFAULT_CASE_TIMEOUT_S, DEFAULT_PYTHON, SUPPORTED_PRESETS, SUPPORTED_PROFILES, LiteRunConfig
from structures import print_structure_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the minimal Jimu Lite 2-floor/3-floor stable wall builder.")
    parser.add_argument("--preset", choices=SUPPORTED_PRESETS, default="layer1_two_room_row")
    parser.add_argument("--profile", choices=SUPPORTED_PROFILES, default="stable")
    parser.add_argument("--y-offset", type=float, default=0.0)
    parser.add_argument("--render-mode", choices=["none", "human"], default="none")
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--video-path", type=Path, default=None)
    parser.add_argument("--case-timeout-s", type=float, default=DEFAULT_CASE_TIMEOUT_S)
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--run-name", default=None)
    parser.add_argument(
        "--jimu-start-from-built-first-layer",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="For the triangle-roof preset, pre-place the first-layer square walls and run only the four second-layer triangle roles.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = LiteRunConfig(
        preset=args.preset,
        profile=args.profile,
        y_offset=args.y_offset,
        render_mode=args.render_mode,
        record_video=bool(args.record_video),
        video_path=args.video_path,
        case_timeout_s=float(args.case_timeout_s),
        python=args.python,
        run_name=args.run_name,
        dry_run=bool(args.dry_run),
        start_from_built_first_layer=bool(args.jimu_start_from_built_first_layer),
    )
    print_structure_summary(config.preset)
    result = run_stable_backend(config)
    if result.video_path is not None:
        print(f"[jimu-lite] video={result.video_path}")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
