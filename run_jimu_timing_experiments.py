from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PYTHON = Path(os.environ.get("JIMU_PYTHON", sys.executable))
RUN_FOUR_WALL = ROOT / "run_four_wall.py"
MEDIA_DIR = ROOT / "runs" / "logs"


STRUCTURES = {
    "two_floor": "layer1_two_room_row",
    "three_floor": "layer1_three_room_row",
}


VARIANT_EXTRA_ARGS = {
    "baseline_current": [],
    "transport_hover_extra_0_only": ["--jimu-transport-hover-extra-heights-m", "0.0"],
    "top_pairs_2": ["--", "--fast-chain-top-pairs", "2"],
    "final_contact_check_1": ["--", "--joint-search-max-final-contact-checks", "1"],
    "prefetch_off": ["--", "--no-next-cycle-plan-prefetch"],
    "firstvalid_observe_only": ["--", "--fast-chain-preselect-first-valid"],
    "success_priority_cache": ["--", "--jimu-wall-success-priority-cache"],
    "transport_dedup": ["--", "--jimu-dedup-transport-candidates"],
    "success_cache_plus_dedup": [
        "--",
        "--jimu-wall-success-priority-cache",
        "--jimu-dedup-transport-candidates",
    ],
}


BASE_ARGS = [
    "--target-floor-world-xy",
    "0.075",
    "0.0",
    "--preplace-room-floors",
    "--jimu-wall-cycle-filter",
    "all",
    "--jimu-refill-source-enabled",
    "--jimu-refill-slot-xy",
    "-0.615",
    "-0.25",
    "--jimu-refill-inventory-xy",
    "-0.60",
    "0.0",
    "--jimu-refill-inventory-count",
    "30",
    "--jimu-refill-inventory-cols",
    "6",
    "--jimu-build-order",
    "shared_first_far_to_near",
    "--jimu-access-preserving-order",
    "--jimu-wall-approach-mode",
    "outside",
    "--jimu-allow-horizontal-wall-approach",
    "--no-jimu-force-topdown-wall-approach",
    "--jimu-wall-outside-approach-distance-m",
    "0.03",
    "--jimu-release-pos-tol-m",
    "0.005",
    "--jimu-release-rot-tol-deg",
    "5.0",
    "--no-jimu-pin-released-piece-to-goal",
    "--jimu-snap-released-piece-to-goal-if-valid",
    "--jimu-final-state-collision-check",
    "--render-mode",
    "none",
    "--sim-motion-mode",
    "playback",
    "--sim-motion-playback-max-delta",
    "0.08",
    "--sim-motion-playback-waypoint-stride",
    "1",
    "--sim-motion-playback-max-path-frames",
    "0",
    "--sim-motion-playback-sleep",
    "0",
    "--show-goal-preview",
    "--goal-preview-alpha",
    "0.2",
    "--goal-preview-color",
    "1.0",
    "1.0",
    "1.0",
    "--keep-runtime-dir",
    "--no-scripted-sim-fallback",
]


CHILD_BASE_ARGS = [
    "--jimu-preplace-hold-steps",
    "5",
    "--sim-motion-playback-hold-steps",
    "0",
]


def merge_extra(extra: list[str]) -> tuple[list[str], list[str]]:
    top_level: list[str] = []
    child: list[str] = list(CHILD_BASE_ARGS)
    if "--" in extra:
        idx = extra.index("--")
        top_level.extend(extra[:idx])
        child.extend(extra[idx + 1 :])
    else:
        top_level.extend(extra)
    return top_level, child


def run_one(structure_key: str, variant: str, repeat: int, *, dry_run: bool = False) -> int:
    if structure_key not in STRUCTURES:
        raise ValueError(f"Unknown structure {structure_key!r}")
    if variant not in VARIANT_EXTRA_ARGS:
        raise ValueError(f"Unknown variant {variant!r}")
    run_name = f"timing_novideo_{structure_key}_{variant}_r{repeat:02d}"
    log_path = MEDIA_DIR / f"{run_name}.log"
    top_extra, child_extra = merge_extra(VARIANT_EXTRA_ARGS[variant])
    cmd = [
        str(PYTHON),
        "-B",
        str(RUN_FOUR_WALL),
        "--run-name",
        run_name,
        "--structure-preset",
        STRUCTURES[structure_key],
        *BASE_ARGS,
        *top_extra,
        "--",
        *child_extra,
    ]
    print(f"[jimu-exp] run={run_name}")
    print("[jimu-exp] command:", " ".join(cmd))
    if dry_run:
        return 0
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        completed = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
        elapsed = time.perf_counter() - start
        log.write(f"\n[codex-timing] run={run_name} exit={completed.returncode} elapsed_sec={elapsed:.3f}\n")
    print(f"[jimu-exp] done run={run_name} exit={completed.returncode} elapsed_sec={elapsed:.3f} log={log_path}")
    return int(completed.returncode)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True, choices=sorted(VARIANT_EXTRA_ARGS))
    parser.add_argument("--structures", nargs="+", default=["two_floor", "three_floor"], choices=sorted(STRUCTURES))
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--start-repeat", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stop-on-failure", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    exit_code = 0
    for repeat in range(int(args.start_repeat), int(args.start_repeat) + int(args.repeats)):
        for structure in args.structures:
            code = run_one(structure, args.variant, repeat, dry_run=bool(args.dry_run))
            if code != 0:
                exit_code = code
                if bool(args.stop_on_failure):
                    sys.exit(exit_code)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
