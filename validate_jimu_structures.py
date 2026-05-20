from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import jimu_structures
import run_four_wall


ROOT = Path(__file__).resolve().parent
DEFAULT_PYTHON = run_four_wall.DEFAULT_PYTHON


@dataclass(frozen=True)
class ValidationCase:
    name: str
    structure_preset: str
    custom_name: str = ""
    custom_layers: int = 1
    custom_cells: str = ""
    reason: str = ""


DEFAULT_CASES: tuple[ValidationCase, ...] = (
    ValidationCase(
        name="four_wall_baseline",
        structure_preset="four_wall",
        reason="Baseline regression for the original four-wall task.",
    ),
    ValidationCase(
        name="layer1_two_room_row",
        structure_preset="layer1_two_room_row",
        reason="First one-layer expansion beyond a single room.",
    ),
    ValidationCase(
        name="layer1_three_room_row",
        structure_preset="layer1_three_room_row",
        reason="Highest-priority one-layer smoke target before moving to upper floors.",
    ),
    ValidationCase(
        name="layer2_three_room_l",
        structure_preset="layer2_three_room_l",
        reason="Two-layer representative with multiple rooms and no forced early fallback.",
    ),
    ValidationCase(
        name="layer3_two_room_row",
        structure_preset="layer3_two_room_row",
        reason="Three-layer representative before attempting wider five-room structures.",
    ),
)

EXTENDED_CASES: tuple[ValidationCase, ...] = (
    ValidationCase(
        name="layer1_four_room_t",
        structure_preset="layer1_four_room_t",
        reason="Extended one-layer T layout after three-room smoke succeeds.",
    ),
    ValidationCase(
        name="layer1_five_room_cross",
        structure_preset="layer1_five_room_cross",
        reason="Largest one-layer cross layout.",
    ),
    ValidationCase(
        name="layer2_five_room_wing",
        structure_preset="layer2_five_room_wing",
        reason="Largest two-layer wing layout.",
    ),
    ValidationCase(
        name="layer3_five_room_wing",
        structure_preset="layer3_five_room_wing",
        reason="Largest three-layer wing layout.",
    ),
)

CUSTOM_EXAMPLES: tuple[ValidationCase, ...] = (
    ValidationCase(
        name="custom_layer1_cross",
        structure_preset=jimu_structures.CUSTOM_ROOM_GRID_PRESET,
        custom_name="custom_cross",
        custom_layers=1,
        custom_cells="0,0;-1,0;1,0;0,-1;0,1",
        reason="Custom one-layer cross without adding a preset.",
    ),
    ValidationCase(
        name="custom_layer2_l",
        structure_preset=jimu_structures.CUSTOM_ROOM_GRID_PRESET,
        custom_name="custom_l2_l",
        custom_layers=2,
        custom_cells="0,0;1,0;1,-1",
        reason="Custom two-layer L layout without adding a preset.",
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plan and validate Jimu room-structure assembly cases.")
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--mode", choices=["plan", "run"], default="plan")
    parser.add_argument("--case-set", choices=["smoke", "extended", "custom", "all"], default="smoke")
    parser.add_argument("--cases", default="", help="Comma-separated case names to run from the selected case set.")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--render-mode", default="human")
    parser.add_argument("--sim-motion-mode", choices=["teleport", "playback"], default="teleport")
    parser.add_argument("--timeout-sec", type=float, default=900.0)
    parser.add_argument("--stop-on-fail", action="store_true")
    parser.add_argument("--extra-run-arg", action="append", default=[])
    return parser.parse_args()


def selected_cases(args: argparse.Namespace) -> list[ValidationCase]:
    cases: list[ValidationCase] = []
    if args.case_set in {"smoke", "all"}:
        cases.extend(DEFAULT_CASES)
    if args.case_set in {"extended", "all"}:
        cases.extend(EXTENDED_CASES)
    if args.case_set in {"custom", "all"}:
        cases.extend(CUSTOM_EXAMPLES)
    wanted = {item.strip() for item in str(args.cases or "").split(",") if item.strip()}
    if wanted:
        cases = [case for case in cases if case.name in wanted]
        missing = sorted(wanted - {case.name for case in cases})
        if missing:
            raise ValueError(f"unknown validation case(s): {missing}")
    return cases


def case_to_preset(case: ValidationCase) -> run_four_wall.StructurePreset:
    class CaseArgs:
        structure_preset = case.structure_preset
        custom_structure_name = case.custom_name or case.name
        custom_room_layers = case.custom_layers
        custom_room_cells = case.custom_cells or "0,0"

    return run_four_wall.structure_preset_from_args(CaseArgs())


def layer_counts_for_roles(roles: tuple[str, ...]) -> dict[int, int]:
    counts: Counter[int] = Counter()
    for role in roles:
        match = re.search(r"_l([123])_(right|back|left|front)$", role)
        counts[int(match.group(1)) if match else 1] += 1
    return dict(sorted(counts.items()))


def source_positions(count: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index in range(int(count)):
        pose = run_four_wall.source_pose_for_index(index)
        pos = [float(v) for v in pose[:3, 3].tolist()]
        rows.append({"index": index + 1, "x": pos[0], "y": pos[1], "z": pos[2]})
    return rows


def source_diagnostics(count: int) -> dict[str, Any]:
    positions = source_positions(count)
    xs = [item["x"] for item in positions]
    ys = [item["y"] for item in positions]
    warnings: list[str] = []
    if ys and min(ys) < -0.72:
        warnings.append("source stack extends far in negative Y; later panels may be harder to reach.")
    if xs and max(xs) > 0.06:
        warnings.append("source stack extends near positive X; check gripper reach and camera framing.")
    if count > 32:
        warnings.append("large panel count; use staged validation and expect upper floors to rely on scripted transport.")
    return {
        "count": count,
        "x_range": [min(xs), max(xs)] if xs else [0.0, 0.0],
        "y_range": [min(ys), max(ys)] if ys else [0.0, 0.0],
        "grid_columns": 4,
        "warnings": warnings,
    }


def target_diagnostics(layers: int, cells: tuple[jimu_structures.Cell, ...], role_count: int) -> dict[str, Any]:
    extents = [0.100058, 0.013194, 0.088722]
    room_spacing_x = extents[0] * 1.30
    room_spacing_z = extents[2] * 1.30
    if not cells:
        return {
            "x_range": [0.0, 0.0],
            "z_range": [0.0, 0.0],
            "span_x": 0.0,
            "span_z": 0.0,
            "warnings": [],
        }
    xs = [-float(ix) * room_spacing_x for ix, _ in cells]
    zs = [float(iz) * room_spacing_z for _, iz in cells]
    span_x = max(xs) - min(xs)
    span_z = max(zs) - min(zs)
    warnings: list[str] = []
    if span_x > 0.32:
        warnings.append("target rooms span more than 0.32m in X; outer rooms may be harder to reach.")
    if span_z > 0.28:
        warnings.append("target rooms span more than 0.28m in Z; check camera framing and gripper clearance.")
    if int(layers) >= 3 and role_count >= 30:
        warnings.append("three-layer multi-room case; validate lower floors first and expect scripted transport on upper layers.")
    return {
        "x_range": [min(xs), max(xs)],
        "z_range": [min(zs), max(zs)],
        "span_x": span_x,
        "span_z": span_z,
        "room_spacing_x": room_spacing_x,
        "room_spacing_z": room_spacing_z,
        "warnings": warnings,
    }


def plan_case(case: ValidationCase) -> dict[str, Any]:
    preset = case_to_preset(case)
    custom = preset.custom_layout
    if custom is not None:
        layers = custom.layers
        cells = custom.cells
        policy = custom.scripted_preempt
    elif jimu_structures.is_layer_structure_preset(preset.name):
        layout = jimu_structures.get_structure_layout(preset.name)
        layers = layout.layers
        cells = layout.cells
        policy = layout.scripted_preempt
    else:
        layers = max(layer_counts_for_roles(preset.pick_roles) or {1: 0})
        cells = ()
        policy = jimu_structures.ScriptedPreemptPolicy()
    return {
        "case": case.name,
        "preset": case.structure_preset,
        "canonical_name": preset.name,
        "reason": case.reason,
        "layers": layers,
        "cells": [list(cell) for cell in cells],
        "role_count": len(preset.pick_roles),
        "layer_counts": layer_counts_for_roles(preset.pick_roles),
        "scripted_preempt": {"min_layer": policy.min_layer, "after_cycle": policy.after_cycle},
        "source": source_diagnostics(len(preset.pick_roles)),
        "target": target_diagnostics(layers, cells, len(preset.pick_roles)),
    }


def run_command_for_case(case: ValidationCase, args: argparse.Namespace, run_name: str) -> list[str]:
    cmd = [
        str(args.python),
        "-B",
        str(ROOT / "run_four_wall.py"),
        "--structure-preset",
        case.structure_preset,
        "--render-mode",
        str(args.render_mode),
        "--sim-motion-mode",
        str(args.sim_motion_mode),
        "--run-name",
        run_name,
    ]
    if case.structure_preset == jimu_structures.CUSTOM_ROOM_GRID_PRESET:
        cmd.extend(
            [
                "--custom-structure-name",
                case.custom_name or case.name,
                "--custom-room-layers",
                str(case.custom_layers),
                "--custom-room-cells",
                case.custom_cells,
            ]
        )
    cmd.extend(list(args.extra_run_arg or []))
    return cmd


def summarize_log(log_path: Path, elapsed: float, exit_code: int) -> dict[str, Any]:
    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    cycle_matches = re.findall(r"cycle\s+(\d+)\s+success\s*=\s*(True|False)", text)
    failed_cycles = [int(idx) for idx, ok in cycle_matches if ok != "True"]
    final_match = re.search(r"final success\s*=\s*(True|False)", text)
    fallback_count = len(re.findall(r"\[scripted-fallback\]\s+completing dry-run cycle", text))
    curobo_failure_lines = [
        line
        for line in text.splitlines()
        if any(token in line for token in ("planning/execution failed", "MotionGenStatus", "[FAIL]", "collision diag"))
    ][-20:]
    return {
        "exit_code": int(exit_code),
        "elapsed_sec": float(elapsed),
        "cycle_count": len(cycle_matches),
        "failed_cycles": failed_cycles,
        "final_success": final_match.group(1) == "True" if final_match else False,
        "scripted_fallback_count": fallback_count,
        "diagnostic_tail": curobo_failure_lines,
    }


def run_case(case: ValidationCase, args: argparse.Namespace, output_dir: Path) -> dict[str, Any]:
    run_name = f"validation_{case.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    case_dir = output_dir / case.name
    case_dir.mkdir(parents=True, exist_ok=True)
    log_path = case_dir / "run.log"
    cmd = run_command_for_case(case, args, run_name)
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log_file:
        completed = subprocess.run(
            cmd,
            cwd=str(ROOT),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
            timeout=float(args.timeout_sec),
        )
    elapsed = time.perf_counter() - started
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(f"\nexit={completed.returncode} elapsed={elapsed}\n")
    summary = summarize_log(log_path, elapsed, completed.returncode)
    summary.update({"case": case.name, "run_name": run_name, "log_path": str(log_path)})
    return summary


def main() -> int:
    args = parse_args()
    cases = selected_cases(args)
    output_dir = args.output_dir or (ROOT / "runs" / f"validation_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    plan = [plan_case(case) for case in cases]
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "plan": plan}, ensure_ascii=False, indent=2))
    if args.mode == "plan":
        return 0

    results: list[dict[str, Any]] = []
    for case in cases:
        print(f"[validation] running {case.name}: {case.reason}", flush=True)
        try:
            result = run_case(case, args, output_dir)
        except subprocess.TimeoutExpired as exc:
            result = {"case": case.name, "exit_code": -1, "elapsed_sec": float(args.timeout_sec), "final_success": False, "error": f"TimeoutExpired: {exc}"}
        results.append(result)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        (output_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.stop_on_fail and not bool(result.get("final_success")):
            return 1
    return 0 if all(bool(item.get("final_success")) for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
