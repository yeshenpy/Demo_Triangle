from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


PROFILE_RE = re.compile(
    r"\[planning_profile\]\s+(?P<object>.+?)\s+\|\s+(?P<stage>.+?)\s+\|\s+"
    r"(?P<n>\d+)\s+\|\s+(?P<ok>\d+)\s+\|\s+(?P<total>[\d.]+)\s+\|"
)
ELAPSED_RE = re.compile(r"\[codex-timing\].*?elapsed_sec=([\d.]+)")
SNAP_RE = re.compile(r"pos_err=([\d.]+)mm/5\.0mm,\s+rot_err=([\d.]+)deg/5\.00deg")
FINAL_COLLISION_RE = re.compile(r"penetration_violations=(\d+)")
CYCLE_SUCCESS_RE = re.compile(r"cycle\s+(\d+)\s+success\s+=\s+(True|False)")
SELECTED_CHAIN_RE = re.compile(r"\[joint_search\] selected chain: grasp=(.*?), pre_place=(.*?), total_score=([\d.\-]+)")
TRANSPORT_COUNT_RE = re.compile(
    r"\[joint_search\] transport-hover pair candidate count for (.*?) \((.*?)\): "
    r"(\d+), needed_winners=(\d+), transport_max_winners=(\d+), final_contact_precheck=(\w+)"
)
DEDUP_RE = re.compile(r"\[jimu-dedup\]\s+(.*?): removed\s+(\d+)/(\d+)\s+duplicate transport candidate")
PRIORITY_RE = re.compile(r"\[jimu-priority\]\s+(.*?): key=([^ ]+).*")
PREFETCH_HIT_RE = re.compile(r"\[prefetch\] using cached plan for (.*?): .*start_q_delta=([\d.]+)")
PREFETCH_REJECT_RE = re.compile(r"\[prefetch\] rejected plan for (.*?): (.*)")
FINAL_CONTACT_VALIDATE_RE = re.compile(r"\[joint_search\] validating final contact before accepting chain: hover=(.*)")


def read_text_auto(path: Path) -> str:
    data = path.read_bytes()
    if data.startswith(b"\xff\xfe") or data.startswith(b"\xfe\xff"):
        return data.decode("utf-16", errors="ignore")
    if data[:200].count(b"\x00") > 20:
        return data.decode("utf-16-le", errors="ignore")
    text = data.decode("utf-8", errors="ignore")
    if b"\x00" in data:
        # Older experiment logs were accidentally mixed: subprocess bytes first,
        # then a UTF-16LE timing footer without a BOM. Removing NUL bytes keeps
        # ordinary UTF-8 content single-counted while making the footer readable.
        text = text.replace("\x00", "")
    return text


def summarize_log(path: Path) -> dict[str, Any]:
    text = read_text_auto(path)
    elapsed_values = [float(v) for v in ELAPSED_RE.findall(text)]
    snaps = [(float(pos), float(rot)) for pos, rot in SNAP_RE.findall(text)]
    collision_values = [int(v) for v in FINAL_COLLISION_RE.findall(text)]
    cycles = [(int(idx), value == "True") for idx, value in CYCLE_SUCCESS_RE.findall(text)]
    selected_chains = [
        {"grasp": grasp, "pre_place": pre_place, "score": float(score)}
        for grasp, pre_place, score in SELECTED_CHAIN_RE.findall(text)
    ]
    transport_counts = [
        {
            "grasp": grasp,
            "mode": mode,
            "candidate_count": int(count),
            "needed_winners": int(needed),
            "transport_max_winners": int(max_winners),
            "final_contact_precheck": precheck,
        }
        for grasp, mode, count, needed, max_winners, precheck in TRANSPORT_COUNT_RE.findall(text)
    ]
    dedup_events = [
        {"context": context, "removed": int(removed), "before": int(before)}
        for context, removed, before in DEDUP_RE.findall(text)
    ]
    priority_events = [
        {"context": context, "key": key}
        for context, key in PRIORITY_RE.findall(text)
    ]
    prefetch_hits = [
        {"target": target, "start_q_delta": float(delta)}
        for target, delta in PREFETCH_HIT_RE.findall(text)
    ]
    prefetch_rejects = [
        {"target": target, "reason": reason.strip()}
        for target, reason in PREFETCH_REJECT_RE.findall(text)
    ]
    final_contact_validations = FINAL_CONTACT_VALIDATE_RE.findall(text)

    stages: dict[str, dict[str, float]] = defaultdict(lambda: {"n": 0, "ok": 0, "total_ms": 0.0})
    objects: dict[str, dict[str, float]] = defaultdict(lambda: {"n": 0, "ok": 0, "total_ms": 0.0})
    object_stage: dict[str, dict[str, dict[str, float]]] = defaultdict(
        lambda: defaultdict(lambda: {"n": 0, "ok": 0, "total_ms": 0.0})
    )
    for match in PROFILE_RE.finditer(text):
        obj = match.group("object").strip()
        stage = match.group("stage").strip()
        n = int(match.group("n"))
        ok = int(match.group("ok"))
        total = float(match.group("total"))
        for bucket in (stages[stage], objects[obj], object_stage[obj][stage]):
            bucket["n"] += n
            bucket["ok"] += ok
            bucket["total_ms"] += total

    max_snap_pos = max((pos for pos, _ in snaps), default=0.0)
    max_snap_rot = max((rot for _, rot in snaps), default=0.0)
    release_fail_count = text.count("[release-pose][FAIL]")
    retry_count = text.count("[release-pose-retry]")
    final_success = "final success = True" in text
    return {
        "path": str(path),
        "name": path.name,
        "elapsed_sec": elapsed_values[-1] if elapsed_values else None,
        "success": final_success,
        "cycle_count": len(cycles),
        "cycle_failures": [idx for idx, ok in cycles if not ok],
        "release_pose_fail_messages": release_fail_count,
        "release_pose_retry_messages": retry_count,
        "max_release_snap_pos_mm": max_snap_pos,
        "max_release_snap_rot_deg": max_snap_rot,
        "final_penetration_violations": collision_values[-1] if collision_values else None,
        "stage_totals": dict(stages),
        "object_totals": dict(objects),
        "object_stage_totals": {obj: dict(stage_map) for obj, stage_map in object_stage.items()},
        "selected_chains": selected_chains,
        "transport_counts": transport_counts,
        "dedup_events": dedup_events,
        "priority_events": priority_events,
        "prefetch_hits": prefetch_hits,
        "prefetch_rejects": prefetch_rejects,
        "final_contact_validation_count": len(final_contact_validations),
    }


def group_key(name: str) -> str:
    stem = Path(name).stem
    return re.sub(r"_r\d+$", "", stem)


def aggregate(logs: list[dict[str, Any]]) -> dict[str, Any]:
    elapsed = [float(item["elapsed_sec"]) for item in logs if item.get("elapsed_sec") is not None]
    stage_totals: dict[str, dict[str, float]] = defaultdict(lambda: {"n": 0, "ok": 0, "total_ms": 0.0})
    object_totals: dict[str, dict[str, float]] = defaultdict(lambda: {"n": 0, "ok": 0, "total_ms": 0.0})
    for item in logs:
        for stage, rec in item["stage_totals"].items():
            stage_totals[stage]["n"] += rec["n"]
            stage_totals[stage]["ok"] += rec["ok"]
            stage_totals[stage]["total_ms"] += rec["total_ms"]
        for obj, rec in item["object_totals"].items():
            object_totals[obj]["n"] += rec["n"]
            object_totals[obj]["ok"] += rec["ok"]
            object_totals[obj]["total_ms"] += rec["total_ms"]

    return {
        "runs": len(logs),
        "successes": sum(1 for item in logs if item["success"]),
        "elapsed_mean_sec": mean(elapsed) if elapsed else None,
        "elapsed_min_sec": min(elapsed) if elapsed else None,
        "elapsed_max_sec": max(elapsed) if elapsed else None,
        "elapsed_std_sec": pstdev(elapsed) if len(elapsed) > 1 else 0.0,
        "max_release_snap_pos_mm": max((item["max_release_snap_pos_mm"] for item in logs), default=0.0),
        "max_release_snap_rot_deg": max((item["max_release_snap_rot_deg"] for item in logs), default=0.0),
        "release_pose_fail_messages": sum(int(item["release_pose_fail_messages"]) for item in logs),
        "release_pose_retry_messages": sum(int(item["release_pose_retry_messages"]) for item in logs),
        "final_penetration_violations": [item["final_penetration_violations"] for item in logs],
        "dedup_removed_count": sum(
            int(event["removed"]) for item in logs for event in item.get("dedup_events", [])
        ),
        "dedup_event_count": sum(len(item.get("dedup_events", [])) for item in logs),
        "priority_event_count": sum(len(item.get("priority_events", [])) for item in logs),
        "prefetch_hit_count": sum(len(item.get("prefetch_hits", [])) for item in logs),
        "prefetch_reject_count": sum(len(item.get("prefetch_rejects", [])) for item in logs),
        "final_contact_validation_count": sum(
            int(item.get("final_contact_validation_count", 0) or 0) for item in logs
        ),
        "top_stages": sorted(stage_totals.items(), key=lambda kv: kv[1]["total_ms"], reverse=True),
        "top_objects": sorted(object_totals.items(), key=lambda kv: kv[1]["total_ms"], reverse=True),
    }


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        if math.isnan(value):
            return "n/a"
        return f"{value:.{digits}f}"
    return str(value)


def write_markdown(groups: dict[str, list[dict[str, Any]]], output: Path) -> None:
    lines = ["# Jimu Timing Summary", ""]
    for key in sorted(groups):
        summary = aggregate(groups[key])
        lines.append(f"## {key}")
        lines.append("")
        lines.append(
            f"- runs: {summary['runs']}, successes: {summary['successes']}/{summary['runs']}, "
            f"elapsed mean/min/max/std: {fmt(summary['elapsed_mean_sec'])}/"
            f"{fmt(summary['elapsed_min_sec'])}/{fmt(summary['elapsed_max_sec'])}/"
            f"{fmt(summary['elapsed_std_sec'])} sec"
        )
        lines.append(
            f"- max release snap: {fmt(summary['max_release_snap_pos_mm'])} mm, "
            f"{fmt(summary['max_release_snap_rot_deg'])} deg; "
            f"release fail messages: {summary['release_pose_fail_messages']}; "
            f"retry messages: {summary['release_pose_retry_messages']}; "
            f"final penetrations: {summary['final_penetration_violations']}"
        )
        lines.append(
            f"- optimization events: dedup {summary['dedup_removed_count']} removed in "
            f"{summary['dedup_event_count']} event(s); priority events: {summary['priority_event_count']}; "
            f"prefetch hit/reject: {summary['prefetch_hit_count']}/{summary['prefetch_reject_count']}; "
            f"final-contact validations: {summary['final_contact_validation_count']}"
        )
        lines.append("")
        lines.append("| top stage | n | ok | total ms | avg ms |")
        lines.append("|---|---:|---:|---:|---:|")
        for stage, rec in summary["top_stages"][:10]:
            avg = rec["total_ms"] / rec["n"] if rec["n"] else 0.0
            lines.append(f"| {stage} | {int(rec['n'])} | {int(rec['ok'])} | {rec['total_ms']:.1f} | {avg:.1f} |")
        lines.append("")
        lines.append("| slow object | total ms |")
        lines.append("|---|---:|")
        for obj, rec in summary["top_objects"][:8]:
            lines.append(f"| {obj} | {rec['total_ms']:.1f} |")
        lines.append("")
    output.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--media-dir",
        type=Path,
        default=Path(os.environ.get("JIMU_MEDIA_DIR", str(Path(__file__).resolve().parent / "runs" / "logs"))),
    )
    parser.add_argument("--pattern", action="append", default=[])
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    args = parser.parse_args()

    patterns = args.pattern or ["timing_novideo_*_r*.log"]
    paths: list[Path] = []
    for pattern in patterns:
        paths.extend(args.media_dir.glob(pattern))
    paths = sorted(set(paths))
    logs = [summarize_log(path) for path in paths]
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in logs:
        groups[group_key(item["name"])].append(item)

    payload = {
        "logs": logs,
        "groups": {key: aggregate(items) for key, items in sorted(groups.items())},
    }
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        write_markdown(groups, args.md_out)

    for key in sorted(groups):
        summary = aggregate(groups[key])
        print(
            f"{key}: {summary['successes']}/{summary['runs']} ok, "
            f"elapsed mean={fmt(summary['elapsed_mean_sec'])}s "
            f"min={fmt(summary['elapsed_min_sec'])}s max={fmt(summary['elapsed_max_sec'])}s "
            f"retry_msgs={summary['release_pose_retry_messages']} "
            f"max_snap={fmt(summary['max_release_snap_pos_mm'])}mm/"
            f"{fmt(summary['max_release_snap_rot_deg'])}deg"
        )


if __name__ == "__main__":
    main()
