from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np
import sapien
from PIL import Image
from transforms3d.quaternions import mat2quat


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import four_wall_task
import jimu_structures
import jimu_place_rules as place_rules


DEFAULT_MESH = ROOT / "red_jimu_cube.glb"
DEFAULT_FLOOR_WORLD_POSITION = np.asarray([-0.4, -0.2, 0.009385], dtype=np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render the final Jimu room structure in a SAPIEN scene.")
    parser.add_argument("--structure-preset", default="layer1_three_room_row")
    parser.add_argument("--custom-structure-name", default=jimu_structures.CUSTOM_ROOM_GRID_PRESET)
    parser.add_argument("--custom-room-layers", type=int, default=1)
    parser.add_argument("--custom-room-cells", default="0,0")
    parser.add_argument("--mesh", type=Path, default=DEFAULT_MESH)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "final_structure_render.png")
    parser.add_argument("--run-log", type=Path, default=None)
    parser.add_argument("--frames-dir", type=Path, default=None)
    parser.add_argument("--video-output", type=Path, default=None)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--width", type=int, default=1400)
    parser.add_argument("--height", type=int, default=1000)
    parser.add_argument("--mesh-scale", type=float, default=0.1)
    parser.add_argument("--floor-world-position", type=float, nargs=3, default=None)
    parser.add_argument("--floor-only", action="store_true")
    return parser.parse_args()


def local_pose_matrix(pose: place_rules.LocalPoseSpec) -> np.ndarray:
    return four_wall_task._jimu_local_pose_matrix(pose).astype(np.float32)


def floor_world_matrix() -> np.ndarray:
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, 0] = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    matrix[:3, 1] = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
    matrix[:3, 2] = np.asarray([0.0, 1.0, 0.0], dtype=np.float32)
    matrix[:3, 3] = np.asarray([0.0, 0.0, 0.0], dtype=np.float32)
    return matrix


def pose_from_matrix(matrix: np.ndarray) -> sapien.Pose:
    matrix = np.asarray(matrix, dtype=np.float32).reshape(4, 4)
    quat = mat2quat(matrix[:3, :3]).astype(np.float32)
    return sapien.Pose(matrix[:3, 3].astype(np.float32), quat)


def make_structure(args: argparse.Namespace):
    four_wall_task._JIMU_SCALED_EXTENTS_CACHE = four_wall_task.DEFAULT_JIMU_MESH_EXTENTS_M.copy()
    preset = jimu_structures.normalize_structure_preset(args.structure_preset)
    if preset == jimu_structures.CUSTOM_ROOM_GRID_PRESET:
        cells = jimu_structures.parse_room_cells(args.custom_room_cells)
        layout = jimu_structures.make_custom_layout(
            name=args.custom_structure_name,
            layers=args.custom_room_layers,
            cells=cells,
        )
        return four_wall_task._make_room_grid_structure(name=layout.name, layers=layout.layers, cells=layout.cells)
    if jimu_structures.is_layer_structure_preset(preset):
        return four_wall_task._make_layer_structure_family(preset)
    if preset == "four_wall":
        return four_wall_task._make_four_wall_structure()
    raise ValueError(f"unsupported render preset: {args.structure_preset!r}")


def add_mesh_actor(scene: sapien.Scene, mesh: Path, scale: float, name: str, pose: sapien.Pose) -> None:
    builder = scene.create_actor_builder()
    builder.add_visual_from_file(str(mesh), scale=[float(scale), float(scale), float(scale)])
    actor = builder.build_kinematic(name=name)
    actor.set_pose(pose)


def look_at(eye: np.ndarray, target: np.ndarray) -> sapien.Pose:
    eye = np.asarray(eye, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    left = np.cross(np.asarray([0.0, 0.0, 1.0], dtype=np.float32), forward)
    left = left / np.linalg.norm(left)
    up = np.cross(forward, left)
    rotation = np.eye(3, dtype=np.float32)
    rotation[:, 0] = forward
    rotation[:, 1] = left
    rotation[:, 2] = up
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = eye
    return pose_from_matrix(matrix)


def placed_roles_from_log(log_path: Path) -> list[str]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    roles: list[str] = []
    seen: set[str] = set()
    pattern = re.compile(r"\[scene cache\] kept placed object (?P<role>[A-Za-z0-9_]+) in the cached scene")
    for match in pattern.finditer(text):
        role = match.group("role")
        if role in seen:
            continue
        seen.add(role)
        roles.append(role)
    if roles:
        return roles
    fallback = re.compile(r"\[scripted-fallback\] completing dry-run cycle for (?P<role>[A-Za-z0-9_]+):")
    for match in fallback.finditer(text):
        role = match.group("role")
        if role in seen:
            continue
        seen.add(role)
        roles.append(role)
    return roles


def render_scene(args: argparse.Namespace, visible_roles: set[str] | None = None, output_path: Path | None = None) -> Path:
    output = output_path or args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    structure = make_structure(args)
    scene = sapien.Scene()
    scene.set_timestep(1.0 / 60.0)
    scene.set_ambient_light([0.55, 0.55, 0.55])
    scene.add_directional_light([0.2, -0.4, -1.0], [2.0, 2.0, 2.0], shadow=True)
    scene.add_point_light([0.6, -0.7, 0.9], [1.6, 1.5, 1.4], shadow=True)

    table_builder = scene.create_actor_builder()
    table_builder.add_box_visual(half_size=[0.75, 0.75, 0.012], material=[0.72, 0.72, 0.68, 1.0])
    table = table_builder.build_static(name="table")
    table.set_pose(sapien.Pose([-0.35, -0.25, -0.018]))

    floor_T = floor_world_matrix()
    floor_T[:3, 3] = (
        np.asarray(args.floor_world_position, dtype=np.float32)
        if args.floor_world_position is not None
        else DEFAULT_FLOOR_WORLD_POSITION
    )
    add_mesh_actor(scene, args.mesh, args.mesh_scale, "floor", pose_from_matrix(floor_T))
    if not bool(args.floor_only):
        for role in structure.pick_roles:
            if visible_roles is not None and role not in visible_roles:
                continue
            spec = structure.role_specs[role]
            if int(spec.layer) == 1:
                world_T = floor_T @ local_pose_matrix(spec.local_pose)
            else:
                parent_name = spec.target_name
                parent_spec = structure.role_specs[parent_name]
                parent_T = floor_T @ local_pose_matrix(parent_spec.local_pose)
                world_T = parent_T.copy()
                world_T[:3, 3] += np.asarray([0.0, 0.0, float(spec.local_pose.position[2])], dtype=np.float32)
            add_mesh_actor(scene, args.mesh, args.mesh_scale, role, pose_from_matrix(world_T))

    all_points = []
    for actor in scene.get_all_actors():
        name = str(getattr(actor, "name", "") or "")
        if name == "table":
            continue
        pose = actor.pose
        all_points.append(np.asarray(pose.p, dtype=np.float32).reshape(3))
    center = np.mean(np.asarray(all_points, dtype=np.float32), axis=0)
    camera = scene.add_camera(
        name="final_structure_camera",
        width=int(args.width),
        height=int(args.height),
        fovy=math.radians(42.0),
        near=0.01,
        far=10.0,
    )
    camera.set_pose(look_at(center + np.asarray([0.42, -0.55, 0.42], dtype=np.float32), center + np.asarray([0.0, 0.0, 0.04], dtype=np.float32)))
    scene.update_render()
    camera.take_picture()
    color = camera.get_picture("Color")
    rgb = np.clip(np.asarray(color[..., :3]) * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(rgb).save(output)
    return output


def render_step_frames(args: argparse.Namespace) -> tuple[list[Path], Path | None]:
    if args.run_log is None:
        raise ValueError("--run-log is required when --frames-dir is used")
    roles = placed_roles_from_log(args.run_log)
    if not roles:
        raise ValueError(f"no placed roles found in log: {args.run_log}")
    frames_dir = args.frames_dir or (args.output.parent / "frames")
    frames_dir.mkdir(parents=True, exist_ok=True)
    frames: list[Path] = []
    visible: set[str] = set()
    for index, role in enumerate(roles, start=1):
        visible.add(role)
        frame_path = frames_dir / f"step_{index:03d}_{role}.png"
        render_scene(args, visible_roles=set(visible), output_path=frame_path)
        frames.append(frame_path)
    video_path = args.video_output
    if video_path is not None:
        make_video(frames, video_path, fps=args.fps)
    return frames, video_path


def make_video(frames: list[Path], output: Path, *, fps: float) -> None:
    import cv2

    output.parent.mkdir(parents=True, exist_ok=True)
    first = cv2.imread(str(frames[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise RuntimeError(f"failed to read first frame: {frames[0]}")
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), float(max(fps, 0.1)), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"failed to open video writer: {output}")
    try:
        for frame_path in frames:
            frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError(f"failed to read frame: {frame_path}")
            if frame.shape[:2] != (height, width):
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            writer.write(frame)
        for _ in range(max(int(round(fps * 2)), 1)):
            writer.write(frame)
    finally:
        writer.release()


def main() -> int:
    args = parse_args()
    if args.frames_dir is not None or args.video_output is not None:
        frames, video = render_step_frames(args)
        print(f"frames={len(frames)} dir={frames[0].parent}")
        if video is not None:
            print(video)
        return 0
    output = render_scene(args)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
