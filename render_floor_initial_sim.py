from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import sys
from pathlib import Path

import gymnasium as gym
import sapien
from mani_skill.utils import sapien_utils
import mani_skill.agents.robots as robots_pkg
import mani_skill.envs.tasks.digital_twins as dt_pkg
import numpy as np
from PIL import Image
import trimesh
from transforms3d.quaternions import mat2quat


ROOT = Path(__file__).resolve().parent
DEFAULT_PORTABLE_REPRO_DIR = Path(
    os.environ.get(
        "JIMU_PORTABLE_REPRO_DIR",
        r"D:\Lite\jimu_four_wall_portable_full_bundle_20260517_232909\Beta_demo-codex-v0.9\jimu_portable_repro",
    )
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render the visible initial floor tile in the ManiSkill scene.")
    parser.add_argument("--portable-repro-dir", type=Path, default=DEFAULT_PORTABLE_REPRO_DIR)
    parser.add_argument("--mesh", type=Path, default=ROOT / "red_jimu_tile_74x74x6p5.glb")
    parser.add_argument("--mesh-scale", type=float, default=1.0)
    parser.add_argument("--floor-world-xy", type=float, nargs=2, default=[0.0, 0.35])
    parser.add_argument("--floor-z", type=float, default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "floor_initial_sim.png")
    parser.add_argument("--render-backend", default="cpu")
    parser.add_argument("--camera-eye", type=float, nargs=3, default=[0.35, 0.72, 0.45])
    parser.add_argument("--camera-target", type=float, nargs=3, default=[0.0, 0.35, 0.04])
    parser.add_argument("--floor-face-up", choices=["positive_y", "negative_y"], default="negative_y")
    return parser.parse_args()


def ensure_portable_env(portable_repro_dir: Path) -> None:
    extra_root = portable_repro_dir / "maniskill_env" / "mani_skill"
    if not extra_root.exists():
        raise FileNotFoundError(str(extra_root))
    robots_path = str(extra_root / "agents" / "robots")
    dt_path = str(extra_root / "envs" / "tasks" / "digital_twins")
    if robots_path not in robots_pkg.__path__:
        robots_pkg.__path__.append(robots_path)
    if dt_path not in dt_pkg.__path__:
        dt_pkg.__path__.append(dt_path)
    importlib.import_module("mani_skill.agents.robots.realman")
    task_path = extra_root / "envs" / "tasks" / "digital_twins" / "so101_arm_with_two_cameras" / "pick_jiaobang.py"
    spec = importlib.util.spec_from_file_location("jimu_portable_pick_jiaobang_for_floor_render", task_path)
    if spec is None or spec.loader is None:
        raise ImportError(str(task_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


def floor_world_matrix(xy: list[float], z: float, face_up: str) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, 0] = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    if face_up == "negative_y":
        matrix[:3, 1] = np.asarray([0.0, 0.0, -1.0], dtype=np.float32)
        matrix[:3, 2] = np.asarray([0.0, 1.0, 0.0], dtype=np.float32)
    else:
        matrix[:3, 1] = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
        matrix[:3, 2] = np.asarray([0.0, -1.0, 0.0], dtype=np.float32)
    matrix[:3, 3] = np.asarray([float(xy[0]), float(xy[1]), float(z)], dtype=np.float32)
    return matrix


def floor_center_z_for_table(mesh: Path, scale: float, face_up: str, table_z: float = 0.0) -> float:
    loaded = trimesh.load(mesh, force="scene")
    geom = loaded if isinstance(loaded, trimesh.Trimesh) else loaded.dump(concatenate=True)
    if geom is None:
        raise ValueError(f"No mesh geometry found in {mesh}")
    geom = geom.copy()
    geom.apply_scale(float(scale))
    verts = np.asarray(geom.vertices, dtype=np.float32)
    R = floor_world_matrix([0.0, 0.0], 0.0, face_up)[:3, :3]
    world_rel = (R @ verts.T).T
    return float(table_z - np.min(world_rel[:, 2]))


def add_floor_actor(env, mesh: Path, scale: float, matrix: np.ndarray) -> None:
    import sapien

    builder = env.unwrapped.scene.create_actor_builder()
    builder.add_visual_from_file(str(mesh), scale=[float(scale), float(scale), float(scale)])
    actor = builder.build_kinematic(name="visible_floor")
    actor.set_pose(sapien.Pose(matrix[:3, 3].astype(np.float32), mat2quat(matrix[:3, :3]).astype(np.float32)))


def capture_rgb(env) -> np.ndarray:
    value = env.render()
    arr = np.asarray(value)
    if arr.ndim == 4:
        arr = arr[0]
    arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        if np.nanmax(arr) <= 1.5:
            arr = arr * 255.0
        arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
    return arr


def set_render_camera(env, eye: list[float], target: list[float]) -> None:
    scene = getattr(getattr(env, "unwrapped", env), "scene", None)
    if scene is None:
        return
    pose_value = sapien_utils.look_at(eye, target)
    try:
        raw = np.asarray(pose_value.raw_pose.cpu().numpy(), dtype=np.float32).reshape(-1, 7)[0]
        pose = sapien.Pose(raw[:3], raw[3:7])
    except Exception:
        pose = pose_value
    for camera in list((getattr(scene, "human_render_cameras", {}) or {}).values()):
        render_camera = getattr(camera, "camera", None)
        if render_camera is None:
            continue
        set_local_pose = getattr(render_camera, "set_local_pose", None)
        if callable(set_local_pose):
            set_local_pose(pose)
        else:
            render_camera.local_pose = pose
    try:
        scene.update_render(update_sensors=False, update_human_render_cameras=True)
    except TypeError:
        scene.update_render()
    except Exception:
        pass


def main() -> int:
    args = parse_args()
    ensure_portable_env(args.portable_repro_dir)
    env_kwargs = dict(
        robot_uids="RM75",
        obs_mode="none",
        control_mode="pd_joint_pos",
        render_mode="rgb_array",
        max_episode_steps=500,
        object_asset_path=str(args.mesh),
        object_scale=float(args.mesh_scale),
    )
    if str(args.render_backend or "").strip():
        env_kwargs["render_backend"] = str(args.render_backend)
    env = gym.make("Two_finger_PickJiaobang-v1", **env_kwargs)
    try:
        env.reset(seed=0)
        floor_z = (
            floor_center_z_for_table(args.mesh, float(args.mesh_scale), str(args.floor_face_up))
            if args.floor_z is None
            else float(args.floor_z)
        )
        T = floor_world_matrix(list(args.floor_world_xy), floor_z, str(args.floor_face_up))
        add_floor_actor(env, args.mesh, float(args.mesh_scale), T)
        set_render_camera(env, list(args.camera_eye), list(args.camera_target))
        for _ in range(5):
            env.step(np.zeros(env.action_space.shape, dtype=np.float32))
        image = capture_rgb(env)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(args.output)
        print(f"floor_world_translation={np.round(T[:3, 3], 6).tolist()}")
        print(args.output)
    finally:
        try:
            env.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
