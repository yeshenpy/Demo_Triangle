#!/usr/bin/env python3
"""Jimu four-wall entrypoint."""
from __future__ import annotations

import argparse
import copy
import json
import importlib
import importlib.util
import os
import random
import re
import sys
import threading
import time
import types
import imageio.v2 as imageio
from contextlib import contextmanager
from dataclasses import dataclass
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image
from transforms3d.euler import euler2mat, mat2euler


SCRIPT_DIR = Path(__file__).resolve().parent


def _preparse_lerobot_root() -> Path | None:
    argv = list(sys.argv[1:])
    for idx, item in enumerate(argv):
        if item == "--lerobot-root" and idx + 1 < len(argv):
            return Path(argv[idx + 1]).expanduser()
        if item.startswith("--lerobot-root="):
            return Path(item.split("=", 1)[1]).expanduser()
    env_root = os.environ.get("LEROBOT_ROOT")
    if env_root:
        return Path(env_root).expanduser()
    return None


def _find_lerobot_root() -> Path:
    explicit = _preparse_lerobot_root()
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    candidates.extend([SCRIPT_DIR, SCRIPT_DIR.parent, Path.cwd(), Path.cwd().parent])
    candidates.extend(SCRIPT_DIR.parents)
    candidates.extend(Path.cwd().parents)
    seen: set[Path] = set()
    for candidate in candidates:
        candidate = candidate.expanduser().resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if (candidate / "four_wall_task.py").exists():
            return candidate
        if (candidate / "pick_jiaobang").is_dir():
            return candidate
    checked = ", ".join(str(path) for path in list(seen)[:8])
    raise FileNotFoundError(
        "Cannot find Jimu four-wall source root. "
        "Pass --lerobot-root /path/to/Final_Lite "
        f"or set LEROBOT_ROOT. checked={checked}"
    )


REPO_ROOT = _find_lerobot_root()
RUNTIME_SOURCE_DIR = REPO_ROOT if (REPO_ROOT / "four_wall_task.py").exists() else REPO_ROOT / "pick_jiaobang"
if str(RUNTIME_SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(RUNTIME_SOURCE_DIR))

import jimu_structures  # noqa: E402
import build_order  # noqa: E402
import jimu_specs as object_specs  # noqa: E402
import jimu_place_rules as place_rules  # noqa: E402
import four_wall_curobo_runtime as direct  # noqa: E402
import fixed_scene_provider as direct_sam6d  # noqa: E402


JIMU_PROVIDER_OBJECT_NAME = "red_bricks_cube"
JIMU_FLOOR_ROLE = "floor"
CENTER_FLOOR_EXPANDED_ROOF_PRESET = "center_floor_expanded_roof"
CENTER_FLOOR_EXPANSION_CELLS = ((0, 0), (-1, 0), (0, 1), (1, 0), (0, -1))
CENTER_FLOOR_EXPANDED_ROOF_WALL_BOTTOM_CLEARANCE_M = 0.0065
JIMU_FIRST_LAYER_ROLES = ("right_wall", "back_wall", "left_wall", "front_wall")
JIMU_SECOND_LAYER_ROLES = ("right_second_wall", "back_second_wall", "left_second_wall", "front_second_wall")
JIMU_PICK_ROLES = (*JIMU_FIRST_LAYER_ROLES, *JIMU_SECOND_LAYER_ROLES)
JIMU_SCENE_ROLES = (JIMU_FLOOR_ROLE, *JIMU_PICK_ROLES)
LEGACY_JIMU_STRUCTURE_PRESETS = ("two_room_first_layer", "tower_two_layer", "two_room_two_layer", "tower_three_layer")
JIMU_STRUCTURE_PRESET_CHOICES = (
    "four_wall",
    CENTER_FLOOR_EXPANDED_ROOF_PRESET,
    *jimu_structures.STRUCTURE_PRESET_CHOICES,
    jimu_structures.CUSTOM_ROOM_GRID_PRESET,
    *LEGACY_JIMU_STRUCTURE_PRESETS,
)
PORTABLE_REPRO_DIR = Path(os.environ.get("JIMU_PORTABLE_REPRO_DIR", str(SCRIPT_DIR))).expanduser()
PORTABLE_DEFAULT_SCENE_JSON = SCRIPT_DIR / "jimu_9objects_default_sam6d.json"
PORTABLE_DEFAULT_METRIC_MESH_FILE = SCRIPT_DIR / "red_jimu_tile_74x74x6p5.glb"
PORTABLE_DEFAULT_TRIANGLE_MESH_FILE = SCRIPT_DIR / "red_triangle_74x135x6p5.glb"
PORTABLE_DEFAULT_MESH_FILE = SCRIPT_DIR / "red_jimu_cube.glb"
PORTABLE_LEROBOT_SIM2REAL_ROOT = REPO_ROOT / "lerobot-sim2real"
PORTABLE_CAMERA_EXTRINSIC = REPO_ROOT / "rm75_pick_place_app" / "assets" / "calibration" / "camera_extrinsic_opencv.npy"
PORTABLE_MANISKILL_ROOT = PORTABLE_REPRO_DIR / "maniskill_env" / "mani_skill"
PORTABLE_MANISKILL_ROBOTS_DIR = PORTABLE_MANISKILL_ROOT / "agents" / "robots"
PORTABLE_MANISKILL_DT_DIR = PORTABLE_MANISKILL_ROOT / "envs" / "tasks" / "digital_twins"
PORTABLE_MANISKILL_PICK_TASK = (
    PORTABLE_MANISKILL_DT_DIR / "so101_arm_with_two_cameras" / "pick_jiaobang.py"
)
PORTABLE_MANISKILL_RM75_URDF = (
    PORTABLE_MANISKILL_ROOT / "assets" / "robots" / "RM75_gripper" / "RM75-B" / "urdf" / "RM75-B.urdf"
)
PORTABLE_MANISKILL_RM75_PLANNING_URDF = PORTABLE_MANISKILL_RM75_URDF.with_name("RM75-B.planning.tiny.urdf")
PORTABLE_MANISKILL_RM75_SRDF = PORTABLE_MANISKILL_RM75_URDF.with_name("RM75-B.permissive.srdf")
DEFAULT_JIMU_MESH_EXTENTS_M = np.asarray([0.100058, 0.013194, 0.088722], dtype=np.float32)
DEFAULT_JIMU_TRIANGLE_EXTENTS_M = np.asarray([0.074, 0.0065, 0.135], dtype=np.float32)
DEFAULT_JIMU_CAD_TO_SIM_RPY_DEG = (90.0, 0.0, 0.0)
_JIMU_SECOND_LAYER_PARENT = {
    "right_second_wall": "right_wall",
    "back_second_wall": "back_wall",
    "left_second_wall": "left_wall",
    "front_second_wall": "front_wall",
}
_JIMU_RUNTIME_CONTEXT = threading.local()
_ORIGINAL_TARGETED_BUILD_PLACE_PLAN_VARIANTS = None
_ORIGINAL_BUILD_DIRECT_GRASP_CANDIDATES = None
_ORIGINAL_FAST_CHAIN_RANK_PAIRED_RELATION_CANDIDATES = None
_ORIGINAL_FAST_CHAIN_RELATION_MATCH_KEY = None
_ORIGINAL_EVALUATE_CUROBO_POSE_CANDIDATES_MULTI_START = None
_ORIGINAL_COPY_LAST_CANDIDATE_COUNTS_TO_PROFILE = None
_ORIGINAL_PROFILE_PLAN_TO_JOINT_STATE = None
_ORIGINAL_PROFILE_PLAN_GOALSET_TO_POSES = None
_ORIGINAL_PROFILE_PLAN_BATCH_START_GOAL_PAIRS = None
_ORIGINAL_ATTACH_TRANSPORT_PAYLOAD_TO_CUROBO = None
_ORIGINAL_PROFILE_STAGE = None
_ORIGINAL_EXECUTE_POSE_PATH_STAGE = None
_ORIGINAL_REALMAN_SET_GRIPPER = None
_ORIGINAL_SYNC_DEMO_GRIPPER_STATE = None
_ORIGINAL_SELECT_RANDOM_CYCLE_TARGET = None
_ORIGINAL_DERIVE_CYCLE_OBSTACLE_NAMES = None
_ORIGINAL_SINGLE_SCENE_ACTIVATE_OBJECT = None
_ORIGINAL_CACHE_SUCCESSFULLY_PLACED_OBJECT_WORLD_POSE = None
_ORIGINAL_RECORD_PLACED_POSE_PREDICTION_ERROR = None
_ORIGINAL_SETTLE_RELEASED_ACTIVE_OBJECT_FOR_SCENE_CACHE = None
_JIMU_LAST_SCENE_CAPTURE_CACHE: dict | None = None
_JIMU_SCALED_EXTENTS_CACHE: np.ndarray | None = None
_JIMU_TRIANGLE_SCALED_EXTENTS_CACHE: np.ndarray | None = None
_JIMU_ROLE_SCALED_EXTENTS_CACHE: dict[str, np.ndarray] = {}
JIMU_THIRD_LAYER_Z_GAP_SCALE = 0.70
_JIMU_WALL_BOTTOM_CLEARANCE_M = 0.003
_JIMU_WALL_SIDE_CLEARANCE_M = 0.0


@dataclass(frozen=True)
class JimuRoleSpec:
    name: str
    target_name: str
    local_pose: place_rules.LocalPoseSpec
    layer: int
    order: int = 0


@dataclass(frozen=True)
class JimuStructureSpec:
    name: str
    pick_roles: tuple[str, ...]
    scene_roles: tuple[str, ...]
    role_specs: dict[str, JimuRoleSpec]
    first_layer_roles: tuple[str, ...]


_ACTIVE_JIMU_STRUCTURE: JimuStructureSpec | None = None


def _split_names(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        raw_items = [value]
    else:
        raw_items = list(value)
    result: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        for part in str(item).replace(",", " ").split():
            name = direct.curobo_wrapper.normalize_object_name(part)
            if name is None or name in seen:
                continue
            seen.add(name)
            result.append(name)
    return result


def _argv_has_option(option_name: str) -> bool:
    prefix = f"{option_name}="
    return any(arg == option_name or str(arg).startswith(prefix) for arg in sys.argv[1:])


def _prepend_package_path(package: Any, path: Path) -> None:
    if not path.exists() or not hasattr(package, "__path__"):
        return
    path_str = str(path)
    existing = [str(item) for item in list(package.__path__)]
    existing = [item for item in existing if item != path_str]
    new_paths = [path_str, *existing]
    try:
        package.__path__[:] = new_paths
    except Exception:
        package.__path__ = new_paths


def install_portable_maniskill_env(enabled: bool = True) -> bool:
    if not enabled:
        return False
    if not PORTABLE_MANISKILL_PICK_TASK.exists():
        print(f"[jimu config] portable ManiSkill env not found: {PORTABLE_MANISKILL_PICK_TASK}")
        return False

    try:
        import gymnasium as gym
        import mani_skill.agents.robots as robots_pkg
        import mani_skill.envs.tasks.digital_twins as dt_pkg
    except Exception as exc:
        print(f"[jimu config] failed to import ManiSkill packages before portable env install: {exc}")
        return False

    _prepend_package_path(robots_pkg, PORTABLE_MANISKILL_ROBOTS_DIR)
    _prepend_package_path(dt_pkg, PORTABLE_MANISKILL_DT_DIR)

    for module_name in (
        "mani_skill.agents.robots.realman.realman_with_gripper",
        "mani_skill.agents.robots.realman",
    ):
        module = sys.modules.get(module_name)
        module_file = Path(str(getattr(module, "__file__", "") or "")).expanduser()
        if module is not None and PORTABLE_MANISKILL_ROOT not in module_file.parents:
            sys.modules.pop(module_name, None)
    if hasattr(robots_pkg, "realman"):
        try:
            delattr(robots_pkg, "realman")
        except Exception:
            pass

    importlib.import_module("mani_skill.agents.robots.realman")

    module_name = "jimu_portable_pick_jiaobang_env"
    sys.modules.pop(module_name, None)
    spec = importlib.util.spec_from_file_location(module_name, PORTABLE_MANISKILL_PICK_TASK)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load portable ManiSkill env spec: {PORTABLE_MANISKILL_PICK_TASK}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    if "Two_finger_PickJiaobang-v1" not in gym.envs.registry:
        raise RuntimeError("portable ManiSkill task did not register Two_finger_PickJiaobang-v1")
    print(f"[jimu config] portable ManiSkill task registered: {PORTABLE_MANISKILL_PICK_TASK}")
    if PORTABLE_MANISKILL_RM75_URDF.exists():
        print(f"[jimu config] portable RM75 asset: {PORTABLE_MANISKILL_RM75_URDF}")
    else:
        print("[jimu config] portable RM75 asset missing; falling back to ManiSkill ASSET_DIR")
    return True


def _default_pick_roles_for_layers(layers: str | None) -> list[str]:
    structure = get_active_jimu_structure()
    if structure.name != "four_wall":
        return list(structure.pick_roles)
    mode = str(layers or "two").strip().lower()
    if mode in {"1", "first", "first_layer", "one"}:
        return list(JIMU_FIRST_LAYER_ROLES)
    if mode in {"2", "two", "second", "two_layers", "full"}:
        return list(JIMU_PICK_ROLES)
    raise ValueError(f"invalid Jimu layer mode: {layers!r}")


def _default_scene_roles_for_layers(layers: str | None) -> list[str]:
    structure = get_active_jimu_structure()
    if structure.name != "four_wall":
        return list(structure.scene_roles)
    return [JIMU_FLOOR_ROLE, *_default_pick_roles_for_layers(layers)]


def _jimu_all_pick_roles() -> tuple[str, ...]:
    return tuple(get_active_jimu_structure().pick_roles)


def _jimu_all_scene_roles() -> tuple[str, ...]:
    return tuple(get_active_jimu_structure().scene_roles)


def _jimu_first_layer_roles() -> tuple[str, ...]:
    return tuple(get_active_jimu_structure().first_layer_roles)


def _jimu_triangle_role_name_for_second_layer(role: str | None) -> str | None:
    role_text = str(role or "")
    return {
        "front_second_wall": "red_triangle_front",
        "back_second_wall": "red_triangle_back",
        "left_second_wall": "red_triangle_left",
        "right_second_wall": "red_triangle_right",
    }.get(role_text)


def _jimu_is_triangle_second_layer_role(args: argparse.Namespace | None, role: str | None) -> bool:
    return (
        _jimu_triangle_role_name_for_second_layer(role) is not None
        and bool(getattr(args, "jimu_second_layer_triangle_profile", False) if args is not None else False)
    )


def _is_jimu_role_placed(scene_capture_cache: dict | None, role: str) -> bool:
    try:
        return bool(direct.targeted._is_cached_scene_object_placed(scene_capture_cache, role))
    except Exception:
        objects = scene_capture_cache.get("objects") if isinstance(scene_capture_cache, dict) else None
        entry = objects.get(role) if isinstance(objects, dict) else None
        return isinstance(entry, dict) and bool(entry.get("placed", False))


def _jimu_layer_filtered_target_pool(
    base_args: argparse.Namespace,
    pool: list[str],
    scene_capture_cache: dict | None,
) -> tuple[list[str], list[str]]:
    if not bool(getattr(base_args, "jimu_enforce_layer_order", True)):
        return pool, []
    normalized_pool = [
        direct.curobo_wrapper.normalize_object_name(item)
        for item in list(pool or [])
    ]
    normalized_pool = [item for item in normalized_pool if item is not None]
    pick_role_set = set(_jimu_all_pick_roles())
    first_layer_roles = _jimu_first_layer_roles()
    if not any(role in pick_role_set for role in normalized_pool):
        return pool, []

    pool_set = set(normalized_pool)
    pending_first_layer = [
        role
        for role in first_layer_roles
        if role in pool_set and not _is_jimu_role_placed(scene_capture_cache, role)
    ]
    if not pending_first_layer:
        return pool, []
    allowed = set(pending_first_layer)
    return [role for role in normalized_pool if role in allowed], pending_first_layer


def _jimu_role_dependency_map(
    structure: JimuStructureSpec,
    args: argparse.Namespace | None = None,
) -> dict[str, tuple[str, ...]]:
    return {node.role: node.dependencies for node in _jimu_build_order_nodes(structure, args)}


def _jimu_first_ready_ordered_target(
    structure: JimuStructureSpec,
    pool: list[str],
    scene_capture_cache: dict | None,
    args: argparse.Namespace | None = None,
    blocked_roles: set[str] | None = None,
) -> tuple[str | None, str | None]:
    pool_set = set(pool)
    blocked = set(blocked_roles or set())
    dependency_map = _jimu_role_dependency_map(structure, args)
    for role in structure.pick_roles:
        if role in blocked or role not in pool_set or _is_jimu_role_placed(scene_capture_cache, role):
            continue
        deps = dependency_map.get(role, ())
        missing = [
            dep
            for dep in deps
            if dep != JIMU_FLOOR_ROLE
            and dep in structure.role_specs
            and dep in pool_set
            and not _is_jimu_role_placed(scene_capture_cache, dep)
        ]
        if missing:
            return None, f"{role} is blocked by unplaced dependencies {missing}"
        return role, None
    return None, "no ordered Jimu target remains in the current layer"


def select_random_cycle_target_jimu_layered(
    base_args,
    cycle_object_sequence,
    scene_capture_cache,
    available_rule_names,
    failed_targets_this_cycle: set[str],
    deferred_failed_targets: set[str] | None,
    cycle_idx: int,
) -> tuple[str | None, list[str], list[str]]:
    original = _ORIGINAL_SELECT_RANDOM_CYCLE_TARGET
    if original is None:
        return None, [], []
    if not bool(getattr(base_args, "jimu_enforce_layer_order", True)):
        return original(
            base_args,
            cycle_object_sequence,
            scene_capture_cache,
            available_rule_names,
            failed_targets_this_cycle,
            deferred_failed_targets,
            cycle_idx,
        )
    pool = direct.targeted._random_target_pool_for_cycle(
        base_args,
        cycle_object_sequence,
        scene_capture_cache,
        available_rule_names,
        cycle_idx,
    )
    gated_pool, pending_first_layer = _jimu_layer_filtered_target_pool(base_args, pool, scene_capture_cache)
    if not pending_first_layer:
        return original(
            base_args,
            cycle_object_sequence,
            scene_capture_cache,
            available_rule_names,
            failed_targets_this_cycle,
            deferred_failed_targets,
            cycle_idx,
        )

    structure = get_active_jimu_structure()
    failed = set(failed_targets_this_cycle or set())
    deferred = set(deferred_failed_targets or set())
    ordered_target, block_reason = _jimu_first_ready_ordered_target(
        structure,
        gated_pool,
        scene_capture_cache,
        base_args,
        blocked_roles=failed,
    )
    if ordered_target is None:
        print(f"[jimu-order] no dependency-ready first-layer target: {block_reason}")
        return None, gated_pool, []

    if ordered_target in failed:
        print(
            "[jimu-order] ordered first-layer target is blocked by planning failure; "
            f"target={ordered_target}, pending_first_layer={pending_first_layer}, "
            f"failed_this_cycle={sorted(failed)}, deferred_failed={sorted(deferred)}"
        )
        return None, gated_pool, []

    selected = ordered_target
    candidates = [ordered_target]
    print(
        "[jimu-order] holding second layer until first layer is complete; using deterministic order: "
        f"pending_first_layer={pending_first_layer}, candidates={candidates}, selected={selected}"
    )
    return selected, gated_pool, candidates


def derive_cycle_obstacle_names_jimu_source_stack(
    base_args,
    cycle_idx: int,
    selected_name: str,
    cycle_object_sequence,
    cached_scene_names,
) -> list[str]:
    original = _ORIGINAL_DERIVE_CYCLE_OBSTACLE_NAMES
    if original is None:
        return []
    selected_name = direct.curobo_wrapper.normalize_object_name(selected_name)
    structure = get_active_jimu_structure()
    triangle_four_wall = structure.name == "four_wall" and bool(
        getattr(base_args, "jimu_second_layer_triangle_profile", False)
    )
    square_robust_four_wall = structure.name == "four_wall" and bool(
        getattr(base_args, "jimu_square_wall_xy_robust_v1", False)
    )
    if (structure.name == "four_wall" and not triangle_four_wall and not square_robust_four_wall) or not bool(
        getattr(base_args, "jimu_source_stack_mode", True)
    ):
        return original(base_args, cycle_idx, selected_name, cycle_object_sequence, cached_scene_names)

    tracked_scene_names = _split_names(getattr(base_args, "tracked_scene_object_names", []) or [])
    explicit_names = _split_names(getattr(base_args, "selected_obstacle_object_names", []) or [])
    current_rule_target_names = _split_names(direct.targeted.get_required_place_target_names([selected_name]))
    selected_layer = _jimu_structure_layer(selected_name)
    cached_objects = {}
    scene_capture_cache = getattr(base_args, "_jimu_scene_capture_cache", None)
    if not isinstance(scene_capture_cache, dict):
        scene_capture_cache = _JIMU_LAST_SCENE_CAPTURE_CACHE
    if isinstance(scene_capture_cache, dict):
        cached_objects = scene_capture_cache.get("objects") or {}
    placed_names: list[str] = []
    if isinstance(cached_objects, dict):
        selected_group = _jimu_structure_group_name(selected_name)
        required_set = set(current_rule_target_names)
        for raw_name, entry in cached_objects.items():
            name = direct.curobo_wrapper.normalize_object_name(raw_name)
            if name is None or name == selected_name or name not in structure.role_specs:
                continue
            if _jimu_structure_group_name(name) != selected_group:
                continue
            if selected_layer >= 3 and name not in required_set:
                continue
            if isinstance(entry, dict) and bool(entry.get("placed", False)):
                placed_names.append(name)
    return [
        name
        for name in direct.targeted._dedupe_names(
            explicit_names + tracked_scene_names + current_rule_target_names + placed_names
        )
        if direct.curobo_wrapper.normalize_object_name(name) != selected_name
    ]


def _is_complex_source_stack_mode(args: argparse.Namespace | None) -> bool:
    structure = get_active_jimu_structure()
    triangle_four_wall = structure.name == "four_wall" and bool(
        getattr(args, "jimu_second_layer_triangle_profile", False) if args is not None else False
    )
    square_robust_four_wall = structure.name == "four_wall" and bool(
        getattr(args, "jimu_square_wall_xy_robust_v1", False) if args is not None else False
    )
    return (structure.name != "four_wall" or triangle_four_wall or square_robust_four_wall) and bool(
        getattr(args, "jimu_source_stack_mode", True)
    )


def _jimu_structure_group_name(role: str | None) -> str:
    name = str(direct.curobo_wrapper.normalize_object_name(role) or role or "")
    if name in set(JIMU_FIRST_LAYER_ROLES) or name in set(JIMU_SECOND_LAYER_ROLES):
        return "four_wall"
    if "_wall_" in name:
        return name.split("_wall_", 1)[0]
    if "_floor_" in name:
        return name.split("_floor_", 1)[0]
    match = re.match(r"^(?P<group>.+)_l\d+_[^_]+$", name)
    if match:
        return str(match.group("group"))
    if name.startswith("tower_"):
        return "tower"
    return name


def _jimu_structure_layer(role: str | None) -> int:
    name = str(direct.curobo_wrapper.normalize_object_name(role) or role or "")
    match = re.search(r"_l(?P<layer>\d+)(?:_|$)", name)
    if match:
        return int(match.group("layer"))
    match = re.match(r"^.+_l(?P<layer>\d+)_[^_]+$", name)
    if not match:
        return 0
    return int(match.group("layer"))


def _jimu_scripted_sim_fallback_enabled(args: argparse.Namespace | None) -> bool:
    return (
        bool(getattr(args, "jimu_scripted_sim_fallback", False))
        and bool(getattr(args, "jimu_source_stack_mode", True))
        and get_active_jimu_structure().name != "four_wall"
        and not bool(getattr(args, "execute_real", False))
    )


def _jimu_step_env(demo, bridge_mod, args, *, repeats: int = 1) -> None:
    for _ in range(max(int(repeats), 1)):
        try:
            demo.env.step(np.asarray(demo.env.action_space.sample()) * 0.0)
        except Exception:
            pass
        if getattr(args, "render_mode", None) == "human":
            try:
                bridge_mod.render_preview(demo.env, repeats=1)
            except Exception:
                pass
        record_frame = getattr(direct.targeted.base, "record_sim_video_frame", None)
        if callable(record_frame):
            try:
                record_frame(demo, args, "jimu_step", force=False)
            except Exception:
                pass


def _jimu_set_active_actor_pose_from_matrix(demo, T_world_obj: np.ndarray) -> bool:
    actor = getattr(getattr(demo, "base_env", None), "obj", None)
    refill_args = getattr(demo, "_jimu_refill_args", None)
    current_name = direct.curobo_wrapper.normalize_object_name(getattr(refill_args, "object_name", None))
    if current_name is not None:
        registry_actor = (direct._single_scene_registry(demo).get(current_name) or {}).get("actor")
        if _jimu_args_uses_triangle_asset(refill_args) and registry_actor is not None:
            actor = registry_actor
    if actor is None:
        return False
    T_world_obj = np.asarray(T_world_obj, dtype=np.float32).reshape(4, 4)
    pos = T_world_obj[:3, 3].astype(np.float32)
    quat = direct.targeted.base.bridge_mod_mat2quat(T_world_obj[:3, :3]).astype(np.float32)
    actor.set_pose(direct.targeted.Pose.create_from_pq(p=pos, q=quat))
    try:
        direct._single_scene_zero_actor_velocity(actor)
    except Exception:
        pass
    demo._frozen_active_object_pose = (pos.copy(), quat.copy())
    return True


def _jimu_scripted_safe_travel_z(scene_capture_cache: dict | None, T_source: np.ndarray, T_target: np.ndarray) -> float:
    extents = _load_scaled_jimu_extents()
    object_clearance = float(max(extents[0], extents[2]) + 0.08)
    max_z = float(max(np.asarray(T_source, dtype=np.float32).reshape(4, 4)[2, 3], np.asarray(T_target, dtype=np.float32).reshape(4, 4)[2, 3]))
    if isinstance(scene_capture_cache, dict):
        objects = scene_capture_cache.get("objects")
        if isinstance(objects, dict):
            for entry in objects.values():
                if not isinstance(entry, dict) or not bool(entry.get("placed", False)):
                    continue
                value = entry.get("T_world_obj")
                if value is None:
                    continue
                try:
                    max_z = max(max_z, float(np.asarray(value, dtype=np.float32).reshape(4, 4)[2, 3]))
                except Exception:
                    continue
    return float(max(max_z + object_clearance, 0.32))


def _jimu_scripted_floor_pose_from_cache(scene_capture_cache: dict | None) -> np.ndarray | None:
    if not isinstance(scene_capture_cache, dict):
        return None
    objects = scene_capture_cache.get("objects")
    if not isinstance(objects, dict):
        return None
    floor_entry = objects.get(JIMU_FLOOR_ROLE)
    if isinstance(floor_entry, dict) and floor_entry.get("T_world_obj") is not None:
        try:
            return np.asarray(floor_entry["T_world_obj"], dtype=np.float32).reshape(4, 4).copy()
        except Exception:
            pass
    structure = get_active_jimu_structure()
    for placed_name, entry in objects.items():
        if not isinstance(entry, dict) or not bool(entry.get("placed", False)) or entry.get("T_world_obj") is None:
            continue
        spec = structure.role_specs.get(str(placed_name))
        if spec is None or int(spec.layer) != 1:
            continue
        try:
            T_world_wall = np.asarray(entry["T_world_obj"], dtype=np.float32).reshape(4, 4)
            T_floor_wall = _jimu_local_pose_matrix(spec.local_pose)
            return (T_world_wall @ np.linalg.inv(T_floor_wall).astype(np.float32)).astype(np.float32)
        except Exception:
            continue
    return None


def _jimu_scripted_target_pose(scene_capture_cache: dict | None, selected_name: str) -> np.ndarray | None:
    structure = get_active_jimu_structure()
    spec = structure.role_specs.get(selected_name)
    if spec is None or not isinstance(scene_capture_cache, dict):
        return None
    objects = scene_capture_cache.get("objects")
    if not isinstance(objects, dict):
        return None
    target_entry = objects.get(direct.curobo_wrapper.normalize_object_name(spec.target_name))
    if (
        (not isinstance(target_entry, dict) or target_entry.get("T_world_obj") is None)
        and spec.target_name == JIMU_FLOOR_ROLE
    ):
        T_world_floor = _jimu_scripted_floor_pose_from_cache(scene_capture_cache)
        if T_world_floor is not None:
            T_floor_obj = direct.targeted._local_pose_spec_to_matrix(spec.local_pose)
            return (T_world_floor @ T_floor_obj).astype(np.float32)
    if not isinstance(target_entry, dict) or target_entry.get("T_world_obj") is None:
        return None
    try:
        T_world_target = np.asarray(target_entry["T_world_obj"], dtype=np.float32).reshape(4, 4)
        if int(spec.layer) >= 2:
            T_world_obj = T_world_target.copy()
            T_world_obj[:3, 3] = (
                T_world_obj[:3, 3]
                + np.asarray([0.0, 0.0, float(spec.local_pose.position[2])], dtype=np.float32)
            ).astype(np.float32)
            return T_world_obj.astype(np.float32)
        T_target_obj = direct.targeted._local_pose_spec_to_matrix(spec.local_pose)
        return (T_world_target @ T_target_obj).astype(np.float32)
    except Exception as exc:
        print(f"[scripted-fallback] failed to compute target pose for {selected_name}: {type(exc).__name__}: {exc}")
        return None


def run_jimu_scripted_sim_fallback(
    demo,
    bridge_mod,
    base_args,
    cycle_args,
    scene_capture_cache: dict | None,
    selected_name: str,
    cycle_start_q,
) -> bool:
    selected_name = direct.curobo_wrapper.normalize_object_name(selected_name)
    if selected_name is None or not _jimu_scripted_sim_fallback_enabled(base_args):
        return False
    T_source = _jimu_source_stack_template_pose(demo, scene_capture_cache)
    T_target = _jimu_scripted_target_pose(scene_capture_cache, selected_name)
    if T_source is None or T_target is None:
        print(f"[scripted-fallback] unavailable for {selected_name}: source_pose={T_source is not None}, target_pose={T_target is not None}")
        return False
    mode = str(getattr(base_args, "sim_motion_mode", "teleport") or "teleport")
    print(
        f"[scripted-fallback] completing dry-run cycle for {selected_name}: "
        f"mode={mode}, target={np.round(T_target[:3, 3], 6).tolist()}"
    )
    try:
        direct.targeted.base.sync_demo_arm_qpos(demo, np.asarray(cycle_start_q, dtype=np.float32).reshape(-1)[:7])
    except Exception:
        pass
    if mode == "playback":
        steps = max(2, int(getattr(base_args, "jimu_scripted_sim_fallback_steps", 24) or 24))
        sleep_s = float(max(getattr(base_args, "sim_motion_playback_sleep", 0.0), 0.0))
        requested_lift = float(getattr(base_args, "jimu_scripted_sim_fallback_lift_m", 0.12) or 0.12)
        safe_z = max(
            _jimu_scripted_safe_travel_z(scene_capture_cache, T_source, T_target),
            float(T_source[2, 3] + requested_lift),
            float(T_target[2, 3] + requested_lift),
        )
        waypoints = [T_source.copy(), T_source.copy(), T_target.copy(), T_target.copy()]
        waypoints[1][2, 3] = safe_z
        waypoints[2][2, 3] = safe_z
        print(f"[scripted-fallback] safe travel z for {selected_name}: {safe_z:.4f}m")
        for start, end in zip(waypoints[:-1], waypoints[1:]):
            for alpha in np.linspace(0.0, 1.0, steps, dtype=np.float32):
                T = np.asarray(start, dtype=np.float32).reshape(4, 4).copy()
                T[:3, 3] = (1.0 - float(alpha)) * start[:3, 3] + float(alpha) * end[:3, 3]
                if not _jimu_set_active_actor_pose_from_matrix(demo, T):
                    return False
                _jimu_step_env(demo, bridge_mod, base_args, repeats=1)
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
    else:
        if not _jimu_set_active_actor_pose_from_matrix(demo, T_target):
            return False
        _jimu_step_env(demo, bridge_mod, base_args, repeats=3)
    if not _jimu_set_active_actor_pose_from_matrix(demo, T_target):
        return False
    demo._scene_cache_placed_object_world_pose = T_target.copy()
    demo._jimu_last_predicted_place_T_world_obj = T_target.copy()
    try:
        cycle_args._jimu_last_predicted_place_T_world_obj = T_target.copy()
    except Exception:
        pass
    objects = scene_capture_cache.setdefault("objects", {}) if isinstance(scene_capture_cache, dict) else {}
    old_entry = objects.get(selected_name, {}) if isinstance(objects.get(selected_name), dict) else {}
    objects[selected_name] = {
        "object_name": selected_name,
        "label": str(old_entry.get("label", getattr(cycle_args, "target_object_name", "") or selected_name)),
        "score": float(old_entry.get("score", 1.0)),
        "box": np.asarray(old_entry.get("box", np.zeros(4, dtype=np.float32)), dtype=np.float32).reshape(4),
        "T_cam_obj": np.asarray(old_entry.get("T_cam_obj", np.eye(4, dtype=np.float32)), dtype=np.float32).reshape(4, 4),
        "T_world_obj": T_target.copy(),
        "object_args": copy.copy(cycle_args),
        "placed": True,
    }
    return True


def run_jimu_scripted_sim_pre_cycle(
    demo,
    bridge_mod,
    base_args,
    cycle_args,
    scene_capture_cache: dict | None,
    selected_name: str,
    cycle_start_q,
) -> bool:
    selected_layer = _jimu_structure_layer(selected_name)
    min_layer = int(max(getattr(base_args, "jimu_scripted_sim_preempt_min_layer", 3), 1))
    preempt_after_cycle = int(getattr(base_args, "jimu_scripted_sim_preempt_after_cycle", 0) or 0)
    cycle_index = int(getattr(cycle_args, "_single_scene_cycle_idx", 0) or 0)
    if selected_layer < min_layer:
        return False
    if preempt_after_cycle > 0 and cycle_index <= preempt_after_cycle:
        return False
    if not _jimu_scripted_sim_fallback_enabled(base_args):
        return False
    print(
        f"[scripted-fallback] preempting CuRobo for {selected_name}: "
        f"layer={selected_layer}, min_layer={min_layer}, cycle={cycle_index}, after_cycle={preempt_after_cycle}"
    )
    return run_jimu_scripted_sim_fallback(
        demo,
        bridge_mod,
        base_args,
        cycle_args,
        scene_capture_cache,
        selected_name,
        cycle_start_q,
    )


def _jimu_source_stack_registry_entry(demo, object_name: str, object_args) -> dict:
    asset_file = str(Path(str(getattr(object_args, "sim_asset_file", None) or getattr(object_args, "mesh_file", ""))).expanduser())
    asset_scale = float(getattr(object_args, "sim_asset_scale", None) or getattr(object_args, "mesh_scale", 1.0) or 1.0)
    return {
        "object_name": object_name,
        "actor": getattr(getattr(demo, "base_env", None), "obj", None),
        "actor_name": f"scene_obstacle_{object_name}",
        "planner_actor_name": f"scene_obstacle_{object_name}",
        "object_args": object_args,
        "source_stack_active_actor": True,
        "asset_file": asset_file,
        "asset_scale": asset_scale,
    }


def _jimu_source_actor_asset_key(object_args) -> tuple[str, float]:
    asset_file = str(Path(str(getattr(object_args, "sim_asset_file", None) or getattr(object_args, "mesh_file", ""))).expanduser())
    asset_scale = float(getattr(object_args, "sim_asset_scale", None) or getattr(object_args, "mesh_scale", 1.0) or 1.0)
    return asset_file, asset_scale


def _jimu_actor_meta_matches_asset(meta: dict | None, object_args) -> bool:
    if not isinstance(meta, dict):
        return False
    desired_file, desired_scale = _jimu_source_actor_asset_key(object_args)
    current_file = str(Path(str(meta.get("asset_file", ""))).expanduser())
    try:
        current_scale = float(meta.get("asset_scale", 1.0))
    except Exception:
        current_scale = 1.0
    return current_file == desired_file and abs(current_scale - desired_scale) <= 1e-9


def _jimu_build_source_stack_actor(demo, object_name: str, object_args):
    env = getattr(demo, "env", None)
    if env is None:
        return None
    normalized = direct.curobo_wrapper.normalize_object_name(object_name) or str(object_name)
    asset_file, asset_scale = _jimu_source_actor_asset_key(object_args)
    actor_name = f"jimu_source_active_{normalized}"
    actor = direct.targeted.base.build_visual_obstacle_actor(
        env,
        asset_file,
        asset_scale,
        actor_name,
        box_size=None,
        body_type="kinematic",
    )
    T_refill = _jimu_refill_pose_from_args(object_args)
    if T_refill is not None:
        _jimu_set_actor_pose(actor, T_refill)
        direct._single_scene_zero_actor_velocity(actor)
    actors = list(getattr(env.unwrapped, "_scene_obstacle_actors", []) or [])
    actors = [item for item in actors if direct._single_scene_actor_name(item) != actor_name]
    actors.append(actor)
    env.unwrapped._scene_obstacle_actors = actors
    print(
        f"[jimu-source-stack] created source actor for {normalized}: "
        f"asset={Path(asset_file).name}, scale={asset_scale:.6f}"
    )
    return actor


def _jimu_source_stack_registry_entry_for_actor(demo, object_name: str, object_args, actor) -> dict:
    entry = _jimu_source_stack_registry_entry(demo, object_name, object_args)
    normalized = direct.curobo_wrapper.normalize_object_name(object_name) or str(object_name)
    actor_name = direct._single_scene_actor_name(actor) or f"jimu_source_active_{normalized}"
    entry["actor"] = actor
    entry["actor_name"] = actor_name
    entry["planner_actor_name"] = actor_name
    return entry


def _jimu_args_uses_triangle_asset(args: argparse.Namespace | None) -> bool:
    if args is None:
        return False
    object_name = direct.curobo_wrapper.normalize_object_name(getattr(args, "object_name", None))
    if object_name in set(JIMU_SECOND_LAYER_ROLES) and bool(getattr(args, "jimu_second_layer_triangle_profile", False)):
        return True
    spec = object_specs.get_object_spec(object_name)
    if spec is not None and "triangle" in str(spec.name).lower():
        return True
    asset_text = " ".join(
        Path(str(getattr(args, attr, "") or "")).name.lower()
        for attr in ("mesh_file", "sim_asset_file")
        if str(getattr(args, attr, "") or "")
    )
    return "triangle" in asset_text


def _jimu_asset_points_world_bounds(T_world_obj: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    asset_file = str(Path(str(getattr(args, "sim_asset_file", None) or getattr(args, "mesh_file", ""))).expanduser())
    asset_scale = float(getattr(args, "sim_asset_scale", None) or getattr(args, "mesh_scale", 1.0) or 1.0)
    points = direct.targeted.base.get_asset_local_points(asset_file, asset_scale)
    T = np.asarray(T_world_obj, dtype=np.float32).reshape(4, 4)
    world = (T[:3, :3] @ points.T).T + T[:3, 3]
    return np.min(world, axis=0), np.max(world, axis=0)


def _jimu_pose_with_bottom_on_table(T_world_obj: np.ndarray, args: argparse.Namespace, table_z: float = 0.0) -> np.ndarray:
    T = np.asarray(T_world_obj, dtype=np.float32).reshape(4, 4).copy()
    mins, _ = _jimu_asset_points_world_bounds(T, args)
    T[2, 3] += float(table_z) - float(mins[2])
    return T


def _jimu_refill_pose_from_args(args: argparse.Namespace) -> np.ndarray | None:
    if not bool(getattr(args, "jimu_refill_source_enabled", False)):
        return None
    is_triangle = _jimu_args_uses_triangle_asset(args)
    xy = getattr(args, "jimu_refill_slot_xy", [0.0, -0.15])
    if is_triangle:
        triangle_xy = getattr(args, "jimu_triangle_refill_slot_xy", None)
        if triangle_xy is not None:
            xy = triangle_xy
        else:
            xy = [float(xy[0]) + 0.10, float(xy[1])]
    x, y = float(xy[0]), float(xy[1])
    T = np.eye(4, dtype=np.float32)
    if is_triangle:
        T[:3, 0] = np.asarray([0.0, 1.0, 0.0], dtype=np.float32)
        T[:3, 1] = np.asarray([-1.0, 0.0, 0.0], dtype=np.float32)
        T[:3, 2] = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
    else:
        T[:3, 0] = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
        T[:3, 1] = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
        T[:3, 2] = np.asarray([0.0, 1.0, 0.0], dtype=np.float32)
    T[:3, 3] = np.asarray([x, y, 0.0], dtype=np.float32)
    return _jimu_pose_with_bottom_on_table(T, args)


def _jimu_set_actor_pose(actor, T_world_obj: np.ndarray) -> None:
    T = np.asarray(T_world_obj, dtype=np.float32).reshape(4, 4)
    pos = T[:3, 3].astype(np.float32)
    quat = direct.targeted.base.bridge_mod_mat2quat(T[:3, :3]).astype(np.float32)
    actor.set_pose(direct.targeted.Pose.create_from_pq(p=pos, q=quat))


def _jimu_set_real_piece_visual(actor) -> None:
    return None


def _jimu_spawn_refill_inventory_visuals(demo, args: argparse.Namespace) -> None:
    if bool(getattr(demo, "_jimu_refill_inventory_visuals_spawned", False)):
        return
    if not bool(getattr(args, "jimu_refill_source_enabled", False)):
        return
    env = getattr(demo, "env", None)
    if env is None:
        return
    count = int(max(getattr(args, "jimu_refill_inventory_count", 20), 0))
    if count <= 0:
        return
    origin = getattr(args, "jimu_refill_inventory_xy", [-0.60, 0.0])
    spacing = float(max(getattr(args, "jimu_refill_inventory_spacing", 0.018), 0.001))
    cols = int(max(getattr(args, "jimu_refill_inventory_cols", 5), 1))
    asset_file = str(Path(str(getattr(args, "sim_asset_file", None) or getattr(args, "mesh_file", ""))).expanduser())
    asset_scale = float(getattr(args, "sim_asset_scale", None) or getattr(args, "mesh_scale", 1.0) or 1.0)
    pose_args = args
    if bool(getattr(args, "jimu_second_layer_triangle_profile", False)):
        triangle_spec = object_specs.get_object_spec("red_triangle_front")
        if triangle_spec is not None:
            _, triangle_scale = object_specs.resolve_object_spec_scales(triangle_spec)
            asset_file = str(Path(triangle_spec.sim_asset_file or triangle_spec.mesh_file).expanduser())
            asset_scale = float(triangle_scale)
            pose_args = copy.copy(args)
            pose_args.mesh_file = asset_file
            pose_args.mesh_scale = asset_scale
            pose_args.sim_asset_file = asset_file
            pose_args.sim_asset_scale = asset_scale
    actors = list(getattr(env.unwrapped, "_jimu_refill_inventory_actors", []) or [])
    for idx in range(count):
        row = idx // cols
        col = idx % cols
        T = np.eye(4, dtype=np.float32)
        T[:3, 0] = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
        T[:3, 1] = np.asarray([0.0, 0.0, -1.0], dtype=np.float32)
        T[:3, 2] = np.asarray([0.0, 1.0, 0.0], dtype=np.float32)
        T[:3, 3] = np.asarray(
            [
                float(origin[0]) + (float(col) - 0.5 * float(cols - 1)) * spacing,
                float(origin[1]) + float(row) * spacing,
                0.0,
            ],
            dtype=np.float32,
        )
        T = _jimu_pose_with_bottom_on_table(T, pose_args)
        actor = direct.targeted.base.build_visual_obstacle_actor(
            env,
            asset_file,
            asset_scale,
            f"jimu_refill_inventory_{idx + 1:02d}",
            box_size=None,
        )
        _jimu_set_actor_pose(actor, T)
        actors.append(actor)
    env.unwrapped._jimu_refill_inventory_actors = actors
    demo._jimu_refill_inventory_visuals_spawned = True
    print(
        f"[jimu-refill] spawned inventory visuals: count={count}, "
        f"origin={[float(origin[0]), float(origin[1])]}, cols={cols}, spacing={spacing:.3f}, "
        f"asset={Path(asset_file).name}"
    )


def _jimu_consume_refill_inventory_visual(demo, args, role: str | None) -> None:
    if not _jimu_args_uses_triangle_asset(args):
        return
    env = getattr(demo, "env", None)
    if env is None:
        return
    actors = list(getattr(env.unwrapped, "_jimu_refill_inventory_actors", []) or [])
    consumed = set(getattr(env.unwrapped, "_jimu_refill_inventory_consumed", set()) or set())
    for idx, actor in enumerate(actors):
        if idx in consumed or actor is None:
            continue
        T = np.eye(4, dtype=np.float32)
        T[:3, 3] = np.asarray([2.5, 2.5, -1.0], dtype=np.float32)
        try:
            _jimu_set_actor_pose(actor, T)
            direct._single_scene_zero_actor_velocity(actor)
        except Exception:
            pass
        consumed.add(idx)
        env.unwrapped._jimu_refill_inventory_consumed = consumed
        print(f"[jimu-refill] consumed triangle inventory visual {idx + 1}/{len(actors)} for {role}")
        return


def _jimu_resolve_scene_capture_cache(demo, scene_capture_cache: dict | None) -> dict | None:
    if not isinstance(scene_capture_cache, dict):
        scene_capture_cache = getattr(demo, "scene_capture_cache_ref", None)
    if not isinstance(scene_capture_cache, dict):
        scene_capture_cache = _JIMU_LAST_SCENE_CAPTURE_CACHE
    return scene_capture_cache if isinstance(scene_capture_cache, dict) else None


def _jimu_source_stack_template_entry(demo, scene_capture_cache: dict | None) -> dict | None:
    scene_capture_cache = _jimu_resolve_scene_capture_cache(demo, scene_capture_cache)
    if not isinstance(scene_capture_cache, dict):
        return None
    objects = scene_capture_cache.get("objects")
    if not isinstance(objects, dict):
        return None
    for name in get_active_jimu_structure().scene_roles:
        entry = objects.get(name)
        if isinstance(entry, dict) and not bool(entry.get("placed", False)) and entry.get("T_world_obj") is not None:
            return entry
    return None


def _jimu_source_stack_template_pose(demo, scene_capture_cache: dict | None) -> np.ndarray | None:
    args = getattr(demo, "_jimu_refill_args", None)
    if isinstance(args, argparse.Namespace) and bool(getattr(args, "jimu_refill_source_enabled", False)):
        refill_T = _jimu_refill_pose_from_args(args)
        if refill_T is not None:
            demo._jimu_source_stack_T_world_obj = refill_T.copy()
            source_name = direct.curobo_wrapper.normalize_object_name(getattr(args, "object_name", None)) or "source"
            print(
                "[jimu-refill] using refill slot as source template: "
                f"source={source_name}, world translation={np.round(refill_T[:3, 3], 6).tolist()}"
            )
            return refill_T.copy()
    cached = getattr(demo, "_jimu_source_stack_T_world_obj", None)
    if cached is not None:
        try:
            return np.asarray(cached, dtype=np.float32).reshape(4, 4).copy()
        except Exception:
            pass
    template = _jimu_source_stack_template_entry(demo, scene_capture_cache)
    if template is not None and template.get("T_world_obj") is not None:
        try:
            T_world_obj = np.asarray(template["T_world_obj"], dtype=np.float32).reshape(4, 4).copy()
            demo._jimu_source_stack_T_world_obj = T_world_obj.copy()
            return T_world_obj
        except Exception:
            pass
    try:
        T_world_obj = direct.targeted.base.pose_to_matrix(*demo.get_obj_pose()).astype(np.float32)
        demo._jimu_source_stack_T_world_obj = T_world_obj.copy()
        print(
            "[jimu-source-stack] captured active actor pose as source template: "
            f"world translation={np.round(T_world_obj[:3, 3], 6).tolist()}"
        )
        return T_world_obj
    except Exception:
        return None


def _jimu_reset_active_source_actor_pose(demo, selected_name: str, scene_capture_cache: dict | None) -> bool:
    scene_capture_cache = _jimu_resolve_scene_capture_cache(demo, scene_capture_cache)
    T_world_obj = _jimu_source_stack_template_pose(demo, scene_capture_cache)
    if T_world_obj is None:
        print(f"[jimu-source-stack] warning: no source pose template available for {selected_name}")
        return False
    actor = getattr(getattr(demo, "base_env", None), "obj", None)
    refill_args = getattr(demo, "_jimu_refill_args", None)
    current_name = direct.curobo_wrapper.normalize_object_name(getattr(refill_args, "object_name", None))
    registry_actor = (direct._single_scene_registry(demo).get(current_name) or {}).get("actor") if current_name else None
    if _jimu_args_uses_triangle_asset(refill_args) and registry_actor is not None:
        actor = registry_actor
    if actor is None:
        return False
    try:
        _jimu_set_actor_pose(actor, T_world_obj)
        _jimu_set_real_piece_visual(actor)
        direct._single_scene_zero_actor_velocity(actor)
        pos = T_world_obj[:3, 3].astype(np.float32)
        quat = direct.targeted.base.bridge_mod_mat2quat(T_world_obj[:3, :3]).astype(np.float32)
        demo._frozen_active_object_pose = (pos.copy(), quat.copy())
        demo._freeze_active_object_before_grasp = bool(getattr(demo, "_freeze_active_object_before_grasp", True))
        objects = scene_capture_cache.setdefault("objects", {}) if isinstance(scene_capture_cache, dict) else {}
        entry = objects.setdefault(selected_name, {})
        if isinstance(entry, dict):
            entry["object_name"] = selected_name
            entry["T_world_obj"] = T_world_obj.copy()
            entry["placed"] = False
        demo._scene_cache_placed_object_world_pose = None
        demo._jimu_last_predicted_place_T_world_obj = None
        label = "[jimu-refill] refilled active source slot" if bool(getattr(getattr(demo, "_jimu_refill_args", None), "jimu_refill_source_enabled", False)) else "[jimu-source-stack] reset active source pose"
        print(f"{label} for {selected_name}: world translation={np.round(T_world_obj[:3, 3], 6).tolist()}")
        return True
    except Exception as exc:
        print(f"[jimu-source-stack] warning: failed to reset active source pose for {selected_name}: {exc}")
        return False


def _jimu_move_active_source_actor_to_template(demo, scene_capture_cache: dict | None, *, reason: str) -> bool:
    scene_capture_cache = _jimu_resolve_scene_capture_cache(demo, scene_capture_cache)
    T_world_obj = _jimu_source_stack_template_pose(demo, scene_capture_cache)
    if T_world_obj is None:
        return False
    actor = getattr(getattr(demo, "base_env", None), "obj", None)
    if actor is None:
        return False
    try:
        _jimu_set_actor_pose(actor, T_world_obj)
        _jimu_set_real_piece_visual(actor)
        direct._single_scene_zero_actor_velocity(actor)
        pos = T_world_obj[:3, 3].astype(np.float32)
        quat = direct.targeted.base.bridge_mod_mat2quat(T_world_obj[:3, :3]).astype(np.float32)
        demo._frozen_active_object_pose = (pos.copy(), quat.copy())
        demo._scene_cache_placed_object_world_pose = None
        demo._jimu_last_predicted_place_T_world_obj = None
        try:
            direct._single_scene_refresh_after_pose_change(demo)
        except Exception:
            pass
        print(
            f"[jimu-refill] moved active source actor away after {reason}: "
            f"world translation={np.round(T_world_obj[:3, 3], 6).tolist()}"
        )
        return True
    except Exception as exc:
        print(f"[jimu-refill] warning: failed to move active source actor after {reason}: {exc}")
        return False


def single_scene_activate_object_jimu_source_stack(
    demo,
    bridge_mod,
    base_args,
    cycle_args,
    selected_name: str,
    obstacle_names,
    scene_capture_cache,
) -> bool:
    original = _ORIGINAL_SINGLE_SCENE_ACTIVATE_OBJECT
    if original is None:
        return False
    _jimu_sync_placed_actor_poses_to_scene_cache(demo, scene_capture_cache)
    _jimu_materialize_prebuilt_first_layer_actors(demo, base_args, scene_capture_cache)
    selected_name = direct.curobo_wrapper.normalize_object_name(selected_name)
    if selected_name is not None and _is_complex_source_stack_mode(base_args):
        try:
            registry = direct._single_scene_registry(demo)
            meta = registry.get(selected_name)
            asset_mismatch = bool(_jimu_args_uses_triangle_asset(cycle_args) and not _jimu_actor_meta_matches_asset(meta, cycle_args))
            if meta is None or meta.get("actor") is None or asset_mismatch:
                actor = _jimu_build_source_stack_actor(demo, selected_name, cycle_args) if asset_mismatch else None
                if actor is None:
                    registry[selected_name] = _jimu_source_stack_registry_entry(demo, selected_name, cycle_args)
                else:
                    registry[selected_name] = _jimu_source_stack_registry_entry_for_actor(
                        demo,
                        selected_name,
                        cycle_args,
                        actor,
                    )
                demo._single_scene_object_registry = registry
                print(f"[jimu-source-stack] prepared source actor for {selected_name}")
        except Exception as exc:
            print(f"[jimu-source-stack] warning: failed to prepare source actor for {selected_name}: {exc}")
    activated = original(demo, bridge_mod, base_args, cycle_args, selected_name, obstacle_names, scene_capture_cache)
    if activated:
        demo._sim_motion_after_step_hook = _jimu_sim_motion_after_step_hook
        demo._sim_motion_final_state_check = _jimu_final_state_check
        _jimu_set_scene_gravity(demo, cycle_args)
        _jimu_spawn_goal_preview_visuals(demo, cycle_args, scene_capture_cache)
        install_video = getattr(direct.targeted.base, "install_sim_video_recording", None)
        if callable(install_video) and not _is_complex_source_stack_mode(base_args):
            try:
                install_video(demo, cycle_args, label=f"{selected_name or 'jimu'}_activated")
            except Exception:
                pass
    if activated and selected_name is not None and _is_complex_source_stack_mode(base_args):
        demo._jimu_refill_args = cycle_args
        _jimu_spawn_refill_inventory_visuals(demo, cycle_args)
        _jimu_reset_active_source_actor_pose(demo, selected_name, scene_capture_cache)
        try:
            direct.targeted.base.set_pregrasp_object_freeze(demo, True)
            direct.targeted.base.refresh_frozen_active_object_pose(demo)
        except Exception:
            pass
        _jimu_hide_release_visual_residue(demo, cycle_args, reason="after_source_reset_before_video", capture_frame=False)
        install_video = getattr(direct.targeted.base, "install_sim_video_recording", None)
        if callable(install_video):
            try:
                install_video(demo, cycle_args, label=f"{selected_name or 'jimu'}_activated")
            except Exception:
                pass
    return activated


def _jimu_find_existing_placed_copy_actor(demo, object_name: str):
    normalized = direct.curobo_wrapper.normalize_object_name(object_name) or str(object_name)
    actor_name = f"scene_obstacle_{normalized}"
    env_unwrapped = getattr(getattr(demo, "env", None), "unwrapped", None)
    actor_map = getattr(env_unwrapped, "_jimu_placed_piece_actor_map", {}) if env_unwrapped is not None else {}
    if isinstance(actor_map, dict):
        actor = actor_map.get(normalized)
        if actor is not None:
            return actor
    if env_unwrapped is not None:
        for actor in list(getattr(env_unwrapped, "_scene_obstacle_actors", []) or []):
            if direct._single_scene_actor_name(actor) == actor_name:
                return actor
    registry = direct._single_scene_registry(demo)
    meta = registry.get(normalized)
    actor = (meta or {}).get("actor") if isinstance(meta, dict) else None
    if actor is not None and direct._single_scene_actor_name(actor) == actor_name:
        return actor
    owners = [
        env_unwrapped,
        getattr(env_unwrapped, "scene", None) if env_unwrapped is not None else None,
        getattr(env_unwrapped, "_scene", None) if env_unwrapped is not None else None,
        getattr(getattr(demo, "base_env", None), "scene", None),
        getattr(getattr(demo, "env", None), "scene", None),
    ]
    for owner in owners:
        if owner is None:
            continue
        for attr_name in ("actors", "_actors"):
            actors = getattr(owner, attr_name, None)
            if actors is None:
                continue
            if isinstance(actors, dict):
                actor = actors.get(actor_name)
                if actor is not None:
                    return actor
                iterable = actors.values()
            else:
                iterable = actors
            try:
                for item in list(iterable):
                    actor = item[1] if isinstance(item, tuple) and len(item) >= 2 else item
                    if direct._single_scene_actor_name(actor) == actor_name:
                        return actor
            except Exception:
                continue
    return None


def _jimu_build_placed_copy_actor(demo, object_name: str, object_args, T_world_obj: np.ndarray):
    env = getattr(demo, "env", None)
    if env is None:
        return None
    normalized = direct.curobo_wrapper.normalize_object_name(object_name) or str(object_name)
    asset_file = str(Path(str(getattr(object_args, "sim_asset_file", None) or getattr(object_args, "mesh_file", ""))).expanduser())
    asset_scale = float(getattr(object_args, "sim_asset_scale", None) or getattr(object_args, "mesh_scale", 1.0) or 1.0)
    actor_name = f"scene_obstacle_{normalized}"
    body_type = str(getattr(object_args, "jimu_placed_piece_body_type", "kinematic") or "kinematic").strip().lower()
    if body_type not in {"dynamic", "kinematic", "static"}:
        print(f"[jimu-physics] unsupported placed piece body type {body_type!r}; using kinematic")
        body_type = "kinematic"
    actor = _jimu_find_existing_placed_copy_actor(demo, normalized)
    reused_actor = actor is not None
    collision_box_scale = float(np.clip(getattr(object_args, "jimu_placed_piece_collision_box_scale", 0.95), 0.90, 1.00))
    if actor is None:
        box_size = direct.targeted.base.get_asset_box_size(asset_file, asset_scale) * collision_box_scale
        actor = direct.targeted.base.build_visual_obstacle_actor(
            env,
            asset_file,
            asset_scale,
            actor_name,
            box_size=box_size,
            body_type=body_type,
        )
    pos = np.asarray(T_world_obj, dtype=np.float32).reshape(4, 4)[:3, 3].astype(np.float32)
    quat = direct.targeted.base.bridge_mod_mat2quat(np.asarray(T_world_obj, dtype=np.float32).reshape(4, 4)[:3, :3]).astype(np.float32)
    actor.set_pose(direct.targeted.Pose.create_from_pq(p=pos, q=quat))
    _jimu_set_real_piece_visual(actor)
    if body_type == "dynamic":
        for method_name, value in (
            ("set_linear_damping", float(getattr(object_args, "jimu_placed_piece_linear_damping", 8.0))),
            ("set_angular_damping", float(getattr(object_args, "jimu_placed_piece_angular_damping", 6.0))),
        ):
            method = getattr(actor, method_name, None)
            if callable(method):
                try:
                    method(float(max(value, 0.0)))
                except Exception:
                    pass
    try:
        direct._single_scene_zero_actor_velocity(actor)
    except Exception:
        pass
    actors = list(getattr(env.unwrapped, "_scene_obstacle_actors", []) or [])
    existing = [item for item in actors if direct._single_scene_actor_name(item) != actor_name]
    existing.append(actor)
    env.unwrapped._scene_obstacle_actors = existing
    actor_map = dict(getattr(env.unwrapped, "_jimu_placed_piece_actor_map", {}) or {})
    actor_map[normalized] = actor
    env.unwrapped._jimu_placed_piece_actor_map = actor_map
    target_map = dict(getattr(env.unwrapped, "_jimu_placed_piece_target_pose_map", {}) or {})
    target_map[normalized] = (
        np.asarray(T_world_obj, dtype=np.float32).reshape(4, 4).copy()
    )
    env.unwrapped._jimu_placed_piece_target_pose_map = target_map
    print(
        f"[jimu-physics] placed copy actor for {object_name}: "
        f"body_type={body_type}, collision_box_scale={collision_box_scale:.2f}, "
        f"actor={actor_name}, reused={bool(reused_actor)}"
    )
    return actor


def _jimu_materialize_prebuilt_first_layer_actors(demo, base_args, scene_capture_cache: dict | None) -> None:
    roles = _jimu_prebuilt_first_layer_roles(base_args)
    if not roles or demo is None or not isinstance(scene_capture_cache, dict):
        return
    _jimu_mark_first_layer_prebuilt_in_cache(base_args, scene_capture_cache, reason="materialize_actors")
    objects = scene_capture_cache.get("objects")
    if not isinstance(objects, dict):
        return
    registry = direct._single_scene_registry(demo)
    materialized: list[str] = []
    for role in roles:
        entry = objects.get(role)
        if not isinstance(entry, dict) or entry.get("T_world_obj") is None:
            continue
        try:
            T_world_obj = np.asarray(entry["T_world_obj"], dtype=np.float32).reshape(4, 4).copy()
            object_args = registry.get(role, {}).get("object_args") if isinstance(registry.get(role), dict) else None
            if object_args is None:
                object_args = _single_scene_get_object_args(base_args, role) or base_args
            actor = _jimu_build_placed_copy_actor(demo, role, object_args, T_world_obj)
            if actor is None:
                continue
            registry[role] = {
                "object_name": role,
                "actor": actor,
                "actor_name": f"scene_obstacle_{role}",
                "planner_actor_name": f"scene_obstacle_{role}",
                "object_args": object_args,
                "placed_copy_actor": True,
                "jimu_prebuilt_first_layer": True,
            }
            entry["placed"] = True
            materialized.append(role)
            _jimu_hide_goal_preview_role_if_complete(
                demo,
                base_args,
                role,
                T_world_obj,
                reason="prebuilt_first_layer",
                force=True,
            )
        except Exception as exc:
            print(f"[jimu-prebuilt] warning: failed to materialize {role}: {type(exc).__name__}: {exc}")
    demo._single_scene_object_registry = registry
    if materialized:
        print(f"[jimu-prebuilt] materialized first-layer placed actors: {materialized}")


def _jimu_pose_rotation_error_deg(T_a: np.ndarray, T_b: np.ndarray) -> float:
    R = np.asarray(T_a, dtype=np.float32).reshape(4, 4)[:3, :3] @ np.asarray(T_b, dtype=np.float32).reshape(4, 4)[:3, :3].T
    value = float(np.clip((float(np.trace(R)) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(value)))


def _jimu_check_placed_piece_stability(demo, args, *, label: str) -> bool:
    env = getattr(demo, "env", None)
    if env is None:
        return True
    actor_map = getattr(env.unwrapped, "_jimu_placed_piece_actor_map", {}) or {}
    target_map = getattr(env.unwrapped, "_jimu_placed_piece_target_pose_map", {}) or {}
    if not isinstance(actor_map, dict) or not actor_map:
        return True
    warn_m = float(max(getattr(args, "jimu_placed_piece_warn_drift_m", 0.0010), 0.0))
    max_m = float(max(getattr(args, "jimu_placed_piece_max_drift_m", 0.0030), 0.0))
    max_rot_deg = float(max(getattr(args, "jimu_placed_piece_max_rot_drift_deg", 3.0), 0.0))
    fail_on_drift = bool(getattr(args, "jimu_fail_on_placed_piece_drift", True))
    zero_velocity = bool(getattr(args, "jimu_stabilize_placed_piece_velocity", True))
    ok = True
    warned = set(getattr(demo, "_jimu_placed_piece_drift_warned", set()) or set())
    for role, actor in list(actor_map.items()):
        normalized = direct.curobo_wrapper.normalize_object_name(role) or str(role)
        target_T = target_map.get(normalized)
        if actor is None or target_T is None:
            continue
        T_world_obj = direct._single_scene_actor_pose_matrix(actor)
        if T_world_obj is None:
            continue
        target_T = np.asarray(target_T, dtype=np.float32).reshape(4, 4)
        drift_m = float(np.linalg.norm(T_world_obj[:3, 3] - target_T[:3, 3]))
        rot_deg = _jimu_pose_rotation_error_deg(T_world_obj, target_T)
        if zero_velocity:
            _jimu_zero_actor_velocity(actor)
        key = (normalized, str(label))
        if (drift_m > warn_m or rot_deg > max(1.0, 0.5 * max_rot_deg)) and key not in warned:
            warned.add(key)
            print(
                f"[jimu-collision] placed piece drift while {label}: role={normalized}, "
                f"pos_drift={drift_m * 1000.0:.2f}mm, rot_drift={rot_deg:.2f}deg"
            )
        if drift_m > max_m or rot_deg > max_rot_deg:
            ok = False
            demo._jimu_placed_piece_drift_violation = {
                "role": normalized,
                "label": str(label),
                "pos_drift_m": float(drift_m),
                "rot_drift_deg": float(rot_deg),
            }
            print(
                f"[jimu-collision] placed piece drift violation: role={normalized}, label={label}, "
                f"pos_drift={drift_m * 1000.0:.2f}mm > {max_m * 1000.0:.2f}mm or "
                f"rot_drift={rot_deg:.2f}deg > {max_rot_deg:.2f}deg"
            )
    demo._jimu_placed_piece_drift_warned = warned
    if not ok and fail_on_drift:
        raise RuntimeError(f"Jimu placed piece drift exceeded tolerance during {label}")
    return ok


def _jimu_sim_motion_after_step_hook(demo, args, label: str) -> None:
    _jimu_check_placed_piece_stability(demo, args, label=label)
    _jimu_check_placed_piece_robot_contacts(demo, args, label=label)
    _jimu_check_robot_table_clearance(demo, args, label=label)
    _jimu_check_held_piece_placed_piece_overlap(demo, args, label=label)


def _jimu_get_scene_contacts(demo) -> list:
    env = getattr(demo, "env", None)
    base_env = getattr(env, "unwrapped", env)
    scene = getattr(base_env, "scene", None)
    if scene is None:
        return []
    for fn_name in ("get_contacts", "get_contacts_with_impulse"):
        fn = getattr(scene, fn_name, None)
        if callable(fn):
            try:
                return list(fn())
            except Exception:
                pass
    return []


def _jimu_contact_pair(contact) -> tuple[object | None, object | None]:
    actor0 = getattr(contact, "actor0", None)
    actor1 = getattr(contact, "actor1", None)
    if actor0 is None:
        actor0 = getattr(contact, "body0", None)
    if actor1 is None:
        actor1 = getattr(contact, "body1", None)
    return actor0, actor1


def _jimu_same_entity(a, b) -> bool:
    if a is None or b is None:
        return False
    if a is b:
        return True
    try:
        if hasattr(a, "entity") and a.entity is b:
            return True
        if hasattr(b, "entity") and b.entity is a:
            return True
        if hasattr(a, "entity") and hasattr(b, "entity") and a.entity is b.entity:
            return True
    except Exception:
        pass
    return False


def _jimu_entity_name(entity) -> str:
    for candidate in (entity, getattr(entity, "entity", None)):
        if candidate is None:
            continue
        try:
            name = str(getattr(candidate, "name", "") or "")
        except Exception:
            name = ""
        if name:
            return name
    return type(entity).__name__ if entity is not None else "None"


def _jimu_contact_total_impulse(contact) -> float:
    points = getattr(contact, "points", None)
    if points is None:
        points = getattr(contact, "contacts", None)
    total = 0.0
    for point in list(points or []):
        impulse = getattr(point, "impulse", None)
        if impulse is None:
            continue
        try:
            total += float(np.linalg.norm(np.asarray(impulse, dtype=np.float32).reshape(-1)[:3]))
        except Exception:
            pass
    return total


def _jimu_check_placed_piece_robot_contacts(demo, args, *, label: str) -> bool:
    if not bool(getattr(args, "jimu_fail_on_placed_piece_robot_contact", True)):
        return True
    env = getattr(demo, "env", None)
    if env is None:
        return True
    actor_map = getattr(env.unwrapped, "_jimu_placed_piece_actor_map", {}) or {}
    if not isinstance(actor_map, dict) or not actor_map:
        return True
    try:
        robot_links = list(demo.robot.get_links())
    except Exception:
        robot_links = []
    if not robot_links:
        return True
    contacts = _jimu_get_scene_contacts(demo)
    if not contacts:
        return True
    placed_items = [
        (direct.curobo_wrapper.normalize_object_name(role) or str(role), actor)
        for role, actor in actor_map.items()
        if actor is not None
    ]
    warned = set(getattr(demo, "_jimu_placed_piece_robot_contact_warned", set()) or set())
    for contact in contacts:
        actor0, actor1 = _jimu_contact_pair(contact)
        for role, placed_actor in placed_items:
            actor0_is_placed = _jimu_same_entity(actor0, placed_actor)
            actor1_is_placed = _jimu_same_entity(actor1, placed_actor)
            if not (actor0_is_placed or actor1_is_placed):
                continue
            other = actor1 if actor0_is_placed else actor0
            robot_link = next((link for link in robot_links if _jimu_same_entity(other, link)), None)
            if robot_link is None:
                continue
            key = (role, _jimu_entity_name(robot_link), str(label))
            if key not in warned:
                warned.add(key)
                print(
                    f"[jimu-collision] robot contact with placed piece while {label}: "
                    f"role={role}, robot_link={_jimu_entity_name(robot_link)}, "
                    f"impulse={_jimu_contact_total_impulse(contact):.6g}"
                )
            demo._jimu_placed_piece_robot_contact_warned = warned
            raise RuntimeError(f"Jimu robot contacted placed piece during {label}")
    demo._jimu_placed_piece_robot_contact_warned = warned
    return True


def _jimu_active_object_actor(demo):
    return getattr(getattr(demo, "base_env", None), "obj", None)


def _jimu_check_robot_table_clearance(demo, args, *, label: str) -> bool:
    if not bool(getattr(args, "jimu_fail_on_robot_table_collision", True)):
        return True
    specs = getattr(demo, "_jimu_robot_table_collision_sphere_specs", None)
    if specs is None:
        try:
            specs = direct.targeted.base._get_robot_collision_sphere_specs_from_cfg(args)
        except Exception:
            specs = []
        demo._jimu_robot_table_collision_sphere_specs = specs
    if not specs:
        return True
    try:
        link_map = direct.targeted.base._get_demo_robot_links_map(demo)
    except Exception:
        link_map = {}
    if not isinstance(link_map, dict) or not link_map:
        return True
    table_z = float(getattr(args, "jimu_robot_table_collision_z_m", 0.0))
    clearance = float(max(getattr(args, "jimu_robot_table_collision_clearance_m", 0.00025), 0.0))
    violations: list[tuple[str, float, float]] = []
    for spec in list(specs):
        link_name = str(spec.get("link_name", "") or "")
        link = link_map.get(link_name)
        if link is None:
            continue
        link_pose = getattr(link, "pose", None)
        if link_pose is None:
            continue
        try:
            link_p = np.asarray(link_pose.p, dtype=np.float32).reshape(-1)[:3]
            link_q = np.asarray(link_pose.q, dtype=np.float32).reshape(-1)[:4]
            center_local = np.asarray(spec["center"], dtype=np.float32).reshape(3)
            center_world = link_p + direct.targeted.base.quat2mat(link_q).astype(np.float32) @ center_local
            radius = float(spec.get("radius", 0.0) or 0.0)
        except Exception:
            continue
        bottom_z = float(center_world[2]) - radius
        limit_z = table_z + clearance
        if bottom_z < limit_z:
            violations.append((link_name, bottom_z, limit_z - bottom_z))
    if not violations:
        return True
    violations.sort(key=lambda item: item[1])
    payload = {
        "label": str(label or ""),
        "table_z_m": table_z,
        "clearance_m": clearance,
        "violations": [
            {"link": link_name, "bottom_z_m": bottom_z, "penetration_m": penetration_m}
            for link_name, bottom_z, penetration_m in violations[:10]
        ],
    }
    demo._jimu_robot_table_collision_violation = payload
    print(
        f"[jimu-collision] robot/table collision while {label}: "
        + ", ".join(
            f"{link_name} bottom_z={bottom_z:.4f}m penetration={penetration_m * 1000.0:.2f}mm"
            for link_name, bottom_z, penetration_m in violations[:5]
        )
    )
    raise RuntimeError(f"Jimu robot collided with table during {label}")


def _jimu_check_held_piece_placed_piece_overlap(demo, args, *, label: str) -> bool:
    if not bool(getattr(args, "jimu_fail_on_held_piece_placed_piece_overlap", True)):
        return True
    label_text = str(label or "")
    if (
        not bool(getattr(args, "jimu_check_held_piece_overlap_during_release", True))
        and ("hover_to_release" in label_text or "release_hold" in label_text)
    ):
        return True
    env = getattr(demo, "env", None)
    if env is None:
        return True
    active_actor = _jimu_active_object_actor(demo)
    if active_actor is None:
        return True
    actor_map = getattr(env.unwrapped, "_jimu_placed_piece_actor_map", {}) or {}
    if not isinstance(actor_map, dict) or not actor_map:
        return True
    T_active = direct._single_scene_actor_pose_matrix(active_actor)
    if T_active is None:
        return True
    tol_m = float(max(getattr(args, "jimu_held_piece_overlap_penetration_tol_m", 0.00025), 0.0))
    active_role = direct.curobo_wrapper.normalize_object_name(getattr(args, "object_name", None))
    allow_floor_front_face_held_floor_contact = (
        bool(_jimu_floor_front_face_flat_place_enabled(args))
        and bool(direct._is_jimu_floor_source_name(active_role))
        and "front_face_flat_direct" in label_text
    )
    active_aabb_min, active_aabb_max = _jimu_role_geometry_world_aabb(args, active_role, T_active)
    violations: list[tuple[str, float]] = []
    for role, placed_actor in list(actor_map.items()):
        if placed_actor is None or _jimu_same_entity(active_actor, placed_actor):
            continue
        normalized = direct.curobo_wrapper.normalize_object_name(role) or str(role)
        T_placed = direct._single_scene_actor_pose_matrix(placed_actor)
        if T_placed is None:
            continue
        placed_aabb_min, placed_aabb_max = _jimu_role_geometry_world_aabb(args, normalized, T_placed)
        if not _jimu_aabb_may_overlap(
            active_aabb_min,
            active_aabb_max,
            placed_aabb_min,
            placed_aabb_max,
            padding=tol_m,
        ):
            continue
        overlaps, penetration_m = _jimu_role_geometry_penetration_m(
            args,
            active_role,
            T_active,
            normalized,
            T_placed,
        )
        if overlaps and penetration_m > tol_m:
            if allow_floor_front_face_held_floor_contact and direct._is_jimu_floor_source_name(normalized):
                tolerated = list(getattr(demo, "_jimu_floor_front_face_tolerated_held_floor_contacts", []) or [])
                if len(tolerated) < 16:
                    tolerated.append(
                        {
                            "active_role": active_role,
                            "placed_role": normalized,
                            "label": label_text,
                            "penetration_m": float(penetration_m),
                        }
                    )
                    demo._jimu_floor_front_face_tolerated_held_floor_contacts = tolerated
                continue
            violations.append((normalized, float(penetration_m)))
    if not violations:
        return True
    violations.sort(key=lambda item: item[1], reverse=True)
    active_name = _jimu_entity_name(active_actor)
    payload = {
        "active_actor": active_name,
        "label": label_text,
        "violations": [
            {"role": role, "penetration_m": penetration_m}
            for role, penetration_m in violations[:10]
        ],
    }
    demo._jimu_held_piece_overlap_violation = payload
    print(
        f"[jimu-collision] held piece overlap while {label_text}: "
        f"active_actor={active_name}, "
        + ", ".join(
            f"{role} penetration={penetration_m * 1000.0:.2f}mm"
            for role, penetration_m in violations[:5]
        )
    )
    raise RuntimeError(f"Jimu held piece overlapped placed piece during {label_text}")


def _jimu_planner_fk_world_tcp_matrix(demo, q) -> np.ndarray | None:
    planner = getattr(demo, "planner", None)
    if planner is None or getattr(planner, "motion_gen", None) is None:
        return None
    try:
        q_np = np.asarray(q, dtype=np.float32).reshape(-1)[:7]
        joint_state = planner._make_start_state(q_np)
        kin_state = planner.motion_gen.compute_kinematics(joint_state)
        ee_p = planner._to_numpy(kin_state.ee_pose.position).reshape(-1, 3)[0].astype(np.float32)
        ee_q = planner._to_numpy(kin_state.ee_pose.quaternion).reshape(-1, 4)[0].astype(np.float32)
        ee_R = planner._quat_wxyz_to_rotmat(ee_q).astype(np.float32)
        T_base_tcp = np.eye(4, dtype=np.float32)
        T_base_tcp[:3, :3] = ee_R
        T_base_tcp[:3, 3] = ee_p
        return (direct._get_robot_base_world_transform(demo).astype(np.float32) @ T_base_tcp).astype(np.float32)
    except Exception:
        return None


def _jimu_fast_validate_held_piece_geometry_path_fk(
    demo,
    args,
    start_q,
    q_values: list[np.ndarray],
    *,
    label: str,
    max_delta: float,
    T_tcp_obj_override=None,
) -> bool | None:
    if not bool(getattr(args, "jimu_fast_held_geometry_fk_validate", False)):
        return None
    active_role = direct.curobo_wrapper.normalize_object_name(getattr(args, "object_name", None))
    if not active_role:
        return None
    active_actor = _jimu_active_object_actor(demo)
    actor_map = getattr(getattr(demo, "env", None).unwrapped, "_jimu_placed_piece_actor_map", {}) if getattr(demo, "env", None) is not None else {}
    if active_actor is None or not isinstance(actor_map, dict) or not actor_map:
        return True
    T_tcp_obj = T_tcp_obj_override
    if T_tcp_obj is None:
        T_tcp_obj = getattr(demo, "_transport_attached_T_tcp_obj", None)
    if T_tcp_obj is None:
        return None
    try:
        T_tcp_obj = np.asarray(T_tcp_obj, dtype=np.float32).reshape(4, 4)
    except Exception:
        return None

    q_start = np.asarray(start_q, dtype=np.float32).reshape(-1)[:7]
    T_world_tcp_start = _jimu_planner_fk_world_tcp_matrix(demo, q_start)
    T_active_actual = direct._single_scene_actor_pose_matrix(active_actor)
    if T_world_tcp_start is None or T_active_actual is None:
        return None
    T_active_pred = (T_world_tcp_start @ T_tcp_obj).astype(np.float32)
    pos_delta = float(np.linalg.norm(T_active_pred[:3, 3] - T_active_actual[:3, 3]))
    rot_delta = float(direct._rotation_delta_deg_from_matrices(T_active_pred[:3, :3], T_active_actual[:3, :3]))
    max_pos_delta = float(max(getattr(args, "jimu_fast_held_geometry_fk_max_start_pos_delta_m", 0.010), 0.0))
    max_rot_delta = float(max(getattr(args, "jimu_fast_held_geometry_fk_max_start_rot_delta_deg", 8.0), 0.0))
    if pos_delta > max_pos_delta or rot_delta > max_rot_delta:
        return None

    placed_poses: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for role, placed_actor in list(actor_map.items()):
        if placed_actor is None or _jimu_same_entity(active_actor, placed_actor):
            continue
        normalized = direct.curobo_wrapper.normalize_object_name(role) or str(role)
        T_placed = direct._single_scene_actor_pose_matrix(placed_actor)
        if T_placed is not None:
            T_placed = np.asarray(T_placed, dtype=np.float32).reshape(4, 4)
            placed_aabb_min, placed_aabb_max = _jimu_role_geometry_world_aabb(args, normalized, T_placed)
            placed_poses.append((normalized, T_placed, placed_aabb_min, placed_aabb_max))
    if not placed_poses:
        return True

    dense_iter = getattr(direct.targeted.base, "_iter_dense_joint_targets", None)
    if callable(dense_iter):
        path_iter = dense_iter(q_start, q_values, float(max(max_delta, 1e-4)))
    else:
        path_iter = q_values
    tol_m = float(max(getattr(args, "jimu_held_piece_overlap_penetration_tol_m", 0.00025), 0.0))
    checked = 0
    for step_idx, q in enumerate(path_iter):
        T_world_tcp = _jimu_planner_fk_world_tcp_matrix(demo, q)
        if T_world_tcp is None:
            return None
        T_active = (T_world_tcp @ T_tcp_obj).astype(np.float32)
        active_aabb_min, active_aabb_max = _jimu_role_geometry_world_aabb(args, active_role, T_active)
        checked += 1
        for placed_role, T_placed, placed_aabb_min, placed_aabb_max in placed_poses:
            if not _jimu_aabb_may_overlap(
                active_aabb_min,
                active_aabb_max,
                placed_aabb_min,
                placed_aabb_max,
                padding=tol_m,
            ):
                continue
            overlaps, penetration_m = _jimu_role_geometry_penetration_m(
                args,
                active_role,
                T_active,
                placed_role,
                T_placed,
            )
            if overlaps and penetration_m > tol_m:
                print(
                    f"[jimu-collision] rejected candidate path by FK held-piece geometry sweep: "
                    f"label={label}, step={step_idx}, {placed_role} penetration={penetration_m * 1000.0:.2f}mm"
                )
                return False
    print(
        f"[jimu-collision] FK held-piece geometry sweep clear: "
        f"label={label}, samples={checked}, start_delta={pos_delta * 1000.0:.2f}mm/{rot_delta:.2f}deg"
    )
    return True


def validate_jimu_held_piece_geometry_path(
    demo,
    args,
    start_q,
    q_path,
    *,
    label: str,
    max_delta: float = 0.01,
    T_tcp_obj_override=None,
) -> bool:
    if not bool(getattr(args, "jimu_fail_on_held_piece_placed_piece_overlap", True)):
        return True
    q_values = [np.asarray(q, dtype=np.float32).reshape(-1)[:7] for q in list(q_path or [])]
    if not q_values:
        return True
    fast_result = _jimu_fast_validate_held_piece_geometry_path_fk(
        demo,
        args,
        start_q,
        q_values,
        label=label,
        max_delta=max_delta,
        T_tcp_obj_override=T_tcp_obj_override,
    )
    if fast_result is not None:
        return bool(fast_result)
    q_start = np.asarray(start_q, dtype=np.float32).reshape(-1)[:7]
    active_actor = _jimu_active_object_actor(demo)
    T_active_restore = direct._single_scene_actor_pose_matrix(active_actor) if active_actor is not None else None
    try:
        q_restore = np.asarray(demo.current_arm_qpos(), dtype=np.float32).reshape(-1)[:7]
    except Exception:
        q_restore = q_start.copy()
    frozen_restore = getattr(demo, "_frozen_active_object_pose", None)
    freeze_restore = getattr(demo, "_freeze_active_object_before_grasp", None)
    try:
        dense_iter = getattr(direct.targeted.base, "_iter_dense_joint_targets", None)
        if callable(dense_iter):
            path_iter = dense_iter(q_start, q_values, float(max(max_delta, 1e-4)))
        else:
            path_iter = q_values
        for step_idx, q in enumerate(path_iter):
            q = np.asarray(q, dtype=np.float32).reshape(-1)[:7]
            direct.targeted.base.sync_demo_arm_qpos(demo, q)
            update_attached = getattr(direct.targeted.base, "update_attached_payload_pose", None)
            if callable(update_attached):
                update_attached(demo, active=True)
            _jimu_check_held_piece_placed_piece_overlap(
                demo,
                args,
                label=f"{label}_geometry_path_step_{step_idx}",
            )
        return True
    except RuntimeError as exc:
        if "Jimu held piece overlapped placed piece" not in str(exc):
            raise
        print(f"[jimu-collision] rejected candidate path by held-piece geometry sweep: label={label}, error={exc}")
        return False
    finally:
        try:
            direct.targeted.base.sync_demo_arm_qpos(demo, q_restore)
        except Exception:
            pass
        if active_actor is not None and T_active_restore is not None:
            try:
                _jimu_set_actor_pose(active_actor, T_active_restore)
                direct._single_scene_zero_actor_velocity(active_actor)
            except Exception:
                pass
        try:
            if freeze_restore is None:
                if hasattr(demo, "_freeze_active_object_before_grasp"):
                    delattr(demo, "_freeze_active_object_before_grasp")
            else:
                demo._freeze_active_object_before_grasp = freeze_restore
            if frozen_restore is None:
                if hasattr(demo, "_frozen_active_object_pose"):
                    delattr(demo, "_frozen_active_object_pose")
            else:
                demo._frozen_active_object_pose = frozen_restore
        except Exception:
            pass


def _jimu_completed_pose_map_from_cache(scene_capture_cache: dict | None) -> dict[str, np.ndarray]:
    if not isinstance(scene_capture_cache, dict):
        return {}
    objects = scene_capture_cache.get("objects")
    if not isinstance(objects, dict):
        return {}
    pose_map: dict[str, np.ndarray] = {}
    for role in get_active_jimu_structure().scene_roles:
        normalized = direct.curobo_wrapper.normalize_object_name(role) or str(role)
        entry = objects.get(normalized)
        if not isinstance(entry, dict) or entry.get("T_world_obj") is None:
            continue
        if normalized != JIMU_FLOOR_ROLE and not bool(entry.get("placed", False)):
            continue
        try:
            pose_map[normalized] = np.asarray(entry["T_world_obj"], dtype=np.float32).reshape(4, 4).copy()
        except Exception:
            continue
    return pose_map


def _jimu_obb_penetration_m(T_a: np.ndarray, T_b: np.ndarray, half_extents: np.ndarray) -> tuple[bool, float]:
    T_a = np.asarray(T_a, dtype=np.float32).reshape(4, 4)
    T_b = np.asarray(T_b, dtype=np.float32).reshape(4, 4)
    half = np.asarray(half_extents, dtype=np.float32).reshape(3)
    center_delta = T_b[:3, 3] - T_a[:3, 3]
    axes = []
    for idx in range(3):
        axes.append(T_a[:3, idx])
        axes.append(T_b[:3, idx])
    for i in range(3):
        for j in range(3):
            axis = np.cross(T_a[:3, i], T_b[:3, j])
            if float(np.linalg.norm(axis)) > 1e-7:
                axes.append(axis)
    min_overlap = float("inf")
    for axis in axes:
        axis = np.asarray(axis, dtype=np.float32).reshape(3)
        norm = float(np.linalg.norm(axis))
        if norm <= 1e-8:
            continue
        unit = axis / norm
        dist = abs(float(np.dot(center_delta, unit)))
        ra = sum(float(half[i]) * abs(float(np.dot(T_a[:3, i], unit))) for i in range(3))
        rb = sum(float(half[i]) * abs(float(np.dot(T_b[:3, i], unit))) for i in range(3))
        overlap = float(ra + rb - dist)
        if overlap <= 0.0:
            return False, overlap
        min_overlap = min(min_overlap, overlap)
    if not np.isfinite(min_overlap):
        return False, 0.0
    return True, float(min_overlap)


def _jimu_box_local_vertices(half_extents: np.ndarray) -> np.ndarray:
    hx, hy, hz = [float(v) for v in np.asarray(half_extents, dtype=np.float32).reshape(3).tolist()]
    return np.asarray(
        [[sx * hx, sy * hy, sz * hz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
        dtype=np.float32,
    )


def _jimu_triangle_prism_local_vertices(half_extents: np.ndarray) -> np.ndarray:
    hx, hy, hz = [float(v) for v in np.asarray(half_extents, dtype=np.float32).reshape(3).tolist()]
    return np.asarray(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [0.0, -hy, hz],
            [-hx, hy, -hz],
            [hx, hy, -hz],
            [0.0, hy, hz],
        ],
        dtype=np.float32,
    )


def _jimu_box_faces() -> list[tuple[int, ...]]:
    return [
        (0, 1, 3, 2),
        (4, 6, 7, 5),
        (0, 4, 5, 1),
        (2, 3, 7, 6),
        (0, 2, 6, 4),
        (1, 5, 7, 3),
    ]


def _jimu_triangle_prism_faces() -> list[tuple[int, ...]]:
    return [
        (0, 2, 1),
        (3, 4, 5),
        (0, 1, 4, 3),
        (0, 3, 5, 2),
        (1, 2, 5, 4),
    ]


def _jimu_collision_poly_for_role(args, role: str | None) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    half_extents = _jimu_final_state_collision_half_extents_for_role(args, role)
    if _jimu_is_triangle_second_layer_role(args, role):
        return _jimu_triangle_prism_local_vertices(half_extents), _jimu_triangle_prism_faces()
    return _jimu_box_local_vertices(half_extents), _jimu_box_faces()


def _jimu_face_normal(vertices: np.ndarray, face: tuple[int, ...]) -> np.ndarray | None:
    if len(face) < 3:
        return None
    p0 = vertices[int(face[0])]
    for idx in range(1, len(face) - 1):
        p1 = vertices[int(face[idx])]
        p2 = vertices[int(face[idx + 1])]
        normal = np.cross(p1 - p0, p2 - p0)
        if float(np.linalg.norm(normal)) > 1e-8:
            return normal.astype(np.float32)
    return None


def _jimu_face_edges(vertices: np.ndarray, faces: list[tuple[int, ...]]) -> list[np.ndarray]:
    edges: list[np.ndarray] = []
    seen: set[tuple[int, int]] = set()
    for face in faces:
        for idx, start in enumerate(face):
            end = face[(idx + 1) % len(face)]
            key = tuple(sorted((int(start), int(end))))
            if key in seen:
                continue
            seen.add(key)
            edge = vertices[int(end)] - vertices[int(start)]
            if float(np.linalg.norm(edge)) > 1e-8:
                edges.append(edge.astype(np.float32))
    return edges


def _jimu_transform_vertices(T_world_obj: np.ndarray, local_vertices: np.ndarray) -> np.ndarray:
    T = np.asarray(T_world_obj, dtype=np.float32).reshape(4, 4)
    vertices = np.asarray(local_vertices, dtype=np.float32).reshape(-1, 3)
    return (T[:3, :3] @ vertices.T).T + T[:3, 3].reshape(1, 3)


def _jimu_role_geometry_world_aabb(args, role: str | None, T_world_obj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vertices, _ = _jimu_collision_poly_for_role(args, role)
    world_vertices = _jimu_transform_vertices(T_world_obj, vertices)
    return np.min(world_vertices, axis=0).astype(np.float32), np.max(world_vertices, axis=0).astype(np.float32)


def _jimu_aabb_may_overlap(
    a_min: np.ndarray,
    a_max: np.ndarray,
    b_min: np.ndarray,
    b_max: np.ndarray,
    *,
    padding: float = 0.0,
) -> bool:
    pad = float(max(padding, 0.0))
    return bool(
        np.all(np.asarray(a_max, dtype=np.float32) + pad >= np.asarray(b_min, dtype=np.float32))
        and np.all(np.asarray(b_max, dtype=np.float32) + pad >= np.asarray(a_min, dtype=np.float32))
    )


def _jimu_convex_poly_penetration_m(
    T_a: np.ndarray,
    vertices_a_local: np.ndarray,
    faces_a: list[tuple[int, ...]],
    T_b: np.ndarray,
    vertices_b_local: np.ndarray,
    faces_b: list[tuple[int, ...]],
) -> tuple[bool, float]:
    vertices_a = _jimu_transform_vertices(T_a, vertices_a_local)
    vertices_b = _jimu_transform_vertices(T_b, vertices_b_local)
    axes: list[np.ndarray] = []
    for vertices, faces in ((vertices_a, faces_a), (vertices_b, faces_b)):
        for face in faces:
            normal = _jimu_face_normal(vertices, face)
            if normal is not None:
                axes.append(normal)
    for edge_a in _jimu_face_edges(vertices_a, faces_a):
        for edge_b in _jimu_face_edges(vertices_b, faces_b):
            axis = np.cross(edge_a, edge_b)
            if float(np.linalg.norm(axis)) > 1e-8:
                axes.append(axis.astype(np.float32))
    min_overlap = float("inf")
    for axis in axes:
        axis = np.asarray(axis, dtype=np.float32).reshape(3)
        norm = float(np.linalg.norm(axis))
        if norm <= 1e-8:
            continue
        unit = axis / norm
        proj_a = vertices_a @ unit
        proj_b = vertices_b @ unit
        overlap = float(min(float(np.max(proj_a)), float(np.max(proj_b))) - max(float(np.min(proj_a)), float(np.min(proj_b))))
        if overlap <= 0.0:
            return False, overlap
        min_overlap = min(min_overlap, overlap)
    if not np.isfinite(min_overlap):
        return False, 0.0
    return True, float(min_overlap)


def _jimu_role_geometry_penetration_m(
    args,
    role_a: str | None,
    T_a: np.ndarray,
    role_b: str | None,
    T_b: np.ndarray,
) -> tuple[bool, float]:
    vertices_a, faces_a = _jimu_collision_poly_for_role(args, role_a)
    vertices_b, faces_b = _jimu_collision_poly_for_role(args, role_b)
    return _jimu_convex_poly_penetration_m(T_a, vertices_a, faces_a, T_b, vertices_b, faces_b)


def _jimu_final_state_collision_half_extents(args) -> np.ndarray:
    scale = getattr(args, "jimu_final_state_collision_box_scale", None)
    if scale is None:
        scale = getattr(args, "jimu_placed_piece_collision_box_scale", 0.95)
    scale = float(np.clip(float(scale), 0.50, 1.00))
    return _load_scaled_jimu_extents().astype(np.float32) * (0.5 * scale)


def _jimu_final_state_collision_half_extents_for_role(args, role: str | None) -> np.ndarray:
    scale = getattr(args, "jimu_final_state_collision_box_scale", None)
    if scale is None:
        scale = getattr(args, "jimu_placed_piece_collision_box_scale", 0.95)
    scale = float(np.clip(float(scale), 0.50, 1.00))
    return _load_scaled_jimu_role_extents(role).astype(np.float32) * (0.5 * scale)


def _jimu_scene_contact_name_pairs(demo) -> list[tuple[str, str, float]]:
    pairs: list[tuple[str, str, float]] = []
    for contact in _jimu_get_scene_contacts(demo):
        actor0, actor1 = _jimu_contact_pair(contact)
        name0 = _jimu_entity_name(actor0)
        name1 = _jimu_entity_name(actor1)
        if not name0 or not name1:
            continue
        pairs.append((name0, name1, _jimu_contact_total_impulse(contact)))
    return pairs


def _jimu_final_state_check(
    demo,
    args,
    scene_capture_cache: dict | None,
    *,
    cycle_idx: int | None = None,
    final_cycle: bool = False,
) -> bool:
    if not bool(getattr(args, "jimu_final_state_collision_check", True)):
        return True
    if not final_cycle:
        return True
    label = f"final_state_cycle_{cycle_idx}" if cycle_idx is not None else "final_state"
    _jimu_check_placed_piece_stability(demo, args, label=label)
    _jimu_check_placed_piece_robot_contacts(demo, args, label=label)
    pose_map = _jimu_completed_pose_map_from_cache(scene_capture_cache)
    if str(getattr(args, "jimu_build_stage", "all") or "all") == "floor_expansion_only":
        allowed_roles = {JIMU_FLOOR_ROLE}
        allowed_roles.update(
            direct.curobo_wrapper.normalize_object_name(role) or str(role)
            for role in _split_names(getattr(args, "cycle_object_names", None))
        )
        pose_map = {role: pose for role, pose in pose_map.items() if role in allowed_roles}
    half_extents = _jimu_final_state_collision_half_extents(args)
    final_box_scale = float(half_extents[0] * 2.0 / max(float(_load_scaled_jimu_extents()[0]), 1e-9))
    tol_m = float(max(getattr(args, "jimu_final_state_penetration_tol_m", 0.0005), 0.0))
    violations: list[tuple[str, str, float]] = []
    roles = sorted(pose_map)
    for idx, role_a in enumerate(roles):
        for role_b in roles[idx + 1 :]:
            overlaps, penetration_m = _jimu_role_geometry_penetration_m(
                args,
                role_a,
                pose_map[role_a],
                role_b,
                pose_map[role_b],
            )
            if overlaps and penetration_m > tol_m:
                violations.append((role_a, role_b, penetration_m))
    contact_pairs = _jimu_scene_contact_name_pairs(demo)
    completed_contact_pairs = [
        (a, b, impulse)
        for a, b, impulse in contact_pairs
        if ("scene_obstacle_" in a or "scene_obstacle_" in b)
    ]
    try:
        args._last_jimu_final_collision_summary = {
            "completed_roles": len(roles),
            "geometry_pairs_checked": len(roles) * (len(roles) - 1) // 2,
            "box_scale": final_box_scale,
            "penetration_tol_m": tol_m,
            "penetration_violations": len(violations),
            "scene_contact_pairs": len(contact_pairs),
            "completed_contact_pairs": len(completed_contact_pairs),
        }
    except Exception:
        pass
    print(
        f"[jimu-final-collision] completed_roles={len(roles)}, "
        f"geometry_pairs_checked={len(roles) * (len(roles) - 1) // 2}, "
        f"box_scale={final_box_scale:.2f}, "
        f"penetration_tol={tol_m * 1000.0:.2f}mm, "
        f"penetration_violations={len(violations)}, "
        f"scene_contact_pairs={len(contact_pairs)}, completed_contact_pairs={len(completed_contact_pairs)}"
    )
    for role_a, role_b, penetration_m in violations[:20]:
        print(
            f"[jimu-final-collision] penetration violation: "
            f"{role_a} <-> {role_b}, penetration={penetration_m * 1000.0:.3f}mm"
        )
    for name0, name1, impulse in completed_contact_pairs[:20]:
        print(
            f"[jimu-final-collision] scene contact pair: "
            f"{name0} <-> {name1}, impulse={impulse:.6g}"
        )
    if violations:
        raise RuntimeError(f"Jimu final state has {len(violations)} geometry penetration violation(s)")
    return True


def _jimu_sync_placed_actor_poses_to_scene_cache(demo, scene_capture_cache: dict | None) -> None:
    if not isinstance(scene_capture_cache, dict):
        return
    env = getattr(demo, "env", None)
    if env is None:
        return
    actor_map = getattr(env.unwrapped, "_jimu_placed_piece_actor_map", {}) or {}
    if not isinstance(actor_map, dict) or not actor_map:
        return
    _jimu_check_placed_piece_stability(demo, getattr(demo, "args", None), label="scene_cache_sync")
    objects = scene_capture_cache.setdefault("objects", {})
    if not isinstance(objects, dict):
        return
    synced = 0
    for role, actor in list(actor_map.items()):
        normalized = direct.curobo_wrapper.normalize_object_name(role)
        if normalized is None or actor is None:
            continue
        T_world_obj = direct._single_scene_actor_pose_matrix(actor)
        if T_world_obj is None:
            continue
        entry = objects.get(normalized)
        if not isinstance(entry, dict):
            continue
        target_map = getattr(env.unwrapped, "_jimu_placed_piece_target_pose_map", {}) or {}
        previous = target_map.get(normalized, entry.get("T_world_obj"))
        drift_m = 0.0
        if previous is not None:
            try:
                previous_T = np.asarray(previous, dtype=np.float32).reshape(4, 4)
                drift_m = float(np.linalg.norm(T_world_obj[:3, 3] - previous_T[:3, 3]))
            except Exception:
                drift_m = 0.0
        entry["T_world_obj"] = np.asarray(T_world_obj, dtype=np.float32).reshape(4, 4).copy()
        entry["placed"] = True
        entry["pose_source"] = "dynamic_placed_actor"
        synced += 1
        if drift_m > 0.001:
            print(
                f"[jimu-physics] synced dynamic placed actor pose for {normalized}: "
                f"drift={drift_m * 1000.0:.1f}mm, "
                f"world translation={np.round(T_world_obj[:3, 3], 6).tolist()}"
            )
    if synced:
        try:
            demo.scene_capture_cache_ref = scene_capture_cache
        except Exception:
            pass


def _jimu_floor_pose_from_fixed_scene_file(args: argparse.Namespace) -> np.ndarray:
    scene_path = Path(str(getattr(args, "sam6d_fixed_scene_result_file", "") or "")).expanduser()
    if scene_path.exists():
        try:
            scene = json.loads(scene_path.read_text(encoding="utf-8"))
            for item in list(scene.get("results") or []):
                if not isinstance(item, dict):
                    continue
                role = str(item.get("jimu_role") or item.get("pem_detection", {}).get("synthetic_role") or "")
                if role != JIMU_FLOOR_ROLE:
                    continue
                if item.get("T_world_obj") is not None:
                    return np.asarray(item["T_world_obj"], dtype=np.float32).reshape(4, 4)
                base_pose = (item.get("pem_detection") or {}).get("T_base_obj")
                if base_pose is not None:
                    return np.asarray(base_pose, dtype=np.float32).reshape(4, 4)
        except Exception as exc:
            print(f"[goal-preview] warning: failed to read floor pose from fixed scene: {type(exc).__name__}: {exc}")
    T = np.eye(4, dtype=np.float32)
    T[:3, 0] = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    T[:3, 1] = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
    T[:3, 2] = np.asarray([0.0, 1.0, 0.0], dtype=np.float32)
    T[:3, 3] = np.asarray([0.0, 0.0, _load_scaled_jimu_extents()[1] * 0.5], dtype=np.float32)
    return T


def _jimu_floor_pose_from_scene_cache(scene_capture_cache: dict | None) -> np.ndarray | None:
    if not isinstance(scene_capture_cache, dict):
        return None
    objects = scene_capture_cache.get("objects")
    if not isinstance(objects, dict):
        return None
    entry = objects.get(JIMU_FLOOR_ROLE)
    if isinstance(entry, dict) and entry.get("T_world_obj") is not None:
        try:
            return np.asarray(entry["T_world_obj"], dtype=np.float32).reshape(4, 4).copy()
        except Exception:
            return None
    return None


def _jimu_goal_pose_map(T_world_floor: np.ndarray) -> dict[str, np.ndarray]:
    structure = get_active_jimu_structure()
    poses: dict[str, np.ndarray] = {JIMU_FLOOR_ROLE: np.asarray(T_world_floor, dtype=np.float32).reshape(4, 4).copy()}
    pending = dict(structure.role_specs)
    while pending:
        progressed = False
        for role, spec in list(pending.items()):
            target_pose = poses.get(spec.target_name)
            if target_pose is None:
                continue
            T_target_obj = _jimu_local_pose_matrix(spec.local_pose)
            poses[role] = (target_pose @ T_target_obj).astype(np.float32)
            pending.pop(role)
            progressed = True
        if not progressed:
            missing = {role: spec.target_name for role, spec in pending.items()}
            raise RuntimeError(f"cannot resolve Jimu goal pose graph; missing targets={missing}")
    return poses


def _jimu_prebuilt_first_layer_enabled(args: argparse.Namespace | None) -> bool:
    return bool(getattr(args, "jimu_start_from_built_first_layer", False) if args is not None else False)


def _jimu_prebuilt_first_layer_roles(args: argparse.Namespace | None = None) -> tuple[str, ...]:
    if not _jimu_prebuilt_first_layer_enabled(args):
        return ()
    structure = get_active_jimu_structure()
    return tuple(role for role in structure.first_layer_roles if role in structure.role_specs)


def _jimu_mark_first_layer_prebuilt_in_cache(
    args: argparse.Namespace,
    scene_capture_cache: dict | None,
    *,
    reason: str,
) -> bool:
    roles = _jimu_prebuilt_first_layer_roles(args)
    if not roles or not isinstance(scene_capture_cache, dict):
        return False
    objects = scene_capture_cache.setdefault("objects", {})
    if not isinstance(objects, dict):
        return False
    T_world_floor = _jimu_floor_pose_from_scene_cache(scene_capture_cache)
    if T_world_floor is None:
        T_world_floor = _jimu_floor_pose_from_fixed_scene_file(args)
    goal_poses = _jimu_goal_pose_map(T_world_floor)
    changed = False
    for role in roles:
        T_world_obj = goal_poses.get(role)
        if T_world_obj is None:
            continue
        entry = objects.get(role)
        if not isinstance(entry, dict):
            entry = {
                "object_name": role,
                "label": role,
                "score": 1.0,
            }
            objects[role] = entry
        entry["T_world_obj"] = np.asarray(T_world_obj, dtype=np.float32).reshape(4, 4).copy()
        entry["placed"] = True
        entry["jimu_prebuilt_first_layer"] = True
        changed = True
        print(
            f"[jimu-prebuilt] marked first-layer role placed: role={role}, "
            f"reason={reason}, world_translation={np.round(T_world_obj[:3, 3], 6).tolist()}"
        )
    return changed


def _jimu_goal_preview_rgba(args: argparse.Namespace) -> tuple[float, float, float, float]:
    rgb = list(getattr(args, "goal_preview_color", [1.0, 1.0, 1.0]) or [1.0, 1.0, 1.0])
    while len(rgb) < 3:
        rgb.append(0.0)
    alpha = float(np.clip(float(getattr(args, "goal_preview_alpha", 0.25)), 0.0, 1.0))
    return (float(rgb[0]), float(rgb[1]), float(rgb[2]), alpha)


def _jimu_spawn_goal_preview_visuals_for_floor_pose(env, args: argparse.Namespace, T_world_floor: np.ndarray) -> list:
    color = _jimu_goal_preview_rgba(args)
    poses = _jimu_goal_pose_map(T_world_floor)
    actors = []
    actor_map: dict[str, list] = {}
    for role in get_active_jimu_structure().scene_roles:
        T_world_obj = poses.get(role)
        if T_world_obj is None:
            continue
        role_actors = []
        box_size = _load_scaled_jimu_role_extents(role).astype(np.float32)
        is_triangle_role = _jimu_is_triangle_second_layer_role(args, role)
        if not is_triangle_role:
            actor = direct.targeted.base.build_visual_box_actor(
                env,
                box_size,
                f"goal_{role}",
                color=color,
            )
            _jimu_set_actor_pose(actor, T_world_obj)
            actors.append(actor)
            role_actors.append(actor)
        frame_builder = (
            getattr(direct.targeted.base, "build_visual_triangle_prism_frame_actor", None)
            if is_triangle_role
            else getattr(direct.targeted.base, "build_visual_box_frame_actor", None)
        )
        if callable(frame_builder):
            frame_actor = frame_builder(
                env,
                box_size,
                f"goal_frame_{role}",
                color=(1.0, 1.0, 1.0, 0.85),
            )
            _jimu_set_actor_pose(frame_actor, T_world_obj)
            actors.append(frame_actor)
            role_actors.append(frame_actor)
            if is_triangle_role:
                print(
                    f"[goal-preview] triangle goal {role}: "
                    f"extents={np.round(box_size.astype(float), 5).tolist()}, "
                    f"world_translation={np.round(T_world_obj[:3, 3], 5).tolist()}"
                )
        actor_map[direct.curobo_wrapper.normalize_object_name(role) or role] = role_actors
    env.unwrapped._jimu_goal_preview_actor_map = actor_map
    env.unwrapped._jimu_goal_preview_pose_map = poses
    print(
        "[goal-preview] spawned goal visual actors: "
        f"count={len(actors)}, color={np.round(np.asarray(color), 3).tolist()}"
    )
    return actors


def _jimu_goal_preview_pose_errors(T_world_obj: np.ndarray, T_world_goal: np.ndarray) -> tuple[float, float]:
    placed = np.asarray(T_world_obj, dtype=np.float32).reshape(4, 4)
    goal = np.asarray(T_world_goal, dtype=np.float32).reshape(4, 4)
    pos_err_m = float(np.linalg.norm(placed[:3, 3] - goal[:3, 3]))
    R_placed = placed[:3, :3]
    R_goal = goal[:3, :3]
    sym_errors: list[float] = []
    for yaw_deg in (0.0, 90.0, 180.0, 270.0):
        c = float(np.cos(np.deg2rad(yaw_deg)))
        s = float(np.sin(np.deg2rad(yaw_deg)))
        local_y_sym = np.asarray(
            [
                [c, 0.0, s],
                [0.0, 1.0, 0.0],
                [-s, 0.0, c],
            ],
            dtype=np.float32,
        )
        R_delta = R_goal.T @ (R_placed @ local_y_sym)
        cos_theta = float(np.clip((float(np.trace(R_delta)) - 1.0) * 0.5, -1.0, 1.0))
        sym_errors.append(float(np.degrees(np.arccos(cos_theta))))
    rot_err_deg = float(min(sym_errors)) if sym_errors else 180.0
    return pos_err_m, rot_err_deg


def _jimu_goal_pose_for_role(demo, args: argparse.Namespace | None, role: str | None) -> np.ndarray | None:
    normalized = direct.curobo_wrapper.normalize_object_name(role)
    if normalized is None:
        return None
    env = getattr(demo, "env", None)
    base_env = getattr(env, "unwrapped", None)
    for pose_map in (
        getattr(base_env, "_jimu_goal_preview_pose_map", None),
        getattr(base_env, "_jimu_placed_piece_target_pose_map", None),
    ):
        if not isinstance(pose_map, dict):
            continue
        for key in (normalized, role):
            value = pose_map.get(key)
            if value is None:
                continue
            try:
                return np.asarray(value, dtype=np.float32).reshape(4, 4).copy()
            except Exception:
                pass
    scene_capture_cache = getattr(demo, "scene_capture_cache_ref", None)
    T_world_floor = _jimu_floor_pose_from_scene_cache(scene_capture_cache)
    if T_world_floor is None and args is not None:
        T_world_floor = _jimu_floor_pose_from_fixed_scene_file(args)
    if T_world_floor is None:
        return None
    try:
        return _jimu_goal_pose_map(T_world_floor).get(normalized)
    except Exception as exc:
        print(f"[goal-preview] warning: failed to resolve goal pose for {normalized}: {type(exc).__name__}: {exc}")
        return None


def _jimu_hide_goal_preview_role_if_complete(
    demo,
    args: argparse.Namespace,
    role: str,
    T_world_obj: np.ndarray,
    *,
    reason: str,
    force: bool = False,
) -> bool:
    if not bool(getattr(args, "jimu_hide_goal_on_success", True)):
        return False
    env = getattr(demo, "env", None)
    if env is None:
        return False
    normalized = direct.curobo_wrapper.normalize_object_name(role)
    if normalized is None:
        return False
    actor_map = getattr(env.unwrapped, "_jimu_goal_preview_actor_map", {}) or {}
    goal_pose_map = getattr(env.unwrapped, "_jimu_goal_preview_pose_map", {}) or {}
    actors = list(actor_map.get(normalized) or [])
    T_world_goal = goal_pose_map.get(normalized)
    if T_world_goal is None:
        T_world_goal = goal_pose_map.get(role)
    if not actors or T_world_goal is None:
        return False
    if force:
        pos_err_m, rot_err_deg = 0.0, 0.0
    else:
        pos_err_m, rot_err_deg = _jimu_goal_preview_pose_errors(T_world_obj, T_world_goal)
    pos_tol_m = float(max(getattr(args, "jimu_goal_hide_pos_tol_m", 0.010), 0.0))
    rot_tol_deg = float(max(getattr(args, "jimu_goal_hide_rot_tol_deg", 10.0), 0.0))
    if not force and (pos_err_m > pos_tol_m or rot_err_deg > rot_tol_deg):
        print(
            f"[goal-preview] keep goal for {normalized}: "
            f"pos_err={pos_err_m * 1000.0:.1f}mm/{pos_tol_m * 1000.0:.1f}mm, "
            f"rot_err={rot_err_deg:.2f}deg/{rot_tol_deg:.2f}deg, reason={reason}"
        )
        return False
    move_actor = getattr(direct.targeted.base, "move_actor_out_of_view", None)
    for actor in actors:
        try:
            if callable(move_actor):
                move_actor(actor)
            else:
                actor.set_pose(direct.targeted.Pose.create_from_pq(
                    p=np.asarray([0.0, 0.0, -5.0], dtype=np.float32),
                    q=np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                ))
        except Exception:
            pass
    if reason == "placed_copy":
        target_ghost = getattr(demo, "_target_object_goal_visual_actor", None)
        if target_ghost is not None:
            try:
                if callable(move_actor):
                    move_actor(target_ghost)
                else:
                    target_ghost.set_pose(direct.targeted.Pose.create_from_pq(
                        p=np.asarray([0.0, 0.0, -5.0], dtype=np.float32),
                        q=np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                    ))
            except Exception:
                pass
    hidden = set(getattr(env.unwrapped, "_jimu_goal_preview_hidden_roles", set()) or set())
    hidden.add(normalized)
    env.unwrapped._jimu_goal_preview_hidden_roles = hidden
    print(
        f"[goal-preview] hid completed goal for {normalized}: "
        f"pos_err={pos_err_m * 1000.0:.1f}mm, rot_err={rot_err_deg:.2f}deg, reason={reason}"
    )
    return True


def _jimu_hide_precompleted_goal_previews(
    demo,
    args: argparse.Namespace,
    scene_capture_cache: dict | None,
) -> None:
    if not isinstance(scene_capture_cache, dict):
        return
    objects = scene_capture_cache.get("objects")
    if not isinstance(objects, dict):
        return
    for role, entry in list(objects.items()):
        if not isinstance(entry, dict) or entry.get("T_world_obj") is None:
            continue
        try:
            T_world_obj = np.asarray(entry["T_world_obj"], dtype=np.float32).reshape(4, 4)
        except Exception:
            continue
        _jimu_hide_goal_preview_role_if_complete(demo, args, str(role), T_world_obj, reason="precompleted_scene_cache")


def _jimu_spawn_goal_preview_visuals(demo, args: argparse.Namespace, scene_capture_cache: dict | None) -> None:
    if bool(getattr(demo, "_jimu_goal_preview_spawned", False)):
        return
    if not bool(getattr(args, "show_goal_preview", False)):
        return
    env = getattr(demo, "env", None)
    if env is None:
        return
    try:
        direct.targeted.base.hide_env_goal_visual(env)
    except Exception:
        pass
    T_world_floor = _jimu_floor_pose_from_scene_cache(scene_capture_cache)
    if T_world_floor is None:
        T_world_floor = _jimu_floor_pose_from_fixed_scene_file(args)
    env.unwrapped._jimu_goal_preview_actors = _jimu_spawn_goal_preview_visuals_for_floor_pose(env, args, T_world_floor)
    demo._jimu_goal_preview_spawned = True
    _jimu_hide_precompleted_goal_previews(demo, args, scene_capture_cache)


def _jimu_zero_actor_velocity(actor) -> None:
    if actor is None:
        return
    zero = np.zeros(3, dtype=np.float32)
    for method_name in ("set_linear_velocity", "set_velocity"):
        method = getattr(actor, method_name, None)
        if callable(method):
            try:
                method(zero)
            except Exception:
                pass
    method = getattr(actor, "set_angular_velocity", None)
    if callable(method):
        try:
            method(zero)
        except Exception:
            pass


def _jimu_hide_release_visual_residue(demo, args=None, *, reason: str, capture_frame: bool = True) -> None:
    demo._attached_box_visual_visible = False
    demo._attached_object_visual_active = False
    try:
        direct.targeted.base.update_attached_box_visual(demo, visible=False)
    except Exception:
        pass
    env = getattr(demo, "env", None)
    try:
        direct.targeted.base.hide_env_goal_visual(env)
    except Exception:
        pass
    move_actor = getattr(direct.targeted.base, "move_actor_out_of_view", None)
    hidden_pose = direct.targeted.Pose.create_from_pq(
        p=np.asarray([0.0, 0.0, -10.0], dtype=np.float32),
        q=np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )

    def hide_actor(actor) -> None:
        if actor is None:
            return
        try:
            if callable(move_actor):
                move_actor(actor)
            else:
                actor.set_pose(hidden_pose)
        except Exception:
            pass

    hide_actor(getattr(demo, "attached_box_visual", None))
    hide_actor(getattr(demo, "_target_object_goal_visual_actor", None))
    hide_actor(getattr(demo, "grasp_pose_visual", None))
    base_env = getattr(env, "unwrapped", None) if env is not None else None
    for attr_name in (
        "_attached_object_collision_sphere_actors",
        "_transport_attached_box_visual_actors",
        "_failed_pose_candidate_actors",
    ):
        for actor in list(getattr(base_env, attr_name, []) or []):
            hide_actor(actor)
    try:
        direct.targeted.base.update_failed_pose_candidate_visuals(demo, [])
    except Exception:
        pass
    try:
        direct.targeted.base.update_attached_payload_pose(demo, active=False)
    except Exception:
        pass
    if args is not None and bool(capture_frame):
        try:
            direct._single_scene_refresh_after_pose_change(demo)
        except Exception:
            pass
        hide_actor(getattr(demo, "attached_box_visual", None))
        hide_actor(getattr(demo, "_target_object_goal_visual_actor", None))
        hide_actor(getattr(demo, "grasp_pose_visual", None))
        for attr_name in (
            "_attached_object_collision_sphere_actors",
            "_transport_attached_box_visual_actors",
            "_failed_pose_candidate_actors",
        ):
            for actor in list(getattr(base_env, attr_name, []) or []):
                hide_actor(actor)
        save_frame = getattr(direct.targeted.base, "save_sim_motion_step_frame", None)
        if callable(save_frame):
            sentinel = object()
            old_every_n = getattr(args, "sim_motion_video_every_n", sentinel)
            try:
                setattr(args, "sim_motion_video_every_n", 1)
                save_frame(demo, args, f"jimu_visual_cleanup_{reason}")
            except Exception:
                pass
            finally:
                if old_every_n is sentinel:
                    try:
                        delattr(args, "sim_motion_video_every_n")
                    except Exception:
                        pass
                else:
                    setattr(args, "sim_motion_video_every_n", old_every_n)
    print(f"[jimu-visual] cleared release visual residue: reason={reason}")


def _jimu_pin_active_object_to_pose(demo, T_world_obj: np.ndarray) -> None:
    actor = getattr(getattr(demo, "base_env", None), "obj", None)
    if actor is None:
        return
    T = np.asarray(T_world_obj, dtype=np.float32).reshape(4, 4)
    pos = T[:3, 3].astype(np.float32)
    quat = direct.targeted.base.bridge_mod_mat2quat(T[:3, :3]).astype(np.float32)
    actor.set_pose(direct.targeted.Pose.create_from_pq(p=pos, q=quat))
    _jimu_zero_actor_velocity(actor)
    try:
        direct._single_scene_refresh_after_pose_change(demo)
    except Exception:
        pass


def jimu_pre_release_visual_snap_if_valid(demo, args, place_choice=None) -> bool:
    if not bool(getattr(args, "jimu_snap_released_piece_to_goal_if_valid", False)):
        return False
    normalized = direct.curobo_wrapper.normalize_object_name(getattr(args, "object_name", None))
    if normalized is None or not direct._is_jimu_wall_source_name(normalized):
        return False
    actor = getattr(getattr(demo, "base_env", None), "obj", None)
    if actor is None:
        return False
    goal_T = _jimu_goal_pose_for_role(demo, args, normalized)
    if goal_T is None:
        return False
    current_T = direct._single_scene_actor_pose_matrix(actor)
    if current_T is None:
        return False
    goal_T = np.asarray(goal_T, dtype=np.float32).reshape(4, 4).copy()
    current_T = np.asarray(current_T, dtype=np.float32).reshape(4, 4).copy()
    pos_tol_m = float(max(getattr(args, "jimu_release_pos_tol_m", 0.010), 0.0))
    pos_err_m = float(np.linalg.norm(current_T[:3, 3] - goal_T[:3, 3]))
    if pos_err_m > pos_tol_m:
        return False
    collision_ok, collision_reason = _jimu_snap_target_pose_collision_free(demo, args, normalized, goal_T)
    if not collision_ok:
        print(f"[jimu-pre-release-snap] skipped for {normalized}: {collision_reason}")
        return False
    _jimu_pin_active_object_to_pose(demo, goal_T)
    _jimu_set_real_piece_visual(actor)
    _jimu_update_frozen_active_object_pose(demo, goal_T)
    demo._scene_cache_placed_object_world_pose = goal_T.copy()
    demo._jimu_last_predicted_place_T_world_obj = goal_T.copy()
    try:
        args._jimu_last_predicted_place_T_world_obj = goal_T.copy()
    except Exception:
        pass
    if isinstance(place_choice, dict):
        place_choice["T_world_obj_desired"] = goal_T.copy()
        place_plan = place_choice.get("place_plan")
        if place_plan is not None:
            try:
                place_plan.T_world_obj_desired = goal_T.copy()
            except Exception:
                pass
    _jimu_hide_release_visual_residue(demo, args, reason=f"pre_release_snap:{normalized}")
    print(
        f"[jimu-pre-release-snap] snapped active visual for {normalized} before gripper open: "
        f"pos_err={pos_err_m * 1000.0:.1f}mm/{pos_tol_m * 1000.0:.1f}mm, collision={collision_reason}"
    )
    return True


def _jimu_snap_target_pose_collision_free(
    demo,
    args,
    normalized: str,
    T_world_obj: np.ndarray,
) -> tuple[bool, str]:
    scene_capture_cache = getattr(demo, "scene_capture_cache_ref", None)
    pose_map = _jimu_completed_pose_map_from_cache(scene_capture_cache)
    if not pose_map:
        return True, "no completed pieces"
    half_extents = _jimu_final_state_collision_half_extents(args)
    tol_m = float(max(getattr(args, "jimu_final_state_penetration_tol_m", 0.0005), 0.0))
    for role, other_T in pose_map.items():
        other_name = direct.curobo_wrapper.normalize_object_name(role) or str(role)
        if other_name == normalized:
            continue
        overlaps, penetration_m = _jimu_role_geometry_penetration_m(
            args,
            normalized,
            T_world_obj,
            other_name,
            other_T,
        )
        if overlaps and penetration_m > tol_m:
            return (
                False,
                f"{normalized} would penetrate {other_name} by {penetration_m * 1000.0:.3f}mm",
            )
    return True, f"checked {len(pose_map)} completed pose(s)"


def _jimu_update_frozen_active_object_pose(demo, T_world_obj: np.ndarray) -> None:
    obj_pose = direct.targeted.Pose.create_from_pq(
        p=T_world_obj[:3, 3].astype(np.float32),
        q=direct.targeted.base.bridge_mod_mat2quat(T_world_obj[:3, :3]).astype(np.float32),
    )
    demo._freeze_active_object_before_grasp = True
    demo._frozen_active_object_pose = (
        direct.targeted.base.flatten_np(obj_pose.p)[:3].astype(np.float32).copy(),
        direct.targeted.base.flatten_np(obj_pose.q)[:4].astype(np.float32).copy(),
    )


def _jimu_sync_completed_piece_pose(
    demo,
    args,
    normalized: str,
    T_world_obj: np.ndarray,
    *,
    reason: str,
) -> None:
    T_world_obj = np.asarray(T_world_obj, dtype=np.float32).reshape(4, 4).copy()
    _jimu_pin_active_object_to_pose(demo, T_world_obj)
    _jimu_set_real_piece_visual(getattr(getattr(demo, "base_env", None), "obj", None))
    _jimu_update_frozen_active_object_pose(demo, T_world_obj)
    demo._scene_cache_placed_object_world_pose = T_world_obj.copy()
    scene_capture_cache = getattr(demo, "scene_capture_cache_ref", None)
    objects = scene_capture_cache.setdefault("objects", {}) if isinstance(scene_capture_cache, dict) else {}
    entry = objects.setdefault(normalized, {}) if isinstance(objects, dict) else {}
    if isinstance(entry, dict):
        entry["object_name"] = normalized
        entry["T_world_obj"] = T_world_obj.copy()
        entry["placed"] = True
    env = getattr(demo, "env", None)
    if env is not None:
        actor = None
        actor_map = getattr(env.unwrapped, "_jimu_placed_piece_actor_map", {}) or {}
        if isinstance(actor_map, dict):
            actor = actor_map.get(normalized)
        if actor is None:
            actor = _jimu_find_existing_placed_copy_actor(demo, normalized)
        if actor is not None:
            _jimu_set_actor_pose(actor, T_world_obj)
            _jimu_zero_actor_velocity(actor)
            actor_map = dict(actor_map) if isinstance(actor_map, dict) else {}
            actor_map[normalized] = actor
            env.unwrapped._jimu_placed_piece_actor_map = actor_map
            actors = list(getattr(env.unwrapped, "_scene_obstacle_actors", []) or [])
            actor_name = f"scene_obstacle_{normalized}"
            existing = [item for item in actors if direct._single_scene_actor_name(item) != actor_name]
            existing.append(actor)
            env.unwrapped._scene_obstacle_actors = existing
        target_map = dict(getattr(env.unwrapped, "_jimu_placed_piece_target_pose_map", {}) or {})
        target_map[normalized] = T_world_obj.copy()
        env.unwrapped._jimu_placed_piece_target_pose_map = target_map
    registry = direct._single_scene_registry(demo)
    meta = registry.get(normalized)
    if isinstance(meta, dict):
        actor = meta.get("actor")
        if actor is not None:
            _jimu_set_actor_pose(actor, T_world_obj)
            _jimu_zero_actor_velocity(actor)
        meta["object_args"] = args
        meta["placed_copy_actor"] = True
        registry[normalized] = meta
        demo._single_scene_object_registry = registry
    try:
        args._jimu_last_predicted_place_T_world_obj = T_world_obj.copy()
        demo._jimu_last_predicted_place_T_world_obj = T_world_obj.copy()
    except Exception:
        pass
    _jimu_hide_release_visual_residue(demo, args, reason=f"sync_completed:{normalized}:{reason}")
    print(
        f"[jimu-pose-sync] synced completed piece {normalized} to {reason}: "
        f"world translation={np.round(T_world_obj[:3, 3], 6).tolist()}"
    )


def _jimu_maybe_snap_released_piece_to_goal_if_valid(
    demo,
    args,
    released_T: np.ndarray | None,
    predicted_T_override: np.ndarray | None = None,
) -> np.ndarray | None:
    if not bool(getattr(args, "jimu_snap_released_piece_to_goal_if_valid", False)):
        return released_T
    if released_T is None:
        print("[jimu-release-snap] skipped: released pose is unavailable")
        return released_T
    normalized = direct.curobo_wrapper.normalize_object_name(getattr(args, "object_name", None))
    if normalized is None:
        print("[jimu-release-snap] skipped: object_name is unavailable")
        return released_T
    predicted_T = predicted_T_override
    if predicted_T is None:
        predicted_T = _jimu_predicted_place_T_world_obj_from_runtime(demo, args)
    goal_T = _jimu_goal_pose_for_role(demo, args, normalized)
    snap_target_T = None
    snap_reason = "planned_target_pose"
    if predicted_T is None:
        predicted_T = goal_T
        snap_target_T = goal_T
        snap_reason = "structure_goal_pose"
    released_T = np.asarray(released_T, dtype=np.float32).reshape(4, 4).copy()
    if predicted_T is None:
        print(f"[jimu-release-snap] skipped for {normalized}: target pose is unavailable")
        return released_T
    predicted_T = np.asarray(predicted_T, dtype=np.float32).reshape(4, 4).copy()
    pos_err_m, rot_err_deg = _jimu_goal_preview_pose_errors(released_T, predicted_T)
    pos_tol_m = float(max(getattr(args, "jimu_release_pos_tol_m", 0.010), 0.0))
    rot_tol_deg = float(max(getattr(args, "jimu_release_rot_tol_deg", 10.0), 0.0))
    if pos_err_m > pos_tol_m or rot_err_deg > rot_tol_deg:
        if (
            goal_T is not None
            and direct._is_jimu_wall_source_name(normalized)
            and float(np.linalg.norm(released_T[:3, 3] - np.asarray(goal_T, dtype=np.float32).reshape(4, 4)[:3, 3])) <= pos_tol_m
        ):
            snap_target_T = np.asarray(goal_T, dtype=np.float32).reshape(4, 4).copy()
            snap_reason = "structure_goal_pose_pos_valid"
            pos_err_m = float(np.linalg.norm(released_T[:3, 3] - snap_target_T[:3, 3]))
            rot_err_deg = 0.0
        else:
            print(
                f"[jimu-release-snap] skipped for {normalized}: released pose outside tolerance, "
                f"pos_err={pos_err_m * 1000.0:.1f}mm/{pos_tol_m * 1000.0:.1f}mm, "
                f"rot_err={rot_err_deg:.2f}deg/{rot_tol_deg:.2f}deg"
            )
            return released_T
    if snap_target_T is None:
        if goal_T is not None and direct._is_jimu_wall_source_name(normalized):
            goal_T = np.asarray(goal_T, dtype=np.float32).reshape(4, 4).copy()
            goal_pos_err_m = float(np.linalg.norm(released_T[:3, 3] - goal_T[:3, 3]))
            if goal_pos_err_m <= pos_tol_m:
                snap_target_T = goal_T
                snap_reason = "structure_goal_pose_after_valid_release"
        if snap_target_T is None:
            snap_target_T = predicted_T
    if snap_reason.startswith("structure_goal_pose") and rot_err_deg > rot_tol_deg:
        print(
            f"[jimu-release-snap] using structure goal pose for {normalized} after position-valid release: "
            f"pos_err={pos_err_m * 1000.0:.1f}mm/{pos_tol_m * 1000.0:.1f}mm, "
            f"planner_rot_err={rot_err_deg:.2f}deg/{rot_tol_deg:.2f}deg"
        )
    collision_ok, collision_reason = _jimu_snap_target_pose_collision_free(demo, args, normalized, snap_target_T)
    if not collision_ok:
        print(f"[jimu-release-snap] skipped for {normalized}: {collision_reason}")
        return released_T
    _jimu_sync_completed_piece_pose(demo, args, normalized, snap_target_T, reason=snap_reason)
    direct.targeted.base.update_attached_box_visual(demo, visible=False)
    direct.targeted.base.sync_planner_qpos_from_demo(demo)
    print(
        f"[jimu-release-snap] snapped {normalized} to {snap_reason} after validated release: "
        f"pos_err={pos_err_m * 1000.0:.1f}mm/{pos_tol_m * 1000.0:.1f}mm, "
        f"rot_err={rot_err_deg:.2f}deg/{rot_tol_deg:.2f}deg, collision={collision_reason}"
    )
    return snap_target_T


def _jimu_set_scene_gravity(demo, args) -> None:
    if not bool(getattr(args, "jimu_disable_gravity", True)):
        return
    env = getattr(demo, "env", None)
    sim_config_gravity = getattr(
        getattr(getattr(env, "unwrapped", None), "sim_config", None),
        "scene_config",
        None,
    )
    sim_config_gravity = getattr(sim_config_gravity, "gravity", None)
    if sim_config_gravity is not None:
        print(f"[jimu-physics] ManiSkill sim_config gravity={np.round(np.asarray(sim_config_gravity), 4).tolist()}")
    scene = getattr(getattr(env, "unwrapped", None), "scene", None)
    set_gravity = getattr(scene, "set_gravity", None)
    if not callable(set_gravity):
        physx_system = getattr(scene, "physx_system", None)
        config = getattr(physx_system, "config", None)
        gravity = getattr(config, "gravity", None)
        if gravity is not None:
            print(f"[jimu-physics] current SAPIEN scene gravity={np.round(np.asarray(gravity), 4).tolist()}")
        return
    try:
        set_gravity([0.0, 0.0, 0.0])
        print("[jimu-physics] disabled scene gravity for Jimu tile assembly")
    except Exception as exc:
        print(f"[jimu-physics] warning: failed to disable gravity: {exc}")


def settle_released_active_object_for_scene_cache_jimu(demo, args) -> np.ndarray | None:
    normalized = direct.curobo_wrapper.normalize_object_name(getattr(args, "object_name", None))
    if (
        normalized is not None
        and direct._is_jimu_floor_source_name(normalized)
        and bool(getattr(args, "_jimu_floor_front_face_flat_release_gate_ok", False))
    ):
        final_T = getattr(args, "_jimu_last_predicted_place_T_world_obj", None)
        if final_T is None:
            final_T = getattr(demo, "_jimu_last_predicted_place_T_world_obj", None)
        if final_T is not None:
            try:
                final_T = np.asarray(final_T, dtype=np.float32).reshape(4, 4).copy()
                _jimu_sync_completed_piece_pose(demo, args, normalized, final_T, reason="floor_front_face_validated_release")
                if bool(getattr(args, "jimu_disable_gravity", True)) and _is_complex_source_stack_mode(args):
                    _jimu_materialize_released_piece_before_clearance(demo, args, final_T)
                direct._record_profile(
                    args,
                    "jimu_floor_front_face_settle_to_validated_release",
                    success=True,
                    status="Success",
                    object_name=normalized,
                    world_translation=final_T[:3, 3].astype(float).tolist(),
                )
                print(
                    f"[floor-front-face] settled {normalized} to validated flat release pose: "
                    f"world translation={np.round(final_T[:3, 3], 6).tolist()}"
                )
                return final_T
            except Exception as exc:
                direct._record_profile(
                    args,
                    "jimu_floor_front_face_settle_to_validated_release",
                    success=False,
                    status=type(exc).__name__,
                    object_name=normalized,
                    error=str(exc),
                )
                print(f"[floor-front-face][FAIL] validated-release settle failed for {normalized}: {type(exc).__name__}: {exc}")
    if (
        normalized is not None
        and direct._is_jimu_floor_source_name(normalized)
        and bool(getattr(args, "_jimu_floor_edge_drop_release_gate_ok", False))
    ):
        final_T = getattr(args, "_jimu_floor_edge_drop_settle_final_T_world_obj", None)
        if final_T is None:
            final_T = getattr(demo, "_jimu_floor_edge_drop_settle_final_T_world_obj", None)
        if final_T is not None:
            try:
                final_T = np.asarray(final_T, dtype=np.float32).reshape(4, 4).copy()
                _jimu_sync_completed_piece_pose(demo, args, normalized, final_T, reason="floor_edge_drop_settle")
                metric = getattr(args, "_jimu_floor_edge_drop_last_record", {}) or {}
                if not isinstance(metric, dict):
                    metric = {}
                direct._record_profile(
                    args,
                    "jimu_floor_edge_drop_settle_correction",
                    success=True,
                    status="Success",
                    object_name=normalized,
                    settle_correction_used=True,
                    settle_correction_valid=True,
                    grasped_edge_id=str(metric.get("grasped_edge_id", "")),
                    selected_contact_edge_id=str(metric.get("selected_contact_edge_id", "")),
                    contact_edge_is_not_grasped_edge=bool(metric.get("contact_edge_is_not_grasped_edge", False)),
                    release_tilt_deg=float(metric.get("release_tilt_deg", 0.0) or 0.0),
                    release_edge_gap_m=float(metric.get("release_edge_gap_m", 0.0) or 0.0),
                    release_edge_parallel_error_deg=float(metric.get("release_edge_parallel_error_deg", 0.0) or 0.0),
                    settle_final_edge_gap_m=float(metric.get("settle_final_edge_gap_m", 0.0) or 0.0),
                    settle_final_edge_overlap_ratio=float(metric.get("settle_final_edge_overlap_ratio", metric.get("release_edge_overlap_ratio", 0.0)) or 0.0),
                    settle_final_flatness_error_deg=float(metric.get("settle_final_flatness_error_deg", 0.0) or 0.0),
                )
                print(
                    f"[floor-edge-drop] settled {normalized} from tilted edge-contact release to flat floor pose"
                )
                return final_T
            except Exception as exc:
                direct._record_profile(
                    args,
                    "jimu_floor_edge_drop_settle_correction",
                    success=False,
                    status=type(exc).__name__,
                    object_name=normalized,
                    error=str(exc),
                )
                print(f"[floor-edge-drop][FAIL] settle correction failed for {normalized}: {type(exc).__name__}: {exc}")
    if not bool(getattr(args, "jimu_pin_released_piece_to_goal", False)):
        released_T = _ORIGINAL_SETTLE_RELEASED_ACTIVE_OBJECT_FOR_SCENE_CACHE(demo, args)
        released_T = _jimu_maybe_snap_released_piece_to_goal_if_valid(demo, args, released_T)
        if (
            released_T is not None
            and bool(getattr(args, "jimu_disable_gravity", True))
            and _is_complex_source_stack_mode(args)
        ):
            _jimu_materialize_released_piece_before_clearance(demo, args, released_T)
        return released_T
    if bool(getattr(args, "jimu_disable_gravity", True)):
        predicted_T = _jimu_predicted_place_T_world_obj_from_runtime(demo, args)
        if predicted_T is None:
            try:
                place_state_cache = getattr(args, "_targeted_place_state_cache", None) or {"used_slots_by_target": {}}
                rule = direct.targeted.get_place_rule(getattr(args, "object_name", None))
                plans = direct.targeted.build_targeted_place_plan_variants(
                    demo,
                    None,
                    getattr(demo, "scene_capture_cache_ref", None),
                    rule,
                    place_state_cache,
                    args,
                    T_tcp_obj_override=np.eye(4, dtype=np.float32),
                ) if rule is not None else []
                if plans:
                    predicted_T = np.asarray(plans[0].T_world_obj_desired, dtype=np.float32).reshape(4, 4).copy()
                    demo._jimu_last_predicted_place_T_world_obj = predicted_T.copy()
                    args._jimu_last_predicted_place_T_world_obj = predicted_T.copy()
            except Exception as exc:
                print(f"[jimu-physics] warning: failed to recompute target pose before pinning: {exc}")
        if predicted_T is not None:
            _jimu_pin_active_object_to_pose(demo, predicted_T)
            _jimu_set_real_piece_visual(getattr(getattr(demo, "base_env", None), "obj", None))
            _jimu_update_frozen_active_object_pose(demo, predicted_T)
            demo._scene_cache_placed_object_world_pose = predicted_T.copy()
            direct.targeted.base.update_attached_box_visual(demo, visible=False)
            direct.targeted.base.sync_planner_qpos_from_demo(demo)
            print(
                "[jimu-physics] debug-pinned released active object at target pose with gravity disabled: "
                f"world translation={np.round(predicted_T[:3, 3], 6).tolist()}"
            )
            return predicted_T
        print("[jimu-physics] gravity disabled but no predicted target pose is available; falling back to normal settle")
    return _ORIGINAL_SETTLE_RELEASED_ACTIVE_OBJECT_FOR_SCENE_CACHE(demo, args)


def _jimu_materialize_released_piece_before_clearance(demo, args, T_world_obj: np.ndarray) -> None:
    normalized = direct.curobo_wrapper.normalize_object_name(getattr(args, "object_name", None))
    if normalized is None:
        return
    early_roles = set(getattr(demo, "_jimu_early_placed_copy_roles", set()) or set())
    if normalized in early_roles:
        return
    T_world_obj = np.asarray(T_world_obj, dtype=np.float32).reshape(4, 4).copy()
    actor = _jimu_build_placed_copy_actor(demo, normalized, args, T_world_obj)
    if actor is None:
        return
    registry = direct._single_scene_registry(demo)
    registry[normalized] = {
        "object_name": normalized,
        "actor": actor,
        "actor_name": f"scene_obstacle_{normalized}",
        "planner_actor_name": f"scene_obstacle_{normalized}",
        "object_args": args,
        "placed_copy_actor": True,
    }
    demo._single_scene_object_registry = registry
    scene_capture_cache = getattr(demo, "scene_capture_cache_ref", None)
    objects = scene_capture_cache.setdefault("objects", {}) if isinstance(scene_capture_cache, dict) else {}
    entry = objects.setdefault(normalized, {}) if isinstance(objects, dict) else {}
    if isinstance(entry, dict):
        entry["object_name"] = normalized
        entry["T_world_obj"] = T_world_obj.copy()
        entry["placed"] = True
    demo._scene_cache_placed_object_world_pose = T_world_obj.copy()
    demo._attached_box_visual_visible = False
    demo._attached_object_visual_active = False
    direct.targeted.base.update_attached_box_visual(demo, visible=False)
    moved = _jimu_move_active_source_actor_to_template(
        demo,
        scene_capture_cache,
        reason=f"release materialization for {normalized}",
    )
    demo._scene_cache_placed_object_world_pose = T_world_obj.copy()
    if isinstance(entry, dict):
        entry["T_world_obj"] = T_world_obj.copy()
        entry["placed"] = True
    early_roles.add(normalized)
    demo._jimu_early_placed_copy_roles = early_roles
    _jimu_hide_goal_preview_role_if_complete(demo, args, normalized, T_world_obj, reason="release_materialized")
    _jimu_hide_release_visual_residue(demo, args, reason=f"release_materialized:{normalized}")
    print(
        f"[jimu-source-stack] materialized released piece before clearance for {normalized}: "
        f"world translation={np.round(T_world_obj[:3, 3], 6).tolist()}, moved_source={bool(moved)}"
    )


def _jimu_release_scan_normalize_role(value: Any) -> str | None:
    role = direct.curobo_wrapper.normalize_object_name(value)
    return role if role else None


def _jimu_debug_release_scan_enabled(args: argparse.Namespace | None, placed_role: str | None) -> bool:
    target_role = _jimu_release_scan_normalize_role(getattr(args, "jimu_debug_release_scan_target_role", ""))
    if target_role is None:
        return False
    after_role = _jimu_release_scan_normalize_role(getattr(args, "jimu_debug_release_scan_after_role", ""))
    if after_role is None:
        parent = _JIMU_SECOND_LAYER_PARENT.get(target_role)
        after_role = parent if parent is not None else placed_role
    return placed_role is not None and placed_role == after_role


def _jimu_scan_pose_key(T: np.ndarray) -> tuple[float, ...]:
    return tuple(np.round(np.asarray(T, dtype=np.float32).reshape(4, 4).reshape(-1), 5).tolist())


def _jimu_build_release_scan_tcp_poses(T_world_obj_goal: np.ndarray, dims: np.ndarray) -> list[dict]:
    T_world_obj_goal = np.asarray(T_world_obj_goal, dtype=np.float32).reshape(4, 4)
    dims = np.asarray(dims, dtype=np.float32).reshape(3)
    thickness_idx = int(np.argmin(dims))
    height_idx = int(np.argmax(dims))
    width_candidates = [idx for idx in range(3) if idx not in {thickness_idx, height_idx}]
    width_idx = int(width_candidates[0] if width_candidates else 0)
    half = (dims * 0.5).astype(np.float32)
    R_goal = T_world_obj_goal[:3, :3].astype(np.float32)
    p_goal = T_world_obj_goal[:3, 3].astype(np.float32)
    width_axis = direct._normalize(R_goal[:, width_idx])
    thickness_axis = direct._normalize(R_goal[:, thickness_idx])
    height_axis = direct._normalize(R_goal[:, height_idx])
    world_up = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
    if width_axis is None or thickness_axis is None or height_axis is None:
        return []
    if float(np.dot(height_axis, world_up)) < 0.0:
        height_axis = -height_axis

    width_span = max(float(half[width_idx]) - 0.003, 0.0)
    width_offsets = [
        float(v)
        for v in (-0.034, -0.024, -0.012, 0.0, 0.012, 0.024, 0.034)
        if abs(float(v)) <= width_span + 1e-6
    ] or [0.0]
    apex_down_offsets = [
        float(v)
        for v in (0.020, 0.035, 0.050, 0.065, 0.080, 0.100, 0.115)
        if float(v) <= max(float(dims[height_idx]) - 0.008, 0.010)
    ]
    tcp_up_offsets = [0.015, 0.030, 0.045, 0.060, 0.080, 0.100]
    standoffs = [0.006, 0.012, 0.018, 0.024, 0.032, 0.045, 0.060]
    face_offsets = [-float(half[thickness_idx]), 0.0, float(half[thickness_idx])]

    poses: list[dict] = []
    seen: set[tuple[float, ...]] = set()

    def local_point(width_offset: float, thickness_offset: float, apex_down: float) -> np.ndarray:
        p = np.zeros(3, dtype=np.float32)
        p[width_idx] = float(width_offset)
        p[thickness_idx] = float(thickness_offset)
        p[height_idx] = float(half[height_idx] - float(apex_down))
        return p

    def add_pose(label: str, tcp_p: np.ndarray, approach_axis: np.ndarray, closing_axis: np.ndarray, meta: dict) -> None:
        pose = direct._pose_from_approach_and_closing(tcp_p, approach_axis, closing_axis)
        if pose is None:
            return
        T = direct._pose_to_matrix_from_pose_obj(pose).astype(np.float32)
        key = _jimu_scan_pose_key(T)
        if key in seen:
            return
        seen.add(key)
        item = {
            "label": label,
            "pose": pose,
            "tcp_position": T[:3, 3].astype(float).tolist(),
            "approach_axis": T[:3, 2].astype(float).tolist(),
            "closing_axis": T[:3, 1].astype(float).tolist(),
        }
        item.update(meta)
        poses.append(item)

    for apex_down in apex_down_offsets:
        for width_offset in width_offsets:
            for thickness_offset in face_offsets:
                contact = (R_goal @ local_point(width_offset, thickness_offset, apex_down) + p_goal).astype(np.float32)
                for tcp_up in tcp_up_offsets:
                    tcp_p = (contact + world_up * float(tcp_up)).astype(np.float32)
                    for closing_label, closing_axis in (
                        ("close_thickness", thickness_axis),
                        ("close_thickness_flip", -thickness_axis),
                        ("close_width", width_axis),
                        ("close_width_flip", -width_axis),
                    ):
                        add_pose(
                            (
                                "scan_topdown"
                                f"_down{int(round(apex_down * 1000.0))}mm"
                                f"_w{int(round(width_offset * 1000.0)):+d}mm"
                                f"_t{int(round(thickness_offset * 1000.0)):+d}mm"
                                f"_up{int(round(tcp_up * 1000.0))}mm"
                                f"_{closing_label}"
                            ),
                            tcp_p,
                            -world_up,
                            closing_axis,
                            {"family": "topdown", "apex_down_m": apex_down, "width_offset_m": width_offset},
                        )

    for normal_sign in (-1.0, 1.0):
        outward_axis = thickness_axis * float(normal_sign)
        approach_axis = -outward_axis
        thickness_offset = float(normal_sign) * float(half[thickness_idx])
        for apex_down in apex_down_offsets:
            for width_offset in width_offsets:
                contact = (R_goal @ local_point(width_offset, thickness_offset, apex_down) + p_goal).astype(np.float32)
                for standoff in standoffs:
                    tcp_p = (contact + outward_axis * float(standoff)).astype(np.float32)
                    for closing_label, closing_axis in (
                        ("close_height", height_axis),
                        ("close_width", width_axis),
                        ("close_width_flip", -width_axis),
                    ):
                        add_pose(
                            (
                                "scan_face_side"
                                f"_{'pos' if normal_sign > 0.0 else 'neg'}"
                                f"_down{int(round(apex_down * 1000.0))}mm"
                                f"_w{int(round(width_offset * 1000.0)):+d}mm"
                                f"_stand{int(round(standoff * 1000.0))}mm"
                                f"_{closing_label}"
                            ),
                            tcp_p,
                            approach_axis,
                            closing_axis,
                            {"family": "face_side", "apex_down_m": apex_down, "width_offset_m": width_offset},
                        )

    for width_sign in (-1.0, 1.0):
        edge_axis = width_axis * float(width_sign)
        approach_axis = edge_axis
        width_offset = float(width_sign) * float(half[width_idx])
        for apex_down in apex_down_offsets:
            for thickness_offset in face_offsets:
                contact = (R_goal @ local_point(width_offset, thickness_offset, apex_down) + p_goal).astype(np.float32)
                for standoff in standoffs:
                    tcp_p = (contact - edge_axis * float(standoff)).astype(np.float32)
                    add_pose(
                        (
                            "scan_edge_side"
                            f"_{'pos' if width_sign > 0.0 else 'neg'}"
                            f"_down{int(round(apex_down * 1000.0))}mm"
                            f"_t{int(round(thickness_offset * 1000.0)):+d}mm"
                            f"_stand{int(round(standoff * 1000.0))}mm"
                            "_close_thickness"
                        ),
                        tcp_p,
                        approach_axis,
                        thickness_axis,
                        {"family": "edge_side", "apex_down_m": apex_down, "thickness_offset_m": thickness_offset},
                    )

    oblique_sources = (
        ("face_pos_down", -thickness_axis + -world_up),
        ("face_neg_down", thickness_axis + -world_up),
        ("width_pos_down", width_axis + -world_up),
        ("width_neg_down", -width_axis + -world_up),
    )
    for oblique_label, approach_axis_raw in oblique_sources:
        approach_axis = direct._normalize(approach_axis_raw)
        if approach_axis is None:
            continue
        for apex_down in apex_down_offsets:
            for width_offset in width_offsets:
                contact = (R_goal @ local_point(width_offset, 0.0, apex_down) + p_goal).astype(np.float32)
                for standoff in (0.018, 0.032, 0.050):
                    tcp_p = (contact - approach_axis * float(standoff)).astype(np.float32)
                    for closing_label, closing_axis in (
                        ("close_thickness", thickness_axis),
                        ("close_width", width_axis),
                    ):
                        add_pose(
                            (
                                "scan_oblique"
                                f"_{oblique_label}"
                                f"_down{int(round(apex_down * 1000.0))}mm"
                                f"_w{int(round(width_offset * 1000.0)):+d}mm"
                                f"_stand{int(round(standoff * 1000.0))}mm"
                                f"_{closing_label}"
                            ),
                            tcp_p,
                            approach_axis,
                            closing_axis,
                            {"family": "oblique", "apex_down_m": apex_down, "width_offset_m": width_offset},
                        )
    return poses


def _jimu_debug_scan_release_ik_after_cache(demo, object_args: argparse.Namespace, placed_role: str) -> None:
    if bool(getattr(demo, "_jimu_debug_release_scan_done", False)):
        return
    if not _jimu_debug_release_scan_enabled(object_args, placed_role):
        return
    target_role = _jimu_release_scan_normalize_role(getattr(object_args, "jimu_debug_release_scan_target_role", ""))
    if target_role is None:
        return
    demo._jimu_debug_release_scan_done = True
    scan_args = argparse.Namespace(**vars(object_args).copy())
    try:
        scan_args, _ = direct.targeted.base.make_cycle_args(scan_args, target_role)
    except Exception:
        scan_args.object_name = target_role
    scan_args._targeted_place_state_cache = getattr(object_args, "_targeted_place_state_cache", None)
    scan_args.selected_obstacle_object_names = list(getattr(object_args, "selected_obstacle_object_names", []) or [])
    scan_args.required_scene_object_names = list(getattr(object_args, "required_scene_object_names", []) or [])
    T_goal = _jimu_goal_pose_for_role(demo, scan_args, target_role)
    if T_goal is None:
        print(f"[jimu-release-scan] skipped: target goal pose unavailable for {target_role}")
        return
    dims = _load_scaled_jimu_triangle_extents() if _jimu_is_triangle_second_layer_role(scan_args, target_role) else _load_scaled_jimu_extents()
    goal_variants: list[tuple[str, np.ndarray]] = [("goal", np.asarray(T_goal, dtype=np.float32).reshape(4, 4))]
    if _jimu_is_triangle_second_layer_role(scan_args, target_role):
        thickness_idx = int(np.argmin(dims))
        height_idx = int(np.argmax(dims))
        R_local_height_180 = np.eye(4, dtype=np.float32)
        for axis_idx in range(3):
            if int(axis_idx) != int(height_idx):
                R_local_height_180[int(axis_idx), int(axis_idx)] = -1.0
        goal_variants.insert(0, ("height_axis_180", (goal_variants[0][1] @ R_local_height_180).astype(np.float32)))

    candidates: list[dict] = []
    seen: set[tuple[float, ...]] = set()
    for goal_label, T_variant in goal_variants:
        for item in _jimu_build_release_scan_tcp_poses(T_variant, dims):
            pose = item.get("pose")
            if pose is None:
                continue
            key = _jimu_scan_pose_key(direct._pose_to_matrix_from_pose_obj(pose))
            if key in seen:
                continue
            seen.add(key)
            item = dict(item)
            item["goal_variant"] = goal_label
            item["label"] = f"{goal_label}_{item['label']}"
            candidates.append(item)
    max_candidates = int(getattr(object_args, "jimu_debug_release_scan_max_candidates", 0) or 0)
    if max_candidates > 0 and len(candidates) > max_candidates:
        candidates = candidates[:max_candidates]
    if not candidates:
        print(f"[jimu-release-scan] no TCP scan candidates generated for {target_role}")
        return

    planner = direct._get_or_create_curobo_planner_serialized(scan_args)
    planner._jimu_strict_gripper_world_collision = bool(
        getattr(
            scan_args,
            "jimu_strict_gripper_world_collision",
            getattr(scan_args, "jimu_strict_final_contact_gripper_collision", False),
        )
    )
    planner._jimu_strict_attached_object_world_collision = bool(
        getattr(scan_args, "jimu_strict_attached_object_world_collision", False)
    )
    if getattr(planner, "attached_object_active", False):
        planner.detach_object_from_robot()
    direct._refresh_curobo_world(
        planner,
        demo,
        scan_args,
        label=f"jimu_release_scan_{target_role}",
        include_active_object=False,
        include_table=False,
    )
    start_q = np.asarray(demo.current_arm_qpos(), dtype=np.float32).reshape(-1)[:7]
    ee_link_name = str(getattr(planner.config, "ee_link", "gripper_tcp"))
    curobo_poses = [
        direct._convert_demo_tcp_pose_to_curobo_ee_pose(demo, item["pose"], ee_link_name=ee_link_name)
        for item in candidates
    ]
    ik_seeds = int(getattr(scan_args, "fast_chain_ik_seeds", 32) or 0)
    if ik_seeds <= 0:
        ik_seeds = int(getattr(scan_args, "curobo_num_ik_seeds", 64) or 64)

    def run_pass(pass_label: str, disabled_links: list[str]) -> tuple[list[dict], dict[str, int]]:
        disabled = direct._set_world_collision_for_links(
            planner,
            disabled_links,
            enabled=False,
            label=f"jimu_release_scan_{target_role}_{pass_label}",
        )
        try:
            results = direct._profile_fast_chain_solve_batch_start_goal_ik(
                scan_args,
                planner,
                [start_q for _ in curobo_poses],
                curobo_poses,
                num_seeds=ik_seeds,
            )
        finally:
            direct._set_world_collision_for_links(
                planner,
                disabled,
                enabled=True,
                label=f"jimu_release_scan_{target_role}_{pass_label}",
            )
        successes: list[dict] = []
        status_counts: dict[str, int] = {}
        for item, result in zip(candidates, results):
            status = str(getattr(result, "status", "UNKNOWN") or "UNKNOWN")
            status_counts[status] = int(status_counts.get(status, 0)) + 1
            if bool(getattr(result, "success", False)) and getattr(result, "goal_joint", None) is not None:
                pos_err, rot_err = direct._ik_debug_errors(result)
                success_item = {k: v for k, v in item.items() if k != "pose"}
                success_item["ik_pos_error"] = float(pos_err)
                success_item["ik_rot_error"] = float(rot_err)
                success_item["q_release"] = np.asarray(result.goal_joint, dtype=np.float32).reshape(-1)[:7].astype(float).tolist()
                successes.append(success_item)
        return successes, status_counts

    strict_disabled = sorted(set(direct._post_grasp_lift_disabled_world_links(planner, []) or []) | {"attached_object"})
    strict_successes, strict_status_counts = run_pass("strict", strict_disabled)
    relaxed_successes: list[dict] = []
    relaxed_status_counts: dict[str, int] = {}
    if bool(getattr(object_args, "jimu_debug_release_scan_relaxed_collision", True)):
        relaxed_links = sorted(
            set(strict_disabled)
            | {
                "gripper_base_link",
                "gripper_Left_1_Link",
                "gripper_Left_Support_Link",
                "gripper_Left_2_Link",
                "gripper_Right_1_Link",
                "gripper_Right_Support_Link",
                "gripper_Right_2_Link",
                "left_pad",
                "right_pad",
            }
        )
        relaxed_successes, relaxed_status_counts = run_pass("relaxed", relaxed_links)

    print(
        f"[jimu-release-scan] after={placed_role} target={target_role} "
        f"strict_success={len(strict_successes)}/{len(candidates)} "
        f"relaxed_success={len(relaxed_successes)}/{len(candidates)}"
    )
    print(f"[jimu-release-scan] strict_statuses={strict_status_counts}")
    if relaxed_status_counts:
        print(f"[jimu-release-scan] relaxed_statuses={relaxed_status_counts}")
    for pass_label, successes in (("strict", strict_successes), ("relaxed", relaxed_successes)):
        if not successes:
            continue
        top = successes[: min(8, len(successes))]
        print(
            f"[jimu-release-scan] {pass_label} first_success_labels="
            f"{[item.get('label') for item in top]}"
        )
        for item in top[:3]:
            print(
                f"[jimu-release-scan] {pass_label} success pose "
                f"label={item.get('label')} p={np.round(item.get('tcp_position'), 5).tolist()} "
                f"approach={np.round(item.get('approach_axis'), 4).tolist()} "
                f"closing={np.round(item.get('closing_axis'), 4).tolist()} "
                f"q={np.round(item.get('q_release'), 4).tolist()}"
            )

    debug_dir = Path(str(getattr(object_args, "debug_dir", "") or ".")).expanduser()
    output_raw = str(getattr(object_args, "jimu_debug_release_scan_output", "") or "").strip()
    output_path = Path(output_raw).expanduser() if output_raw else debug_dir / f"jimu_release_scan_after_{placed_role}_for_{target_role}.json"
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "after_role": placed_role,
            "target_role": target_role,
            "candidate_count": len(candidates),
            "strict_success_count": len(strict_successes),
            "strict_status_counts": strict_status_counts,
            "strict_successes": strict_successes[:50],
            "relaxed_success_count": len(relaxed_successes),
            "relaxed_status_counts": relaxed_status_counts,
            "relaxed_successes": relaxed_successes[:50],
            "start_q": start_q.astype(float).tolist(),
            "target_goal_translation": np.asarray(T_goal, dtype=np.float32).reshape(4, 4)[:3, 3].astype(float).tolist(),
            "triangle_extents_m": np.asarray(dims, dtype=np.float32).astype(float).tolist(),
        }
        output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[jimu-release-scan] wrote {output_path}")
    except Exception as exc:
        print(f"[jimu-release-scan] warning: failed to write scan output: {type(exc).__name__}: {exc}")


def cache_successfully_placed_object_world_pose_jimu_source_stack(demo, object_name: str, object_args) -> None:
    original = _ORIGINAL_CACHE_SUCCESSFULLY_PLACED_OBJECT_WORLD_POSE
    if callable(original):
        original(demo, object_name, object_args)
    if not _is_complex_source_stack_mode(object_args):
        return
    normalized = direct.curobo_wrapper.normalize_object_name(object_name)
    if normalized is None:
        return
    scene_capture_cache = getattr(demo, "scene_capture_cache_ref", None)
    objects = scene_capture_cache.get("objects") if isinstance(scene_capture_cache, dict) else None
    entry = objects.get(normalized) if isinstance(objects, dict) else None
    if not isinstance(entry, dict) or entry.get("T_world_obj") is None:
        return
    try:
        T_world_obj = np.asarray(entry["T_world_obj"], dtype=np.float32).reshape(4, 4)
        early_roles = set(getattr(demo, "_jimu_early_placed_copy_roles", set()) or set())
        if normalized in early_roles:
            entry["placed"] = True
            _jimu_hide_goal_preview_role_if_complete(
                demo,
                object_args,
                normalized,
                T_world_obj,
                reason="early_placed_copy",
                force=True,
            )
            _jimu_hide_release_visual_residue(demo, object_args, reason=f"early_placed_copy:{normalized}")
            print(
                f"[jimu-source-stack] reused early placed copy for {normalized}: "
                f"world translation={np.round(T_world_obj[:3, 3], 6).tolist()}"
            )
            _jimu_consume_refill_inventory_visual(demo, object_args, normalized)
            _jimu_debug_scan_release_ik_after_cache(demo, object_args, normalized)
            return
        if bool(getattr(object_args, "jimu_pin_released_piece_to_goal", False)):
            predicted_T = _jimu_predicted_place_T_world_obj_from_runtime(demo, object_args)
            if predicted_T is not None:
                T_world_obj = predicted_T
                entry["T_world_obj"] = T_world_obj.copy()
                entry["placed"] = True
                print(
                    f"[jimu-source-stack] debug using predicted final pose for {normalized}: "
                    f"world translation={np.round(T_world_obj[:3, 3], 6).tolist()}"
                )
        else:
            entry["placed"] = True
            print(
                f"[jimu-source-stack] using released simulation pose for {normalized}: "
                f"world translation={np.round(T_world_obj[:3, 3], 6).tolist()}"
            )
        actor = _jimu_build_placed_copy_actor(demo, normalized, object_args, T_world_obj)
        if actor is None:
            return
        registry = direct._single_scene_registry(demo)
        registry[normalized] = {
            "object_name": normalized,
            "actor": actor,
            "actor_name": f"scene_obstacle_{normalized}",
            "planner_actor_name": f"scene_obstacle_{normalized}",
            "object_args": object_args,
            "placed_copy_actor": True,
        }
        demo._single_scene_object_registry = registry
        print(
            f"[jimu-source-stack] kept placed copy for {normalized}: "
            f"world translation={np.round(T_world_obj[:3, 3], 6).tolist()}"
        )
        _jimu_consume_refill_inventory_visual(demo, object_args, normalized)
        _jimu_move_active_source_actor_to_template(demo, scene_capture_cache, reason=f"placing {normalized}")
        _jimu_hide_goal_preview_role_if_complete(
            demo,
            object_args,
            normalized,
            T_world_obj,
            reason="placed_copy",
            force=True,
        )
        _jimu_hide_release_visual_residue(demo, object_args, reason=f"placed_copy:{normalized}")
        _jimu_debug_scan_release_ik_after_cache(demo, object_args, normalized)
    except Exception as exc:
        print(f"[jimu-source-stack] warning: failed to keep placed copy for {normalized}: {exc}")


def _parse_role_instance_map(value: Any) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for item in _split_mapping_items(value):
        if ":" not in item and "=" not in item:
            raise ValueError(f"Invalid --jimu-role-instance-map item: {item!r}; use role:index")
        sep = ":" if ":" in item else "="
        role_raw, index_raw = item.split(sep, 1)
        role = direct.curobo_wrapper.normalize_object_name(role_raw)
        if role is None:
            raise ValueError(f"Invalid role in --jimu-role-instance-map: {role_raw!r}")
        mapping[role] = int(index_raw)
    return mapping


def _split_mapping_items(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        raw_items = [value]
    else:
        raw_items = list(value)
    items: list[str] = []
    for item in raw_items:
        for part in str(item).replace(",", " ").split():
            if part:
                items.append(part)
    return items


def _load_scaled_jimu_extents() -> np.ndarray:
    global _JIMU_SCALED_EXTENTS_CACHE
    if _JIMU_SCALED_EXTENTS_CACHE is not None:
        return _JIMU_SCALED_EXTENTS_CACHE.copy()
    candidate_paths: list[tuple[Path, float]] = []
    if PORTABLE_DEFAULT_METRIC_MESH_FILE.exists():
        candidate_paths.append((PORTABLE_DEFAULT_METRIC_MESH_FILE, 1.0))
    if PORTABLE_DEFAULT_MESH_FILE.exists():
        candidate_paths.append((PORTABLE_DEFAULT_MESH_FILE, 0.1))
    try:
        spec = object_specs.get_object_spec(JIMU_PROVIDER_OBJECT_NAME)
        if spec is not None:
            _, sim_scale = object_specs.resolve_object_spec_scales(spec)
            candidate_paths.append((Path(spec.sim_asset_file or spec.mesh_file).expanduser(), float(sim_scale)))
    except Exception as exc:
        print(f"[jimu config] warning: failed to resolve red_jimu_cube spec extents, using fallback candidates: {exc}")
    for mesh_path, sim_scale in candidate_paths:
        if not mesh_path.exists():
            continue
        try:
            loaded = trimesh.load(mesh_path, force="scene")
            bounds = np.asarray(loaded.bounds, dtype=np.float32)
            extents = (bounds[1] - bounds[0]) * float(sim_scale)
            if extents.shape == (3,) and np.all(np.isfinite(extents)) and float(np.min(extents)) > 1e-6:
                _JIMU_SCALED_EXTENTS_CACHE = extents.astype(np.float32)
                return _JIMU_SCALED_EXTENTS_CACHE.copy()
        except Exception as exc:
            print(f"[jimu config] warning: failed to read red_jimu_cube extents from {mesh_path}: {exc}")
    _JIMU_SCALED_EXTENTS_CACHE = DEFAULT_JIMU_MESH_EXTENTS_M.copy()
    return _JIMU_SCALED_EXTENTS_CACHE.copy()


def _load_scaled_jimu_triangle_extents() -> np.ndarray:
    global _JIMU_TRIANGLE_SCALED_EXTENTS_CACHE
    if _JIMU_TRIANGLE_SCALED_EXTENTS_CACHE is not None:
        return _JIMU_TRIANGLE_SCALED_EXTENTS_CACHE.copy()
    try:
        spec = object_specs.get_object_spec("red_triangle_front")
        if spec is not None:
            _, sim_scale = object_specs.resolve_object_spec_scales(spec)
            mesh_path = Path(spec.sim_asset_file or spec.mesh_file).expanduser()
            if mesh_path.exists():
                loaded = trimesh.load(mesh_path, force="scene")
                bounds = np.asarray(loaded.bounds, dtype=np.float32)
                extents = (bounds[1] - bounds[0]) * float(sim_scale)
                if extents.shape == (3,) and np.all(np.isfinite(extents)) and float(np.min(extents)) > 1e-6:
                    _JIMU_TRIANGLE_SCALED_EXTENTS_CACHE = extents.astype(np.float32)
                    return _JIMU_TRIANGLE_SCALED_EXTENTS_CACHE.copy()
    except Exception as exc:
        print(f"[jimu config] warning: failed to resolve red_triangle extents, using fallback: {exc}")
    _JIMU_TRIANGLE_SCALED_EXTENTS_CACHE = DEFAULT_JIMU_TRIANGLE_EXTENTS_M.copy()
    return _JIMU_TRIANGLE_SCALED_EXTENTS_CACHE.copy()


def _jimu_object_spec_asset_file_and_scale(spec: object_specs.ObjectSpec | None) -> tuple[str, float] | None:
    if spec is None:
        return None
    _, sim_scale = object_specs.resolve_object_spec_scales(spec)
    asset_file = str(Path(spec.sim_asset_file or spec.mesh_file).expanduser())
    return asset_file, float(sim_scale)


def _load_scaled_jimu_extents_for_spec(
    spec: object_specs.ObjectSpec | None,
    *,
    fallback: np.ndarray,
    cache_key_prefix: str,
) -> np.ndarray:
    try:
        resolved = _jimu_object_spec_asset_file_and_scale(spec)
        if resolved is not None:
            asset_file, sim_scale = resolved
            mesh_path = Path(asset_file).expanduser()
            stat = mesh_path.stat()
            cache_key = f"{cache_key_prefix}|{mesh_path.resolve()}|{sim_scale:.9g}|{int(stat.st_mtime_ns)}|{int(stat.st_size)}"
            cached = _JIMU_ROLE_SCALED_EXTENTS_CACHE.get(cache_key)
            if cached is not None:
                return cached.copy()
            extents = direct.targeted.base.get_asset_box_size(str(mesh_path), sim_scale).astype(np.float32)
            if extents.shape == (3,) and np.all(np.isfinite(extents)) and float(np.min(extents)) > 1e-6:
                _JIMU_ROLE_SCALED_EXTENTS_CACHE[cache_key] = extents.astype(np.float32)
                return extents.astype(np.float32).copy()
    except Exception as exc:
        name = getattr(spec, "name", cache_key_prefix)
        print(f"[jimu config] warning: failed to resolve extents for {name}, using fallback: {exc}")
    return np.asarray(fallback, dtype=np.float32).reshape(3).copy()


def _load_scaled_jimu_role_extents(role: str | None) -> np.ndarray:
    normalized = object_specs.normalize_object_name(role)
    if normalized is None:
        return _load_scaled_jimu_extents()
    spec = object_specs.get_object_spec(normalized)
    fallback = _load_scaled_jimu_extents()
    if spec is not None and "triangle" in str(spec.name).lower():
        fallback = _load_scaled_jimu_triangle_extents()
    return _load_scaled_jimu_extents_for_spec(spec, fallback=fallback, cache_key_prefix=normalized)


def _jimu_mesh_file_override(args: argparse.Namespace | None = None) -> str | None:
    raw = str(getattr(args, "jimu_mesh_file", "") if args is not None else "").strip()
    if raw:
        return str(Path(raw).expanduser())
    if PORTABLE_DEFAULT_METRIC_MESH_FILE.exists():
        return str(PORTABLE_DEFAULT_METRIC_MESH_FILE)
    if PORTABLE_DEFAULT_MESH_FILE.exists():
        return str(PORTABLE_DEFAULT_MESH_FILE)
    return None


def _jimu_mesh_default_scale(mesh_file: str | None) -> float:
    if not mesh_file:
        return 0.1
    path = Path(str(mesh_file)).expanduser()
    try:
        loaded = trimesh.load(path, force="scene")
        bounds = np.asarray(loaded.bounds, dtype=np.float32)
        extents = bounds[1] - bounds[0]
        if extents.shape == (3,) and np.all(np.isfinite(extents)) and float(np.max(extents)) < 0.2:
            return 1.0
    except Exception:
        pass
    return 0.1


def _rpy_deg_from_matrix(rotation: np.ndarray) -> tuple[float, float, float]:
    roll, pitch, yaw = mat2euler(np.asarray(rotation, dtype=np.float64).reshape(3, 3), axes="sxyz")
    values = np.rad2deg([roll, pitch, yaw])
    return tuple(float(v) for v in values)


def _normalize_vec(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray | None:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size != 3:
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= eps:
        return None
    return (arr / norm).astype(np.float32)


def _horizontal_axis(vec: np.ndarray, *, snap_cardinal: bool) -> np.ndarray | None:
    arr = np.asarray(vec, dtype=np.float32).reshape(3).copy()
    arr[2] = 0.0
    axis = _normalize_vec(arr)
    if axis is None:
        return None
    if not snap_cardinal:
        return axis
    cardinals = (
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
        np.array([-1.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 1.0, 0.0], dtype=np.float32),
        np.array([0.0, -1.0, 0.0], dtype=np.float32),
    )
    return max(cardinals, key=lambda candidate: float(np.dot(axis, candidate))).copy()


def _rotation_from_xy_z(x_axis: np.ndarray, y_axis: np.ndarray, z_axis: np.ndarray) -> np.ndarray:
    x = _normalize_vec(x_axis)
    y = _normalize_vec(y_axis)
    z = _normalize_vec(z_axis)
    if x is None or y is None or z is None:
        raise ValueError("cannot construct Jimu canonical frame from degenerate axis")
    R = np.column_stack([x, y, z]).astype(np.float32)
    if float(np.linalg.det(R)) < 0.0:
        x = -x
        R = np.column_stack([x, y, z]).astype(np.float32)
    return R


def _raw_camera_pose_from_base_pose(args: argparse.Namespace, T_base_cam: np.ndarray, T_base_obj: np.ndarray) -> np.ndarray:
    T_base_cam = np.asarray(T_base_cam, dtype=np.float32).reshape(4, 4)
    T_base_obj = np.asarray(T_base_obj, dtype=np.float32).reshape(4, 4)
    inv_fix = np.linalg.inv(_jimu_cad_to_sim_local_fix(args)).astype(np.float32)
    if bool(getattr(args, "use_direct_camera_extrinsic", False)):
        T_cam_obj_fixed = np.linalg.inv(T_base_cam).astype(np.float32) @ T_base_obj
    else:
        T_cam_obj_fixed = T_base_cam @ T_base_obj
    return (T_cam_obj_fixed @ inv_fix).astype(np.float32)


def _canonical_jimu_base_pose(
    role: str,
    T_base_obj: np.ndarray,
    *,
    floor_T_base_obj: np.ndarray | None,
    args: argparse.Namespace,
) -> np.ndarray:
    T_base_obj = np.asarray(T_base_obj, dtype=np.float32).reshape(4, 4)
    out = np.eye(4, dtype=np.float32)
    out[:3, 3] = T_base_obj[:3, 3]
    snap_cardinal = bool(getattr(args, "jimu_canonical_snap_cardinal", True))
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    if role == JIMU_FLOOR_ROLE:
        x_axis = _horizontal_axis(T_base_obj[:3, 0], snap_cardinal=snap_cardinal)
        if x_axis is None:
            x_axis = _horizontal_axis(T_base_obj[:3, 2], snap_cardinal=snap_cardinal)
        if x_axis is None:
            x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        y_axis = world_up
        z_axis = _normalize_vec(np.cross(x_axis, y_axis))
        if z_axis is None:
            z_axis = np.array([0.0, -1.0, 0.0], dtype=np.float32)
        out[:3, :3] = _rotation_from_xy_z(x_axis, y_axis, z_axis)
        return out

    y_axis = _horizontal_axis(T_base_obj[:3, 1], snap_cardinal=snap_cardinal)
    if y_axis is None:
        best_axis = None
        best_score = -float("inf")
        for axis_idx in (0, 1, 2):
            axis = _horizontal_axis(T_base_obj[:3, axis_idx], snap_cardinal=snap_cardinal)
            if axis is None:
                continue
            score = 1.0 - abs(float(T_base_obj[2, axis_idx]))
            if score > best_score:
                best_score = score
                best_axis = axis
        y_axis = best_axis
    if y_axis is None and floor_T_base_obj is not None:
        floor_p = np.asarray(floor_T_base_obj, dtype=np.float32).reshape(4, 4)[:3, 3]
        y_axis = _horizontal_axis(T_base_obj[:3, 3] - floor_p, snap_cardinal=snap_cardinal)
    if y_axis is None:
        y_axis = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    z_axis = world_up
    x_axis = _normalize_vec(np.cross(y_axis, z_axis))
    if x_axis is None:
        x_axis = np.array([0.0, -1.0, 0.0], dtype=np.float32)
    y_axis = _normalize_vec(np.cross(z_axis, x_axis))
    if y_axis is None:
        y_axis = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    out[:3, :3] = _rotation_from_xy_z(x_axis, y_axis, z_axis)
    return out


def _canonicalize_jimu_result_item(
    item: dict,
    role: str,
    args: argparse.Namespace,
    T_base_cam: np.ndarray,
    *,
    floor_T_base_obj: np.ndarray | None,
) -> tuple[dict, np.ndarray]:
    corrected = copy.deepcopy(item)
    T_cam_obj = np.asarray(corrected["T_cam_obj"], dtype=np.float32).reshape(4, 4)
    T_base_before = _map_cam_pose_to_base_for_assignment(args, T_base_cam, T_cam_obj)
    if not bool(getattr(args, "jimu_canonicalize_local_frames", True)):
        return corrected, T_base_before
    T_base_after = _canonical_jimu_base_pose(
        role,
        T_base_before,
        floor_T_base_obj=floor_T_base_obj,
        args=args,
    )
    corrected["T_cam_obj"] = _raw_camera_pose_from_base_pose(args, T_base_cam, T_base_after)
    corrected["jimu_canonical_frame_applied"] = True
    corrected["jimu_canonical_axis_dot_base_z_before"] = T_base_before[2, :3].astype(float).tolist()
    corrected["jimu_canonical_axis_dot_base_z_after"] = T_base_after[2, :3].astype(float).tolist()
    corrected["jimu_canonical_base_translation"] = T_base_after[:3, 3].astype(float).tolist()
    print(
        f"[jimu-sam6d] canonicalized {role} local frame: "
        f"axis_z_before={np.round(T_base_before[2, :3], 3).tolist()} "
        f"axis_z_after={np.round(T_base_after[2, :3], 3).tolist()}"
    )
    return corrected, T_base_after


def _jimu_symmetry_degrees(args: argparse.Namespace) -> list[float]:
    raw_values = list(getattr(args, "jimu_place_symmetry_deg", [0.0, 90.0, 180.0, 270.0]) or [])
    values: list[float] = []
    seen: set[int] = set()
    for value in raw_values:
        deg = ((float(value) + 180.0) % 360.0) - 180.0
        if abs(deg + 180.0) <= 1e-6:
            deg = 180.0
        bucket = int(round(deg))
        if bucket in seen:
            continue
        seen.add(bucket)
        values.append(float(deg))
    return values or [0.0]


def _jimu_wall_local_pose_specs() -> dict[str, place_rules.LocalPoseSpec]:
    # The red_jimu_cube mesh uses local Y as the thin axis. In the floor frame,
    # local Y is the floor normal, local X/Z span the plate.
    extents = _load_scaled_jimu_extents()
    half_x = float(extents[0] * 0.5)
    half_thick = float(extents[1] * 0.5)
    half_z = float(extents[2] * 0.5)
    side_clearance = float(_JIMU_WALL_SIDE_CLEARANCE_M)
    bottom_clearance = float(_JIMU_WALL_BOTTOM_CLEARANCE_M)

    floor_lower_y = -half_thick
    wall_center_y = floor_lower_y + bottom_clearance + half_z
    x_offset = half_x + half_thick + side_clearance
    z_offset = half_z + half_thick + side_clearance

    rotations = {
        "right_wall": np.column_stack(
            [
                [0.0, 0.0, 1.0],  # object local X along floor +Z
                [1.0, 0.0, 0.0],  # object local Y/thickness outward
                [0.0, 1.0, 0.0],  # object local Z vertical
            ]
        ),
        "left_wall": np.column_stack(
            [
                [0.0, 0.0, -1.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        ),
        "back_wall": np.column_stack(
            [
                [-1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
            ]
        ),
        "front_wall": np.column_stack(
            [
                [1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0],
                [0.0, 1.0, 0.0],
            ]
        ),
    }
    positions = {
        "right_wall": (x_offset, wall_center_y, 0.0),
        "left_wall": (-x_offset, wall_center_y, 0.0),
        "back_wall": (0.0, wall_center_y, z_offset),
        "front_wall": (0.0, wall_center_y, -z_offset),
    }
    return {
        role: place_rules.LocalPoseSpec(
            position=tuple(float(v) for v in positions[role]),
            rpy_deg=_rpy_deg_from_matrix(rotations[role]),
        )
        for role in JIMU_FIRST_LAYER_ROLES
    }


def _translate_local_pose(
    pose: place_rules.LocalPoseSpec,
    dx: float = 0.0,
    dy: float = 0.0,
    dz: float = 0.0,
) -> place_rules.LocalPoseSpec:
    return place_rules.LocalPoseSpec(
        position=(
            float(pose.position[0] + dx),
            float(pose.position[1] + dy),
            float(pose.position[2] + dz),
        ),
        rpy_deg=pose.rpy_deg,
    )


def _role_name(prefix: str, layer: int, side: str) -> str:
    return f"{prefix}_l{int(layer)}_{side}"


def _room_floor_role_name(structure_name: str, room_index: int) -> str:
    if int(room_index) <= 1:
        return JIMU_FLOOR_ROLE
    return f"{_cell_room_prefix(structure_name, room_index)}_floor"


def _room_role_specs(
    room_prefix: str,
    *,
    target_floor_name: str,
    sides: tuple[str, ...],
    layers: int,
    layer_z_gap: float,
) -> dict[str, JimuRoleSpec]:
    base_specs = _jimu_wall_local_pose_specs()
    specs: dict[str, JimuRoleSpec] = {}
    layer_z_gap = float(layer_z_gap)
    stacked_pose = place_rules.LocalPoseSpec(
        position=(0.0, 0.0, layer_z_gap),
        rpy_deg=(0.0, 0.0, 0.0),
    )
    high_stacked_pose = place_rules.LocalPoseSpec(
        position=(0.0, 0.0, layer_z_gap * JIMU_THIRD_LAYER_Z_GAP_SCALE),
        rpy_deg=(0.0, 0.0, 0.0),
    )
    for layer in range(1, int(layers) + 1):
        layer_sides = tuple(sides)
        if layer >= 3 and set(layer_sides) == {"right", "back", "left", "front"}:
            layer_sides = ("front", "left", "back", "right")
        elif layer > 1 and len(layer_sides) == 3:
            layer_sides = tuple(reversed(layer_sides))
        for side in layer_sides:
            base_role = f"{side}_wall"
            target_name = target_floor_name if layer == 1 else _role_name(room_prefix, layer - 1, side)
            role = _role_name(room_prefix, layer, side)
            local_pose = (
                base_specs[base_role]
                if layer == 1
                else high_stacked_pose if layer >= 3 else stacked_pose
            )
            specs[role] = JimuRoleSpec(
                name=role,
                target_name=target_name,
                local_pose=local_pose,
                layer=layer,
            )
    return specs


def _make_structure_from_specs(name: str, specs: dict[str, JimuRoleSpec]) -> JimuStructureSpec:
    ordered = sorted(specs.values(), key=lambda item: (int(item.layer), int(item.order), item.name))
    pick_roles = tuple(item.name for item in ordered)
    scene_roles = (JIMU_FLOOR_ROLE, *pick_roles)
    first_layer_roles = tuple(item.name for item in ordered if int(item.layer) <= 1)
    return JimuStructureSpec(
        name=name,
        pick_roles=pick_roles,
        scene_roles=scene_roles,
        role_specs={item.name: item for item in ordered},
        first_layer_roles=first_layer_roles,
    )


def _jimu_role_phase(spec: JimuRoleSpec) -> tuple[int, int]:
    layer = int(spec.layer)
    if layer <= 0:
        return (0, 0)
    role = str(spec.name).lower()
    if "_wall_shared_" in role:
        kind_rank = 0
    elif role.endswith("_left_l1") or role.endswith("_right_l1") or "_left_l" in role or "_right_l" in role:
        kind_rank = 1
    elif role.endswith("_front_l1") or role.endswith("_back_l1") or "_front_l" in role or "_back_l" in role:
        kind_rank = 2
    else:
        kind_rank = 3
    return (max(layer, 1), kind_rank)


def _jimu_role_target_xy(structure: JimuStructureSpec, role: str, _seen: set[str] | None = None) -> tuple[float, float]:
    if _seen is None:
        _seen = set()
    if role in _seen:
        return (0.0, 0.0)
    _seen.add(role)
    spec = structure.role_specs.get(role)
    if spec is None:
        return (0.0, 0.0)
    if int(spec.layer) >= 2 and spec.target_name in structure.role_specs:
        return _jimu_role_target_xy(structure, spec.target_name, _seen)
    position = tuple(float(v) for v in spec.local_pose.position)
    return (position[0], position[2])


def _jimu_role_kind(spec: JimuRoleSpec) -> str:
    role = str(spec.name).lower()
    if int(spec.layer) <= 0 or "_floor" in role or role == JIMU_FLOOR_ROLE:
        return "floor"
    if "_wall_shared_" in role:
        return "shared_wall"
    if "_wall_ext_" in role:
        return "exterior_wall"
    return "wall"


_JIMU_EXTERIOR_WALL_ROLE_RE = re.compile(
    r"_wall_ext_x(?P<x>[pn]\d+)_z(?P<z>[pn]\d+)_(?P<side>right|back|left|front)_l(?P<level>\d+)$"
)


def _jimu_parse_coord_token(token: str) -> int:
    value = str(token)
    if value.startswith("n"):
        return -int(value[1:])
    if value.startswith("p"):
        return int(value[1:])
    raise ValueError(f"invalid Jimu coordinate token: {token!r}")


def _jimu_parse_exterior_wall_role(role: str) -> tuple[int, tuple[int, int], str] | None:
    match = _JIMU_EXTERIOR_WALL_ROLE_RE.search(str(role))
    if match is None:
        return None
    cell = (_jimu_parse_coord_token(match.group("x")), _jimu_parse_coord_token(match.group("z")))
    return (int(match.group("level")), cell, str(match.group("side")))


def _jimu_access_preserving_dependencies(structure: JimuStructureSpec) -> dict[str, tuple[str, ...]]:
    exterior_by_cell: dict[tuple[int, tuple[int, int]], dict[str, str]] = {}
    for role, spec in structure.role_specs.items():
        if int(spec.layer) <= 0:
            continue
        parsed = _jimu_parse_exterior_wall_role(role)
        if parsed is None:
            continue
        level, cell, side = parsed
        exterior_by_cell.setdefault((level, cell), {})[side] = role

    dependencies: dict[str, list[str]] = {}
    for (level, _cell), side_roles in exterior_by_cell.items():
        x_side_roles = [side_roles[side] for side in ("left", "right") if side in side_roles]
        y_side_roles = [side_roles[side] for side in ("front", "back") if side in side_roles]
        if len(x_side_roles) == 1 and len(y_side_roles) >= 2:
            cap_role = x_side_roles[0]
            for role in y_side_roles:
                dependencies.setdefault(role, []).append(cap_role)
        if len(y_side_roles) == 1 and len(x_side_roles) >= 2:
            cap_role = y_side_roles[0]
            for role in x_side_roles:
                dependencies.setdefault(role, []).append(cap_role)

    exterior_by_row: dict[tuple[int, int], list[tuple[tuple[int, int], dict[str, str]]]] = {}
    for (level, cell), side_roles in exterior_by_cell.items():
        exterior_by_row.setdefault((level, int(cell[1])), []).append((cell, side_roles))
    for (_level, _row_z), items in exterior_by_row.items():
        cap_roles: list[str] = []
        row_face_roles: list[str] = []
        for _cell, side_roles in items:
            x_sides = [side for side in ("left", "right") if side in side_roles]
            y_sides = [side for side in ("front", "back") if side in side_roles]
            if len(x_sides) == 1:
                cap_roles.append(side_roles[x_sides[0]])
            for side in y_sides:
                row_face_roles.append(side_roles[side])
        if not cap_roles or not row_face_roles:
            continue
        for role in row_face_roles:
            for cap_role in cap_roles:
                if cap_role != role:
                    dependencies.setdefault(role, []).append(cap_role)
    return {role: tuple(dict.fromkeys(deps)) for role, deps in dependencies.items()}


def _jimu_build_order_nodes(
    structure: JimuStructureSpec,
    args: argparse.Namespace | None = None,
) -> tuple[build_order.BuildOrderNode, ...]:
    floor_roles = tuple(
        role
        for role in structure.pick_roles
        if int(structure.role_specs[role].layer) <= 0
    )
    access_dependencies = (
        _jimu_access_preserving_dependencies(structure)
        if bool(getattr(args, "jimu_access_preserving_order", True) if args is not None else True)
        else {}
    )
    nodes: list[build_order.BuildOrderNode] = []
    for role in structure.pick_roles:
        spec = structure.role_specs[role]
        phase, kind_rank = _jimu_role_phase(spec)
        deps: list[str] = []
        if spec.target_name in structure.role_specs:
            deps.append(str(spec.target_name))
        if int(spec.layer) == 1:
            deps.extend(floor_role for floor_role in floor_roles if floor_role != role)
        deps.extend(access_dependencies.get(role, ()))
        dep_tuple = tuple(dict.fromkeys(dep for dep in deps if dep != role))
        nodes.append(
            build_order.BuildOrderNode(
                role=role,
                layer=int(phase),
                kind=_jimu_role_kind(spec),
                kind_rank=int(kind_rank),
                xy=_jimu_role_target_xy(structure, role),
                dependencies=dep_tuple,
            )
        )
    return tuple(nodes)


def _jimu_build_order_reference_xy(args: argparse.Namespace | None) -> tuple[float, float]:
    explicit = getattr(args, "jimu_build_order_reference_xy", None) if args is not None else None
    if explicit is not None:
        return (float(explicit[0]), float(explicit[1]))
    refill_xy = getattr(args, "jimu_refill_slot_xy", None) if args is not None else None
    if refill_xy is not None:
        return (float(refill_xy[0]), float(refill_xy[1]))
    return (0.0, -0.15)


def _jimu_apply_build_order(structure: JimuStructureSpec, args: argparse.Namespace | None) -> JimuStructureSpec:
    strategy = str(getattr(args, "jimu_build_order", "far_to_near") if args is not None else "far_to_near")
    strategy = strategy.strip().lower().replace("-", "_")
    if structure.name == "four_wall" or strategy in {"as_is", "legacy", "none"}:
        return structure
    reference_xy = _jimu_build_order_reference_xy(args)
    config = build_order.BuildOrderConfig(reference_xy=reference_xy, distance_policy=strategy)
    report = build_order.compute_build_order(
        _jimu_build_order_nodes(structure, args),
        config,
        precompleted={JIMU_FLOOR_ROLE},
    )
    print(build_order.explain_build_order(report, config))
    if not report.ok:
        details = "; ".join(f"{issue.code}: {issue.message}" for issue in report.issues)
        raise ValueError(f"failed to compute Jimu build order for {structure.name}: {details}")
    ordered_roles = report.roles
    first_layer = tuple(role for role in ordered_roles if int(structure.role_specs[role].layer) <= 1)
    print(
        f"[jimu-order] build_order={strategy}, reference_xy={np.round(np.asarray(reference_xy), 4).tolist()}, "
        f"pick_roles={list(ordered_roles)}"
    )
    return JimuStructureSpec(
        name=structure.name,
        pick_roles=ordered_roles,
        scene_roles=(JIMU_FLOOR_ROLE, *ordered_roles),
        role_specs=structure.role_specs,
        first_layer_roles=first_layer,
    )


def _jimu_order_cycle_names_from_active_structure(names: list[str], args: argparse.Namespace | None) -> list[str]:
    strategy = str(getattr(args, "jimu_build_order", "far_to_near") if args is not None else "far_to_near")
    strategy = strategy.strip().lower().replace("-", "_")
    if strategy in {"as_is", "legacy", "none"}:
        return names
    structure = get_active_jimu_structure()
    requested = [direct.curobo_wrapper.normalize_object_name(name) for name in list(names or [])]
    requested = [name for name in requested if name is not None]
    requested_set = set(requested)
    ordered = [role for role in structure.pick_roles if role in requested_set]
    ordered_set = set(ordered)
    ordered.extend(name for name in requested if name not in ordered_set)
    if ordered != requested:
        print(f"[jimu-order] reordered cycle_object_names by active build order: {ordered}")
    return ordered


def _make_four_wall_structure(args: argparse.Namespace | None = None) -> JimuStructureSpec:
    preserve_plan_order = bool(
        getattr(args, "jimu_second_layer_triangle_profile", False) if args is not None else False
    ) or str(getattr(args, "jimu_build_layers", "first") if args is not None else "first").strip().lower() == "two"
    role_order = {role: idx + 1 for idx, role in enumerate(JIMU_PICK_ROLES)} if preserve_plan_order else {}
    first_specs = {
        role: JimuRoleSpec(
            name=role,
            target_name=JIMU_FLOOR_ROLE,
            local_pose=local_pose,
            layer=1,
            order=role_order.get(role, 0),
        )
        for role, local_pose in _jimu_wall_local_pose_specs().items()
    }
    second_specs = {
        role: JimuRoleSpec(
            name=role,
            target_name=_JIMU_SECOND_LAYER_PARENT[role],
            local_pose=local_pose,
            layer=2,
            order=role_order.get(role, 0),
        )
        for role, local_pose in _jimu_second_layer_local_pose_specs(args).items()
    }
    return _make_structure_from_specs("four_wall", {**first_specs, **second_specs})


def _make_center_floor_expanded_roof_structure(args: argparse.Namespace | None = None) -> JimuStructureSpec:
    role_order = 0
    specs: dict[str, JimuRoleSpec] = {}
    extents = _load_scaled_jimu_extents()
    for index, cell in enumerate(CENTER_FLOOR_EXPANSION_CELLS):
        if index == 0:
            continue
        role_order += 1
        role = jimu_structures.floor_role_name(CENTER_FLOOR_EXPANDED_ROOF_PRESET, cell, is_anchor=False)
        center_x, center_z = _cell_center_local(cell, extents)
        specs[role] = JimuRoleSpec(
            name=role,
            target_name=JIMU_FLOOR_ROLE,
            local_pose=place_rules.LocalPoseSpec(
                position=(float(center_x), 0.0, float(center_z)),
                rpy_deg=(0.0, 0.0, 0.0),
            ),
            layer=0,
            order=role_order,
        )
    for role, local_pose in _jimu_wall_local_pose_specs().items():
        role_order += 1
        specs[role] = JimuRoleSpec(
            name=role,
            target_name=JIMU_FLOOR_ROLE,
            local_pose=local_pose,
            layer=1,
            order=role_order,
        )
    for role, local_pose in _jimu_second_layer_local_pose_specs(args).items():
        role_order += 1
        specs[role] = JimuRoleSpec(
            name=role,
            target_name=_JIMU_SECOND_LAYER_PARENT[role],
            local_pose=local_pose,
            layer=2,
            order=role_order,
        )
    return _make_structure_from_specs(CENTER_FLOOR_EXPANDED_ROOF_PRESET, specs)


def _make_two_room_two_layer_structure() -> JimuStructureSpec:
    return _make_two_room_structure(layers=2, name="two_room_two_layer")


def _make_two_room_structure(*, layers: int, name: str) -> JimuStructureSpec:
    return _make_room_grid_structure(name=name, layers=layers, cells=((0, 0), (1, 0)))


def _make_tower_three_layer_structure() -> JimuStructureSpec:
    return _make_tower_structure(layers=3, name="tower_three_layer")


def _make_tower_structure(*, layers: int, name: str) -> JimuStructureSpec:
    return _make_room_grid_structure(name=name, layers=layers, cells=((0, 0),))


def _cell_room_prefix(name: str, room_index: int) -> str:
    return f"{name}_room{int(room_index)}"


def _room_grid_new_sides(cell: tuple[int, int], built_cells: set[tuple[int, int]]) -> tuple[str, ...]:
    return jimu_structures.room_grid_new_sides(cell, built_cells)


def _cell_center_local(cell: tuple[int, int], extents: np.ndarray) -> tuple[float, float]:
    return (-float(cell[0]) * float(extents[0]), float(cell[1]) * float(extents[2]))


def _same_wall_role_at_level(role: str, level: int) -> str:
    prefix, sep, _suffix = str(role).rpartition("_l")
    if not sep:
        raise ValueError(f"wall role has no level suffix: {role!r}")
    return f"{prefix}_l{int(level)}"


def _jimu_wall_pose_for_edge(
    edge: jimu_structures.WallEdge,
    *,
    extents: np.ndarray,
) -> place_rules.LocalPoseSpec:
    base_specs = _jimu_wall_local_pose_specs()
    half_x = float(extents[0] * 0.5)
    half_thick = float(extents[1] * 0.5)
    half_z = float(extents[2] * 0.5)
    side_clearance = float(_JIMU_WALL_SIDE_CLEARANCE_M)
    if edge.kind == "shared":
        cell_a, cell_b = edge.cells
        ax, az = _cell_center_local(cell_a, extents)
        bx, bz = _cell_center_local(cell_b, extents)
        center_x = 0.5 * (ax + bx)
        center_z = 0.5 * (az + bz)
        center_y = half_thick + half_z
        if edge.axis == "x":
            side = "left" if bx < ax else "right"
        else:
            side = "back" if bz > az else "front"
    else:
        (cell,) = edge.cells
        center_x, center_z = _cell_center_local(cell, extents)
        center_y = -half_thick + float(_JIMU_WALL_BOTTOM_CLEARANCE_M) + half_z
        side = str(edge.side)
        if side == "right":
            center_x += half_x + half_thick + side_clearance
        elif side == "left":
            center_x -= half_x + half_thick + side_clearance
        elif side == "back":
            center_z += half_z + half_thick + side_clearance
        elif side == "front":
            center_z -= half_z + half_thick + side_clearance
        else:
            raise ValueError(f"unknown Jimu exterior wall side: {side!r}")
    base_role = f"{side}_wall"
    return place_rules.LocalPoseSpec(
        position=(float(center_x), float(center_y), float(center_z)),
        rpy_deg=base_specs[base_role].rpy_deg,
    )


def _make_room_grid_structure(
    *,
    name: str,
    layers: int,
    cells: tuple[tuple[int, int], ...],
) -> JimuStructureSpec:
    extents = _load_scaled_jimu_extents()
    layer_z_gap = float(extents[2])
    specs: dict[str, JimuRoleSpec] = {}
    order = 0
    graph = jimu_structures.build_assembly_graph(name, layers=layers, cells=cells)
    for floor in graph.floors:
        if floor.is_anchor:
            continue
        order += 1
        center_x, center_z = _cell_center_local(floor.cell, extents)
        specs[floor.role] = JimuRoleSpec(
            name=floor.role,
            target_name=JIMU_FLOOR_ROLE,
            local_pose=place_rules.LocalPoseSpec(
                position=(float(center_x), 0.0, float(center_z)),
                rpy_deg=(0.0, 0.0, 0.0),
            ),
            layer=0,
            order=order,
        )

    for level in range(1, int(graph.layers) + 1):
        for kind in ("shared", "exterior"):
            for edge in graph.walls:
                if int(edge.level) != level or edge.kind != kind:
                    continue
                order += 1
                if level == 1:
                    target_name = JIMU_FLOOR_ROLE
                    local_pose = _jimu_wall_pose_for_edge(edge, extents=extents)
                else:
                    target_name = _same_wall_role_at_level(edge.role, level - 1)
                    local_pose = place_rules.LocalPoseSpec(
                        position=(0.0, 0.0, layer_z_gap if level < 3 else layer_z_gap * JIMU_THIRD_LAYER_Z_GAP_SCALE),
                        rpy_deg=(0.0, 0.0, 0.0),
                    )
                specs[edge.role] = JimuRoleSpec(
                    name=edge.role,
                    target_name=target_name,
                    local_pose=local_pose,
                    layer=level,
                    order=order,
                )
    structure = _make_structure_from_specs(name, specs)
    _validate_jimu_structure_no_duplicate_wall_slots(structure)
    _validate_jimu_structure_wall_clearance(structure)
    return structure


def _validate_jimu_structure_no_duplicate_wall_slots(structure: JimuStructureSpec) -> None:
    seen: dict[tuple[tuple[float, float, float], tuple[float, float, float]], str] = {}
    for name, spec in structure.role_specs.items():
        if int(spec.layer) != 1:
            continue
        anchor_T = _jimu_anchor_local_pose_matrix(structure, spec.target_name)
        T = anchor_T @ _jimu_local_pose_matrix(spec.local_pose)
        pos = tuple(round(float(v), 4) for v in T[:3, 3])
        rpy = tuple(round(float(v), 2) for v in _rpy_deg_from_matrix(T[:3, :3]))
        key = (pos, rpy)
        previous = seen.get(key)
        if previous is not None:
            raise ValueError(f"duplicate first-layer Jimu wall pose in {structure.name}: {previous} and {name}")
        seen[key] = name


def _jimu_local_pose_matrix(pose: place_rules.LocalPoseSpec) -> np.ndarray:
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = euler2mat(*np.deg2rad(np.asarray(pose.rpy_deg, dtype=np.float32)), axes="sxyz").astype(np.float32)
    T[:3, 3] = np.asarray(pose.position, dtype=np.float32).reshape(3)
    return T


def _jimu_anchor_local_pose_matrix(structure: JimuStructureSpec, target_name: str) -> np.ndarray:
    if target_name == JIMU_FLOOR_ROLE:
        return np.eye(4, dtype=np.float32)
    target_spec = structure.role_specs.get(target_name)
    if target_spec is None or int(target_spec.layer) != 0:
        return np.eye(4, dtype=np.float32)
    return _jimu_local_pose_matrix(target_spec.local_pose)


def _jimu_wall_world_aabb_for_spec(structure: JimuStructureSpec, spec: JimuRoleSpec) -> tuple[np.ndarray, np.ndarray] | None:
    if int(spec.layer) != 1:
        return None
    extents = _load_scaled_jimu_extents().astype(np.float32)
    T = _jimu_anchor_local_pose_matrix(structure, spec.target_name) @ _jimu_local_pose_matrix(spec.local_pose)
    corners = []
    for sx in (-0.5, 0.5):
        for sy in (-0.5, 0.5):
            for sz in (-0.5, 0.5):
                local = np.asarray([sx * extents[0], sy * extents[1], sz * extents[2]], dtype=np.float32)
                corners.append((T[:3, :3] @ local) + T[:3, 3])
    pts = np.asarray(corners, dtype=np.float32)
    return np.min(pts, axis=0), np.max(pts, axis=0)


def _validate_jimu_structure_wall_clearance(structure: JimuStructureSpec) -> None:
    boxes: list[tuple[str, np.ndarray, np.ndarray]] = []
    for name, spec in structure.role_specs.items():
        box = _jimu_wall_world_aabb_for_spec(structure, spec)
        if box is None:
            continue
        lo, hi = box
        boxes.append((name, lo, hi))
    tolerance = max(0.002, float(_load_scaled_jimu_extents()[1]) * 1.1)
    for index, (name_a, lo_a, hi_a) in enumerate(boxes):
        for name_b, lo_b, hi_b in boxes[index + 1:]:
            overlap = np.minimum(hi_a, hi_b) - np.maximum(lo_a, lo_b)
            if float(overlap[0]) > tolerance and float(overlap[2]) > tolerance:
                raise ValueError(
                    "overlapping first-layer Jimu wall footprints in "
                    f"{structure.name}: {name_a} and {name_b}, overlap_xz="
                    f"{np.round(overlap[[0, 2]], 5).tolist()}"
                )


def _make_layer_structure_family(preset: str) -> JimuStructureSpec:
    layout = jimu_structures.get_structure_layout(preset)
    return _make_room_grid_structure(name=layout.name, layers=layout.layers, cells=layout.cells)


def get_active_jimu_structure() -> JimuStructureSpec:
    global _ACTIVE_JIMU_STRUCTURE
    if _ACTIVE_JIMU_STRUCTURE is None:
        _ACTIVE_JIMU_STRUCTURE = _make_four_wall_structure()
    return _ACTIVE_JIMU_STRUCTURE


def set_active_jimu_structure(args: argparse.Namespace | None = None) -> JimuStructureSpec:
    global _ACTIVE_JIMU_STRUCTURE, _JIMU_WALL_BOTTOM_CLEARANCE_M, _JIMU_WALL_SIDE_CLEARANCE_M
    _JIMU_WALL_BOTTOM_CLEARANCE_M = float(
        getattr(args, "jimu_wall_bottom_clearance_m", 0.003) if args is not None else 0.003
    )
    _JIMU_WALL_SIDE_CLEARANCE_M = float(
        getattr(args, "jimu_wall_side_clearance_m", 0.0) if args is not None else 0.0
    )
    preset = str(getattr(args, "jimu_structure_preset", "four_wall") if args is not None else "four_wall")
    preset = jimu_structures.normalize_structure_preset(preset)
    if bool(getattr(args, "jimu_center_floor_expanded_roof", False) if args is not None else False):
        structure = _make_center_floor_expanded_roof_structure(args)
    elif preset == CENTER_FLOOR_EXPANDED_ROOF_PRESET:
        structure = _make_center_floor_expanded_roof_structure(args)
    elif preset in {"four_wall", "default", "first_layer", "two_layer"}:
        structure = _make_four_wall_structure(args)
    elif preset == jimu_structures.CUSTOM_ROOM_GRID_PRESET:
        cells = jimu_structures.parse_room_cells(getattr(args, "jimu_custom_room_cells", "0,0"))
        layout = jimu_structures.make_custom_layout(
            name=getattr(args, "jimu_custom_structure_name", jimu_structures.CUSTOM_ROOM_GRID_PRESET),
            layers=int(getattr(args, "jimu_custom_room_layers", 1)),
            cells=cells,
        )
        structure = _make_room_grid_structure(name=layout.name, layers=layout.layers, cells=layout.cells)
    elif jimu_structures.is_layer_structure_preset(preset):
        structure = _make_layer_structure_family(preset)
    elif preset in {"two_room_first_layer", "two_room", "two_rooms", "multi_room"}:
        structure = _make_two_room_structure(layers=1, name="two_room_first_layer")
    elif preset in {"two_room_two_layer", "duplex"}:
        structure = _make_two_room_two_layer_structure()
    elif preset in {"tower_two_layer", "tower"}:
        structure = _make_tower_structure(layers=2, name="tower_two_layer")
    elif preset in {"tower_three_layer", "three_layer", "three_layers"}:
        structure = _make_tower_three_layer_structure()
    else:
        raise ValueError(f"unknown Jimu structure preset: {preset!r}")
    structure = _jimu_apply_build_order(structure, args)
    _ACTIVE_JIMU_STRUCTURE = structure
    return structure


def _jimu_second_layer_local_pose_specs(args: argparse.Namespace | None = None) -> dict[str, place_rules.LocalPoseSpec]:
    extents = _load_scaled_jimu_extents()
    wall_height = float(extents[2])
    child_height = wall_height
    if bool(getattr(args, "jimu_second_layer_triangle_profile", False) if args is not None else False):
        child_height = float(_load_scaled_jimu_triangle_extents()[2])
    z_extra = float(getattr(args, "jimu_second_layer_z_extra", 0.0) if args is not None else 0.0)
    center_offset_z = 0.5 * (wall_height + child_height) + z_extra
    return {
        role: place_rules.LocalPoseSpec(
            position=(0.0, 0.0, center_offset_z),
            rpy_deg=(0.0, 0.0, 0.0),
        )
        for role in JIMU_SECOND_LAYER_ROLES
    }


def _jimu_cad_to_sim_rpy_deg(args: argparse.Namespace | None = None) -> tuple[float, float, float]:
    mode = str(getattr(args, "jimu_cad_to_sim_correction", "none") if args is not None else "none").strip().lower()
    if mode in {"none", "auto", "off", "identity"}:
        return (0.0, 0.0, 0.0)
    raw = str(getattr(args, "jimu_cad_to_sim_local_rpy_deg", "") if args is not None else "").strip()
    if raw:
        values = []
        for part in raw.replace(",", " ").split():
            values.append(float(part))
        if len(values) != 3:
            raise ValueError("--jimu-cad-to-sim-local-rpy-deg must contain exactly 3 values")
        return tuple(float(v) for v in values)
    if mode in {"red_jimu_cube", "red_bricks_cube"}:
        return DEFAULT_JIMU_CAD_TO_SIM_RPY_DEG
    return (0.0, 0.0, 0.0)


def _jimu_cad_to_sim_local_fix(args: argparse.Namespace | None = None) -> np.ndarray:
    rpy = np.asarray(_jimu_cad_to_sim_rpy_deg(args), dtype=np.float32)
    fix = np.eye(4, dtype=np.float32)
    if np.any(np.abs(rpy) > 1e-6):
        fix[:3, :3] = euler2mat(*np.deg2rad(rpy), axes="sxyz").astype(np.float32)
    return fix


def install_jimu_object_specs(args: argparse.Namespace | None = None) -> None:
    base_spec = object_specs.get_object_spec(JIMU_PROVIDER_OBJECT_NAME)
    if base_spec is None:
        raise RuntimeError(f"Missing base object spec: {JIMU_PROVIDER_OBJECT_NAME}")
    triangle_spec = object_specs.get_object_spec("red_triangle_front")
    mesh_file = _jimu_mesh_file_override(args)
    if mesh_file:
        mesh_scale = _jimu_mesh_default_scale(mesh_file)
        base_spec = replace(
            base_spec,
            mesh_file=mesh_file,
            mesh_scale=mesh_scale,
            sim_asset_file=mesh_file,
            sim_asset_scale=mesh_scale,
            real_longest_axis_m=None,
        )
        object_specs.OBJECT_SPECS[JIMU_PROVIDER_OBJECT_NAME] = base_spec
        global _JIMU_SCALED_EXTENTS_CACHE
        _JIMU_SCALED_EXTENTS_CACHE = None
    structure = set_active_jimu_structure(args)
    local_rotation_offset = _jimu_cad_to_sim_rpy_deg(args)
    for role in structure.scene_roles:
        source_spec = base_spec
        grounding_prompt = "small square plastic building block."
        if _jimu_is_triangle_second_layer_role(args, role):
            triangle_name = _jimu_triangle_role_name_for_second_layer(role)
            triangle_spec = object_specs.get_object_spec(triangle_name)
            if triangle_spec is None:
                raise RuntimeError(f"Missing object spec: {triangle_name}")
            source_spec = triangle_spec
            grounding_prompt = "red isosceles triangle building panel."
        object_specs.OBJECT_SPECS[role] = replace(
            source_spec,
            name=role,
            grounding_prompt=grounding_prompt,
            foundationpose_local_rotation_offset_deg=local_rotation_offset,
        )
        object_specs.OBJECT_NAME_ALIASES[role] = role


def install_jimu_place_rules(args: argparse.Namespace | None = None) -> None:
    hover_height = float(getattr(args, "jimu_wall_hover_height", 0.08) if args is not None else 0.08)
    release_retreat_height = float(
        getattr(args, "jimu_wall_release_retreat_height", 0.08) if args is not None else 0.08
    )
    structure = get_active_jimu_structure()
    cycle_names = {
        direct.curobo_wrapper.normalize_object_name(name)
        for name in list(getattr(args, "cycle_object_names", []) or [])
        if args is not None
    }
    if JIMU_FLOOR_ROLE in cycle_names:
        place_rules.PLACE_RULES[JIMU_FLOOR_ROLE] = place_rules.PlaceRule(
            source_object_name=JIMU_FLOOR_ROLE,
            target_object_name=JIMU_FLOOR_ROLE,
            primitive="jimu_relative_pose",
            hover_height=hover_height,
            release_retreat_height=release_retreat_height,
            preserve_long_axis_vertical=False,
            object_pose_local=place_rules.LocalPoseSpec(
                position=(0.0, 0.0, 0.0),
                rpy_deg=(0.0, 0.0, 0.0),
            ),
        )
    for role, spec in structure.role_specs.items():
        layer_hover_height = hover_height
        layer_release_retreat_height = release_retreat_height
        preserve_long_axis_vertical = int(spec.layer) >= 1
        if int(spec.layer) >= 2:
            layer_hover_height = float(getattr(args, "jimu_second_layer_hover_height", hover_height) if args is not None else hover_height)
            layer_release_retreat_height = float(
                getattr(args, "jimu_second_layer_release_retreat_height", release_retreat_height)
                if args is not None
                else release_retreat_height
            )
        place_rules.PLACE_RULES[role] = place_rules.PlaceRule(
            source_object_name=role,
            target_object_name=spec.target_name,
            primitive="jimu_relative_pose",
            hover_height=layer_hover_height,
            release_retreat_height=layer_release_retreat_height,
            preserve_long_axis_vertical=preserve_long_axis_vertical,
            object_pose_local=spec.local_pose,
        )


def install_jimu_runtime_config(args: argparse.Namespace | None = None) -> None:
    install_jimu_object_specs(args)
    install_jimu_place_rules(args)


def _map_cam_pose_to_base_for_assignment(args: argparse.Namespace, T_base_cam: np.ndarray, T_cam_obj: np.ndarray) -> np.ndarray:
    T_base_cam = np.asarray(T_base_cam, dtype=np.float32).reshape(4, 4)
    T_cam_obj = np.asarray(T_cam_obj, dtype=np.float32).reshape(4, 4)
    T_cam_obj = (T_cam_obj @ _jimu_cad_to_sim_local_fix(args)).astype(np.float32)
    if bool(getattr(args, "use_direct_camera_extrinsic", False)):
        return (T_base_cam @ T_cam_obj).astype(np.float32)
    return (np.linalg.inv(T_base_cam).astype(np.float32) @ T_cam_obj).astype(np.float32)


def _candidate_entries(summary: dict, args: argparse.Namespace, T_base_cam: np.ndarray, provider_name: str) -> list[dict]:
    provider_name = direct.curobo_wrapper.normalize_object_name(provider_name) or provider_name
    entries: list[dict] = []
    for fallback_index, item in enumerate(list(summary.get("results") or [])):
        if not isinstance(item, dict) or not bool(item.get("ok", True)) or item.get("T_cam_obj") is None:
            continue
        item_name = direct.curobo_wrapper.normalize_object_name(item.get("object_name"))
        if item_name != provider_name:
            continue
        T_cam_obj = np.asarray(item["T_cam_obj"], dtype=np.float32).reshape(4, 4)
        T_base_obj = _map_cam_pose_to_base_for_assignment(args, T_base_cam, T_cam_obj)
        try:
            sam3_instance_index = int(item.get("sam3_instance_index", fallback_index))
        except Exception:
            sam3_instance_index = int(fallback_index)
        entries.append(
            {
                "fallback_index": int(fallback_index),
                "sam3_instance_index": int(sam3_instance_index),
                "item": item,
                "T_base_obj": T_base_obj,
            }
        )
    return entries


def _find_candidate_by_instance(entries: list[dict], requested_index: int, used_ids: set[int]) -> dict:
    for entry in entries:
        if id(entry) in used_ids:
            continue
        if int(entry["sam3_instance_index"]) == int(requested_index):
            return entry
    for entry in entries:
        if id(entry) in used_ids:
            continue
        if int(entry["fallback_index"]) == int(requested_index):
            return entry
    raise RuntimeError(f"SAM6D result instance {requested_index} is not available")


def _select_floor_candidate(entries: list[dict], args: argparse.Namespace, used_ids: set[int]) -> tuple[dict, dict]:
    available = [entry for entry in entries if id(entry) not in used_ids]
    if not available:
        raise RuntimeError("No SAM6D candidates remain for floor assignment")
    threshold = float(getattr(args, "jimu_floor_normal_threshold", 0.65))
    annotated = []
    for entry in available:
        T_base_obj = np.asarray(entry["T_base_obj"], dtype=np.float32).reshape(4, 4)
        local_y_dot_z = abs(float(T_base_obj[2, 1]))
        annotated.append(
            {
                "entry": entry,
                "local_y_abs_dot_base_z": local_y_dot_z,
                "base_z": float(T_base_obj[2, 3]),
                "score": float(entry["item"].get("score", 0.0)),
            }
        )
    flat = [item for item in annotated if item["local_y_abs_dot_base_z"] >= threshold]
    if flat:
        chosen_info = max(flat, key=lambda item: (item["local_y_abs_dot_base_z"], item["score"]))
        method = "local_y_normal_z"
    else:
        chosen_info = min(annotated, key=lambda item: item["base_z"])
        method = "lowest_center_z"
    debug = {
        "method": method,
        "normal_threshold": threshold,
        "candidates": [
            {
                "fallback_index": int(item["entry"]["fallback_index"]),
                "sam3_instance_index": int(item["entry"]["sam3_instance_index"]),
                "local_y_abs_dot_base_z": float(item["local_y_abs_dot_base_z"]),
                "base_z": float(item["base_z"]),
                "score": float(item["score"]),
            }
            for item in annotated
        ],
    }
    return chosen_info["entry"], debug


def _assign_jimu_roles(
    args: argparse.Namespace,
    entries: list[dict],
    role_names: list[str],
) -> tuple[dict[str, dict], dict]:
    if len(entries) < len(role_names):
        raise RuntimeError(
            f"SAM6D produced only {len(entries)} Jimu block pose(s), but {len(role_names)} role(s) are required: {role_names}"
        )

    role_set = set(role_names)
    explicit_map = _parse_role_instance_map(getattr(args, "jimu_role_instance_map", None))
    unknown_roles = sorted(set(explicit_map) - role_set)
    if unknown_roles:
        raise ValueError(f"--jimu-role-instance-map contains role(s) not in this scene: {unknown_roles}")

    used_ids: set[int] = set()
    assigned: dict[str, dict] = {}
    for role, requested_index in explicit_map.items():
        entry = _find_candidate_by_instance(entries, requested_index, used_ids)
        assigned[role] = entry
        used_ids.add(id(entry))

    if JIMU_FLOOR_ROLE in role_set and JIMU_FLOOR_ROLE not in assigned:
        floor_entry, floor_debug = _select_floor_candidate(entries, args, used_ids)
        assigned[JIMU_FLOOR_ROLE] = floor_entry
        used_ids.add(id(floor_entry))
    else:
        floor_debug = {"method": "explicit_instance_map"}

    for role in role_names:
        if role in assigned:
            continue
        for entry in entries:
            if id(entry) in used_ids:
                continue
            assigned[role] = entry
            used_ids.add(id(entry))
            break
        if role not in assigned:
            raise RuntimeError(f"No SAM6D candidate remains for role {role}")

    debug = {
        "floor_selection": floor_debug,
        "explicit_instance_map": explicit_map,
        "assignments": {
            role: {
                "fallback_index": int(entry["fallback_index"]),
                "sam3_instance_index": int(entry["sam3_instance_index"]),
                "score": float(entry["item"].get("score", 0.0)),
                "base_translation": np.asarray(entry["T_base_obj"], dtype=np.float32)[:3, 3].astype(float).tolist(),
                "axis_dot_base_z": np.asarray(entry["T_base_obj"], dtype=np.float32)[2, :3].astype(float).tolist(),
                "abs_axis_dot_base_z": np.abs(np.asarray(entry["T_base_obj"], dtype=np.float32)[2, :3]).astype(float).tolist(),
            }
            for role, entry in assigned.items()
        },
    }
    return assigned, debug


def _ensure_floor_local_y_points_up(item: dict, args: argparse.Namespace, T_base_cam: np.ndarray) -> dict:
    corrected = copy.deepcopy(item)
    T_cam_obj = np.asarray(corrected["T_cam_obj"], dtype=np.float32).reshape(4, 4)
    T_base_obj = _map_cam_pose_to_base_for_assignment(args, T_base_cam, T_cam_obj)
    local_y_dot_up = float(T_base_obj[2, 1])
    corrected["jimu_floor_local_y_dot_base_z_before"] = local_y_dot_up
    if local_y_dot_up < 0.0:
        flip = np.eye(4, dtype=np.float32)
        flip[1, 1] = -1.0
        flip[2, 2] = -1.0
        T_cam_obj = (T_cam_obj @ flip).astype(np.float32)
        corrected["T_cam_obj"] = T_cam_obj
        corrected["jimu_floor_local_y_flip_applied"] = True
        T_base_obj_after = _map_cam_pose_to_base_for_assignment(args, T_base_cam, T_cam_obj)
        corrected["jimu_floor_local_y_dot_base_z_after"] = float(T_base_obj_after[2, 1])
        print(
            "[jimu-sam6d] flipped floor local frame by 180deg around local X "
            f"so floor +Y points upward ({local_y_dot_up:.3f} -> {float(T_base_obj_after[2, 1]):.3f})"
        )
    else:
        corrected["jimu_floor_local_y_flip_applied"] = False
        corrected["jimu_floor_local_y_dot_base_z_after"] = local_y_dot_up
    return corrected


def _print_assignment(debug: dict) -> None:
    print("[jimu-sam6d] role assignment:")
    for role in list((debug.get("assignments") or {}).keys()):
        item = (debug.get("assignments") or {}).get(role)
        if not item:
            continue
        print(
            "  "
            f"{role} <- result_index={item['fallback_index']} "
            f"sam3_instance={item['sam3_instance_index']} "
            f"score={item['score']:.3f} "
            f"base_t={np.round(np.asarray(item['base_translation'], dtype=np.float32), 4).tolist()} "
            f"axis_dot_base_z(x,y,z)="
            f"{np.round(np.asarray(item['axis_dot_base_z'], dtype=np.float32), 3).tolist()}"
        )


def _jimu_cache_key(args: argparse.Namespace, role_names: list[str], provider_names: list[str]) -> tuple:
    return (
        "jimu_layered_wall_sam6d",
        tuple(role_names),
        tuple(provider_names),
        direct_sam6d._sam6d_cache_key(args, provider_names),
        str(
            getattr(args, "jimu_sam6d_provider_script", "")
            or getattr(args, "sam6d_provider_script", direct_sam6d.DEFAULT_SAM6D_PROVIDER_SCRIPT)
        ),
    )


def _run_jimu_sam6d_provider_batch(
    args: argparse.Namespace,
    provider_names: list[str],
    *,
    sam3_result_json: str = "",
    frame_dir: str = "",
    same_object_instance_start_index: int = 0,
) -> tuple[dict[str, Any], Path]:
    provider_script = str(
        getattr(args, "jimu_sam6d_provider_script", "")
        or getattr(args, "sam6d_provider_script", direct_sam6d.DEFAULT_SAM6D_PROVIDER_SCRIPT)
    )
    run_args = argparse.Namespace(
        sam6d_provider_script=str(Path(provider_script).expanduser()),
        sam6d_output_root=str(Path(getattr(args, "sam6d_output_root", SCRIPT_DIR / "sam6d_jimu_direct_runs")).expanduser()),
        sam6d_mask_mode=str(getattr(args, "sam6d_mask_mode", "sam3_text")),
        sam6d_root=str(Path(getattr(args, "sam6d_root", direct_sam6d.sam6d_provider.DEFAULT_SAM6D_ROOT)).expanduser()),
        camera_width=int(getattr(args, "camera_width", 640)),
        camera_height=int(getattr(args, "camera_height", 480)),
        camera_fps=int(getattr(args, "camera_fps", 30)),
        warmup_frames=int(getattr(args, "warmup_frames", 30)),
        camera_serial=str(getattr(args, "camera_serial", "") or ""),
        camera_extrinsic_opencv_path=str(
            Path(
                getattr(
                    args,
                    "camera_extrinsic_opencv_path",
                    direct_sam6d.sam6d_provider.DEFAULT_CAMERA_EXTRINSIC_OPENCV_PATH,
                )
            ).expanduser()
        ),
        use_direct_camera_extrinsic=bool(getattr(args, "use_direct_camera_extrinsic", False)),
        sam3_python=str(Path(getattr(args, "sam3_python", direct_sam6d.sam6d_provider.DEFAULT_SAM3_PYTHON)).expanduser()),
        sam3_provider_script=str(
            Path(getattr(args, "sam3_provider_script", direct_sam6d.sam6d_provider.DEFAULT_SAM3_PROVIDER_SCRIPT)).expanduser()
        ),
        sam3_checkpoint_path=str(
            Path(getattr(args, "sam3_checkpoint_path", direct_sam6d.sam6d_provider.DEFAULT_SAM3_CHECKPOINT_PATH)).expanduser()
        ),
        sam3_resolution=int(getattr(args, "sam3_resolution", 1008)),
        sam3_device=str(getattr(args, "sam3_device", "") or ""),
        sam3_full_scene_keep_multi_instances=True,
        sam3_max_masks_per_item=max(int(getattr(args, "sam3_max_masks_per_item", 1) or 1), len(provider_names)),
        sam3_confidence_threshold=float(getattr(args, "sam3_confidence_threshold", 0.20)),
        sam3_morph_kernel=int(getattr(args, "sam3_morph_kernel", 3)),
        sam6d_frame_dir=str(frame_dir or getattr(args, "sam6d_frame_dir", "") or ""),
        sam3_full_scene_result_json=str(sam3_result_json or getattr(args, "sam3_full_scene_result_json", "") or ""),
        sam3_instance_index=int(getattr(args, "sam3_instance_index", 0)),
        same_object_instance_start_index=int(max(0, same_object_instance_start_index)),
        sam6d_confirm_segmentation=bool(getattr(args, "sam6d_confirm_segmentation", True)),
        sam6d_require_full_scene_masks=bool(getattr(args, "sam6d_require_full_scene_masks", True)),
        sam6d_show_segmentation_window=bool(getattr(args, "sam6d_show_segmentation_window", True)),
        sam6d_no_pem_warmup_during_sam3=bool(getattr(args, "sam6d_no_pem_warmup_during_sam3", True)),
        sam6d_no_post_pem_mask_refine=bool(getattr(args, "sam6d_no_post_pem_mask_refine", True)),
        sam6d_no_full_scene_pem_visualization=bool(getattr(args, "sam6d_no_full_scene_pem_visualization", False)),
        sam6d_no_pem_save_visualization=bool(getattr(args, "sam6d_no_pem_save_visualization", False)),
        sam6d_pem_feature_cache_root=str(
            Path(
                getattr(
                    args,
                    "sam6d_pem_feature_cache_root",
                    RUNTIME_SOURCE_DIR / "sam6d_pem_feature_cache",
                )
            ).expanduser()
        ),
        sam6d_post_pem_mask_refine_objects=str(getattr(args, "sam6d_post_pem_mask_refine_objects", "")),
        sam6d_post_pem_mask_refine_trigger_px=float(getattr(args, "sam6d_post_pem_mask_refine_trigger_px", 6.0)),
        sam6d_provider_timeout_s=float(getattr(args, "sam6d_provider_timeout_s", 240.0) or 240.0),
    )
    print("[jimu-sam6d] using portable same-object SAM3/SAM6D subprocess call")
    return direct_sam6d._run_sam6d_provider(run_args, provider_names)


def _sam3_result_json_from_summary(summary: dict, result_path: Path) -> Path | None:
    scene_dir = summary.get("scene_dir")
    candidates: list[Path] = []
    if scene_dir:
        candidates.append(Path(scene_dir) / "sam3_full_scene_text" / "sam3_batch_result.json")
    candidates.append(Path(result_path).parent / "sam3_full_scene_text" / "sam3_batch_result.json")
    candidates.append(Path(result_path).parent.parent / "sam3_full_scene_text" / "sam3_batch_result.json")
    for candidate in candidates:
        candidate = candidate.expanduser()
        if candidate.exists():
            return candidate
    return None


def _shared_frame_dir_from_summary(summary: dict, result_path: Path) -> Path | None:
    scene_dir = summary.get("scene_dir")
    candidates: list[Path] = []
    if scene_dir:
        candidates.append(Path(scene_dir) / "shared_frame")
    candidates.append(Path(result_path).parent / "shared_frame")
    candidates.append(Path(result_path).parent.parent / "shared_frame")
    for candidate in candidates:
        candidate = candidate.expanduser()
        if (candidate / "rgb.png").exists() and (candidate / "depth.png").exists() and (candidate / "camera.json").exists():
            return candidate
    return None


def _write_merged_sam6d_summary(chunks: list[tuple[dict, Path]], object_count: int, batch_size: int) -> Path:
    first_summary, first_path = chunks[0]
    scene_dir = Path(first_summary.get("scene_dir") or Path(first_path).parent).expanduser()
    merged_path = scene_dir / f"full_scene_pose_results_merged_batch{batch_size}.json"
    results: list[dict] = []
    for summary, _ in chunks:
        results.extend(list(summary.get("results") or []))
    merged = {
        "scene_dir": str(scene_dir),
        "object_count": int(object_count),
        "ok_count": sum(1 for item in results if bool(item.get("ok", True))),
        "results": results,
        "chunked_same_object_pem": True,
        "chunk_count": len(chunks),
        "max_pem_batch_size": int(batch_size),
        "chunk_result_paths": [str(path) for _, path in chunks],
    }
    with open(merged_path, "w") as f:
        import json

        json.dump(merged, f, indent=2)
    return merged_path


def _run_jimu_sam6d_provider(args: argparse.Namespace, provider_names: list[str]) -> tuple[dict[str, Any], Path]:
    max_batch = max(1, int(getattr(args, "jimu_sam6d_max_pem_batch_size", 5) or 5))
    normalized_names = [direct.curobo_wrapper.normalize_object_name(name) or str(name) for name in provider_names]
    same_object = len(set(normalized_names)) == 1
    if len(provider_names) <= max_batch or not same_object:
        return _run_jimu_sam6d_provider_batch(args, provider_names)

    print(
        "[jimu-sam6d] splitting same-object PEM to avoid GPU OOM: "
        f"instances={len(provider_names)}, max_batch={max_batch}"
    )
    chunks: list[tuple[dict, Path]] = []
    first_names = provider_names[:max_batch]
    first_summary, first_path = _run_jimu_sam6d_provider_batch(args, first_names, same_object_instance_start_index=0)
    chunks.append((first_summary, first_path))
    sam3_result_json = _sam3_result_json_from_summary(first_summary, first_path)
    shared_frame_dir = _shared_frame_dir_from_summary(first_summary, first_path)
    if sam3_result_json is None or shared_frame_dir is None:
        raise RuntimeError(
            "Jimu SAM6D chunking could not find reusable SAM3/shared-frame outputs from the first batch; "
            f"result={first_path}"
        )

    for start in range(max_batch, len(provider_names), max_batch):
        chunk_names = provider_names[start : start + max_batch]
        print(
            "[jimu-sam6d] running same-object PEM chunk "
            f"start={start}, count={len(chunk_names)}, sam3={sam3_result_json}"
        )
        summary, result_path = _run_jimu_sam6d_provider_batch(
            args,
            chunk_names,
            sam3_result_json=str(sam3_result_json),
            frame_dir=str(shared_frame_dir),
            same_object_instance_start_index=start,
        )
        chunks.append((summary, result_path))

    merged_path = _write_merged_sam6d_summary(chunks, len(provider_names), max_batch)
    merged_summary = direct_sam6d._load_provider_summary(merged_path)
    merged_summary["provider_result_path"] = str(merged_path)
    print(
        "[jimu-sam6d] merged chunked SAM6D result: "
        f"ok_count={merged_summary.get('ok_count')}/{merged_summary.get('object_count')} result={merged_path}"
    )
    return merged_summary, merged_path


def capture_or_reuse_jimu_sam6d_scene(args, bridge_mod, scene_capture_cache=None):
    global _JIMU_LAST_SCENE_CAPTURE_CACHE
    target_name = direct.curobo_wrapper.normalize_object_name(getattr(args, "object_name", None))
    if target_name is None:
        raise ValueError("--object-name is required for Jimu SAM6D scene capture")

    scene_role_set = set(_jimu_all_scene_roles())
    role_names = _split_names(getattr(args, "jimu_scene_roles", None)) or list(_jimu_all_scene_roles())
    if target_name not in role_names:
        role_names.append(target_name)
    role_names = [name for name in role_names if name in scene_role_set]
    if JIMU_FLOOR_ROLE not in role_names:
        role_names.insert(0, JIMU_FLOOR_ROLE)
    build_roles = _split_names(getattr(args, "cycle_object_names", None)) or _default_pick_roles_for_layers(
        getattr(args, "jimu_build_layers", "two")
    )
    for role in build_roles:
        if role not in role_names:
            role_names.append(role)

    selected_obstacles = direct_sam6d._selected_obstacle_names(args, target_name)
    required_names = list(role_names)
    required_obstacles = [name for name in required_names if name != target_name]
    provider_name = direct.curobo_wrapper.normalize_object_name(
        getattr(args, "jimu_provider_object_name", JIMU_PROVIDER_OBJECT_NAME)
    ) or JIMU_PROVIDER_OBJECT_NAME
    provider_names = [provider_name] * len(role_names)
    cache_key = _jimu_cache_key(args, role_names, provider_names)

    if (
        bool(getattr(args, "sam6d_reuse_scene_across_cycles", True))
        and isinstance(scene_capture_cache, dict)
        and scene_capture_cache.get("key") == cache_key
    ):
        cached_objects = dict(scene_capture_cache.get("objects", {}) or {})
        if target_name in cached_objects and all(name in cached_objects for name in required_obstacles):
            print("[jimu-sam6d] reusing cached Jimu SAM6D scene")
            _jimu_mark_first_layer_prebuilt_in_cache(args, scene_capture_cache, reason="reuse_cache")
            _JIMU_LAST_SCENE_CAPTURE_CACHE = scene_capture_cache
            try:
                args._jimu_scene_capture_cache = scene_capture_cache
            except Exception:
                pass
            return (
                None,
                np.asarray(scene_capture_cache["T_base_cam"], dtype=np.float32),
                np.asarray(cached_objects[target_name]["T_cam_obj"], dtype=np.float32).reshape(4, 4),
                direct_sam6d._scene_obstacle_entries_from_cache(args, cached_objects, selected_obstacles),
            )

    if (
        bool(getattr(args, "_planning_prefetch_capture_only", False))
        and not bool(getattr(args, "sam6d_allow_prefetch_scene_recapture", False))
    ):
        cached_objects = {}
        if isinstance(scene_capture_cache, dict):
            cached_objects = dict(scene_capture_cache.get("objects", {}) or {})
        missing_required = [name for name in required_names if name not in cached_objects]
        raise RuntimeError(
            "Jimu SAM6D prefetch scene cache miss; refusing to recapture in the background. "
            f"target={target_name}, missing_required={missing_required}, cached={sorted(cached_objects.keys())}"
        )

    summary, result_path = direct_sam6d._load_fixed_sam6d_summary(args)
    if summary is None:
        with direct._CUROBO_GPU_LOCK:
            summary, result_path = _run_jimu_sam6d_provider(args, provider_names)

    T_base_cam = bridge_mod.load_matrix(args.camera_extrinsic_opencv_path).astype(np.float32)
    entries = _candidate_entries(summary, args, T_base_cam, provider_name)
    assigned, assignment_debug = _assign_jimu_roles(args, entries, role_names)
    if bool(getattr(args, "jimu_print_role_assignment", True)):
        _print_assignment(assignment_debug)

    cached_objects = {}
    canonical_base_poses: dict[str, np.ndarray] = {}
    for role in role_names:
        entry = assigned[role]
        item = copy.deepcopy(entry["item"])
        floor_T = canonical_base_poses.get(JIMU_FLOOR_ROLE)
        item, canonical_T = _canonicalize_jimu_result_item(
            item,
            role,
            args,
            T_base_cam,
            floor_T_base_obj=floor_T,
        )
        canonical_base_poses[role] = canonical_T
        item["jimu_role"] = role
        item["jimu_provider_object_name"] = provider_name
        item["jimu_provider_result_index"] = int(entry["fallback_index"])
        item["sam3_instance_index"] = int(entry["sam3_instance_index"])
        cached_objects[role] = direct_sam6d._cache_entry_from_sam6d_result(args, bridge_mod, role, item)
        cached_objects[role]["jimu_provider_object_name"] = provider_name
        cached_objects[role]["jimu_provider_result_index"] = int(entry["fallback_index"])

    prebuilt_cache = {"objects": cached_objects}
    _jimu_mark_first_layer_prebuilt_in_cache(args, prebuilt_cache, reason="initial_scene_capture")
    cached_objects = prebuilt_cache["objects"]

    missing_required = [name for name in required_names if name not in cached_objects]
    if missing_required and bool(getattr(args, "sam6d_strict_scene", True)):
        raise RuntimeError(f"Jimu SAM6D strict scene is enabled and required roles are missing: {missing_required}")

    if isinstance(scene_capture_cache, dict):
        scene_capture_cache.clear()
        scene_capture_cache.update(
            {
                "key": cache_key,
                "fp_rt": None,
                "T_base_cam": T_base_cam.copy(),
                "objects": cached_objects,
                "sam6d_summary_path": str(result_path),
                "sam6d_scene_dir": str(summary.get("scene_dir", Path(result_path).parent)),
                "jimu_assignment": assignment_debug,
            }
        )
        try:
            args._jimu_scene_capture_cache = scene_capture_cache
        except Exception:
            pass
        _JIMU_LAST_SCENE_CAPTURE_CACHE = scene_capture_cache

    print(
        f"[jimu-sam6d] using target {target_name}: "
        f"camera translation={np.round(cached_objects[target_name]['T_cam_obj'][:3, 3], 6).tolist()}"
    )
    return (
        None,
        T_base_cam,
        cached_objects[target_name]["T_cam_obj"],
        direct_sam6d._scene_obstacle_entries_from_cache(args, cached_objects, selected_obstacles),
    )


def relocalize_active_target_after_empty_grasp_jimu(demo, bridge_mod, args, scene_capture_cache=None) -> bool:
    target_name = direct.curobo_wrapper.normalize_object_name(getattr(args, "object_name", None))
    if target_name is None:
        return False
    relocalize_args = copy.copy(args)
    relocalize_args.sam6d_reuse_scene_across_cycles = False
    try:
        _, T_base_cam, T_cam_obj, _ = capture_or_reuse_jimu_sam6d_scene(
            relocalize_args,
            bridge_mod,
            scene_capture_cache=scene_capture_cache,
        )
        T_world_obj = bridge_mod.map_camera_pose_to_pick_world(T_cam_obj, T_base_cam, demo.env, args)
        bridge_mod.apply_pose_to_pick_object(demo.env, T_world_obj)
        direct._update_relocalized_target_scene_cache(demo, scene_capture_cache, target_name, T_cam_obj, T_world_obj, args)
        print(f"[jimu-sam6d] relocalized active target after empty grasp: {target_name}")
        return True
    except Exception as exc:
        print(f"[jimu-sam6d] relocalize after empty grasp failed for {target_name}: {exc}")
        return False


def build_targeted_place_plan_variants_jimu(
    demo,
    bridge_mod,
    scene_capture_cache,
    rule,
    place_state_cache,
    args,
    *,
    T_tcp_obj_override: np.ndarray | None = None,
):
    original = _ORIGINAL_TARGETED_BUILD_PLACE_PLAN_VARIANTS
    if original is None:
        return []
    plans = list(
        original(
            demo,
            bridge_mod,
            scene_capture_cache,
            rule,
            place_state_cache,
            args,
            T_tcp_obj_override=T_tcp_obj_override,
        )
        or []
    )
    source_name = direct.curobo_wrapper.normalize_object_name(getattr(rule, "source_object_name", None))
    if (
        source_name not in set(_jimu_all_pick_roles())
        or not bool(getattr(args, "jimu_place_symmetry_enabled", False))
    ):
        return plans
    if bool(getattr(args, "jimu_parallel_grasp_place", True)) and bool(getattr(args, "jimu_grid16_relation_profile", False)):
        source_text = str(source_name or "").lower()
        if not ("_wall_ext_" in source_text and ("_right_l" in source_text or "_left_l" in source_text)):
            return plans
    degrees = [deg for deg in _jimu_symmetry_degrees(args) if abs(float(deg)) > 1e-6]
    if not degrees:
        return plans

    augmented = list(plans)
    for plan in plans:
        T_world_obj = getattr(plan, "T_world_obj_desired", None)
        if T_world_obj is None:
            continue
        T_world_obj = np.asarray(T_world_obj, dtype=np.float32).reshape(4, 4)
        T_world_tcp = direct._pose_to_matrix_from_pose_obj(plan.place_pose).astype(np.float32)
        T_tcp_obj = (np.linalg.inv(T_world_tcp).astype(np.float32) @ T_world_obj).astype(np.float32)
        inv_T_tcp_obj = np.linalg.inv(T_tcp_obj).astype(np.float32)
        place_p = direct.targeted.base.flatten_np(plan.place_pose.p)[:3].astype(np.float32)
        pre_p = direct.targeted.base.flatten_np(plan.pre_place_pose.p)[:3].astype(np.float32)
        retreat_p = direct.targeted.base.flatten_np(plan.retreat_pose.p)[:3].astype(np.float32)
        pre_delta = pre_p - place_p
        retreat_delta = retreat_p - place_p
        base_label = str(plan.variant_label or "")
        for deg in degrees:
            R_local = np.eye(4, dtype=np.float32)
            R_local[:3, :3] = euler2mat(0.0, np.deg2rad(float(deg)), 0.0, axes="sxyz").astype(np.float32)
            T_world_obj_sym = (T_world_obj @ R_local).astype(np.float32)
            T_world_tcp_sym = (T_world_obj_sym @ inv_T_tcp_obj).astype(np.float32)
            place_pose = direct._pose_from_world_matrix(T_world_tcp_sym)
            sym_place_p = T_world_tcp_sym[:3, 3].astype(np.float32)
            pre_place_pose = direct.targeted.base.make_pose_with_position(place_pose, sym_place_p + pre_delta)
            retreat_pose = direct.targeted.base.make_pose_with_position(place_pose, sym_place_p + retreat_delta)
            sym_label = f"yaw_{int(round(float(deg)))}deg"
            labels = [label for label in (base_label, sym_label) if label]
            augmented.append(
                direct.targeted.TargetedPlacePlan(
                    rule=plan.rule,
                    target_name=plan.target_name,
                    slot_name=plan.slot_name,
                    variant_label="+".join(labels) if labels else sym_label,
                    T_world_obj_desired=T_world_obj_sym,
                    staging_pose=None,
                    pre_place_pose=pre_place_pose,
                    place_pose=place_pose,
                    retreat_pose=retreat_pose,
                    tcp_verticality=float(getattr(plan, "tcp_verticality", 0.0)),
                )
            )
    if len(augmented) != len(plans):
        print(
            f"[jimu place] added {len(augmented) - len(plans)} symmetry place plan(s) "
            f"for {source_name}: degrees={np.round(np.asarray(_jimu_symmetry_degrees(args), dtype=np.float32), 1).tolist()}"
        )
    return augmented


def _select_jimu_symmetry_place_candidates(place_candidates, args) -> list[dict]:
    candidates = sorted([dict(item) for item in list(place_candidates or [])], key=direct._pre_place_screen_sort_key)
    if not candidates:
        return []
    target_degs = _jimu_symmetry_degrees(args)
    max_per_grasp = int(getattr(args, "jimu_fast_chain_symmetry_expand_max_per_grasp", 12) or 0)
    selected: list[dict] = []
    seen_keys: set[tuple] = set()
    for target_deg in target_degs:
        if max_per_grasp > 0 and len(selected) >= max_per_grasp:
            break
        matches = [
            item
            for item in candidates
            if direct._yaw_distance_deg(
                direct._variant_yaw_deg_from_labels(item.get("variant_label"), item.get("label")),
                float(target_deg),
            )
            <= 1.0
        ]
        for item in matches:
            key = (
                direct._pose_dedupe_key(item.get("pose")),
                direct._pose_dedupe_key(item.get("release_pose", item.get("place_pose"))),
            )
            if key in seen_keys:
                continue
            seen_keys.add(key)
            out = dict(item)
            out["_fast_chain_yaw_expansion"] = True
            out["_fast_chain_yaw_expansion_token"] = direct._fast_chain_yaw_expansion_token(out, "gluestick")
            selected.append(out)
            break
    return selected


def _pose_position_or_none(pose) -> np.ndarray | None:
    if pose is None:
        return None
    try:
        return direct.targeted.base.flatten_np(pose.p)[:3].astype(np.float32)
    except Exception:
        return None


def _jimu_release_object_center_from_candidate(place_candidate: dict, T_tcp_obj: np.ndarray) -> np.ndarray | None:
    T_world_obj = _jimu_target_object_pose_from_candidate(place_candidate, T_tcp_obj)
    if T_world_obj is not None:
        return T_world_obj[:3, 3].astype(np.float32)
    return None


def _jimu_target_object_pose_from_candidate(place_candidate: dict, T_tcp_obj: np.ndarray) -> np.ndarray | None:
    T_world_obj = place_candidate.get("T_world_obj_desired")
    if T_world_obj is None:
        T_world_obj = getattr(place_candidate.get("place_plan", None), "T_world_obj_desired", None)
    if T_world_obj is not None:
        try:
            return np.asarray(T_world_obj, dtype=np.float32).reshape(4, 4).astype(np.float32)
        except Exception:
            return None
    release_src = place_candidate.get("release_pose", place_candidate.get("place_pose", place_candidate.get("pose")))
    if release_src is not None:
        try:
            T_world_tcp = direct._pose_to_matrix_from_pose_obj(release_src).astype(np.float32)
            return (T_world_tcp @ T_tcp_obj).astype(np.float32)
        except Exception:
            pass
    return None


def _world_z_rotation(deg: float) -> np.ndarray:
    rad = np.deg2rad(float(deg))
    c = float(np.cos(rad))
    s = float(np.sin(rad))
    return np.asarray(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def _jimu_world_z_yaw_delta_deg(T_world_obj_from: np.ndarray, T_world_obj_to: np.ndarray) -> float:
    R_from = np.asarray(T_world_obj_from, dtype=np.float32).reshape(4, 4)[:3, :3]
    R_to = np.asarray(T_world_obj_to, dtype=np.float32).reshape(4, 4)[:3, :3]
    dot_sum = 0.0
    cross_sum = 0.0
    for axis_idx in range(3):
        a = R_from[:2, axis_idx].astype(np.float64)
        b = R_to[:2, axis_idx].astype(np.float64)
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na <= 1e-5 or nb <= 1e-5:
            continue
        a /= na
        b /= nb
        weight = na * nb
        dot_sum += weight * float(a[0] * b[0] + a[1] * b[1])
        cross_sum += weight * float(a[0] * b[1] - a[1] * b[0])
    if abs(dot_sum) <= 1e-9 and abs(cross_sum) <= 1e-9:
        return 0.0
    yaw = float(np.rad2deg(np.arctan2(cross_sum, dot_sum)))
    return ((yaw + 180.0) % 360.0) - 180.0


def _snap_yaw_deg(yaw_deg: float, step_deg: float) -> float:
    step = float(step_deg)
    if step <= 1e-6:
        return float(yaw_deg)
    snapped = round(float(yaw_deg) / step) * step
    return ((snapped + 180.0) % 360.0) - 180.0


def _make_jimu_parallel_grasp_place_candidate(
    demo,
    grasp_candidate: dict,
    place_candidate: dict,
    args,
    rule,
) -> dict | None:
    """Keep TCP->object fixed, then rotate the carried object about world Z into the target yaw."""
    try:
        T_tcp_obj = np.asarray(grasp_candidate.get("T_tcp_obj"), dtype=np.float32).reshape(4, 4)
    except Exception:
        return None
    grasp_pose = grasp_candidate.get("pose", grasp_candidate.get("grasp_pose", grasp_candidate.get("pregrasp_pose")))
    if grasp_pose is None:
        return None
    try:
        T_world_tcp_grasp = direct._pose_to_matrix_from_pose_obj(grasp_pose).astype(np.float32)
    except Exception:
        return None
    source_role = direct.curobo_wrapper.normalize_object_name(getattr(rule, "source_object_name", None))
    target_center = _jimu_release_object_center_from_candidate(place_candidate, T_tcp_obj)
    if target_center is None or not np.all(np.isfinite(target_center)):
        return None
    T_world_obj_grasp = (T_world_tcp_grasp @ T_tcp_obj).astype(np.float32)
    T_world_obj_target = _jimu_target_object_pose_from_candidate(place_candidate, T_tcp_obj)
    if T_world_obj_target is None:
        T_world_obj_target = T_world_obj_grasp.copy()
        T_world_obj_target[:3, 3] = target_center.astype(np.float32)
    yaw_delta_deg = _jimu_world_z_yaw_delta_deg(T_world_obj_grasp, T_world_obj_target)
    if bool(getattr(args, "jimu_parallel_grasp_place_snap_yaw_90", True)):
        yaw_delta_deg = _snap_yaw_deg(yaw_delta_deg, 90.0)
    try:
        yaw_delta_deg = _snap_yaw_deg(
            float(yaw_delta_deg) + float(grasp_candidate.get("jimu_parallel_yaw_bias_deg", 0.0) or 0.0),
            90.0,
        )
    except Exception:
        pass
    exact_grid16_target_pose = _jimu_is_triangle_second_layer_role(args, source_role)
    floor_edge_drop = bool(place_candidate.get("jimu_floor_edge_drop", False)) and direct._is_jimu_floor_source_name(source_role)
    floor_edge_drop_free_yaw = floor_edge_drop and bool(getattr(args, "jimu_floor_edge_drop_allow_release_yaw_alignment", True))
    release_pose_override = None
    release_pose_override_source = ""
    if floor_edge_drop_free_yaw:
        try:
            final_flat_T = np.asarray(
                place_candidate.get("jimu_floor_final_flat_T_world_obj", T_world_obj_target),
                dtype=np.float32,
            ).reshape(4, 4)
            release_obj_T = np.asarray(
                place_candidate.get("jimu_floor_tilted_T_world_obj_release"),
                dtype=np.float32,
            ).reshape(4, 4)
        except Exception:
            return None
        best_release_T = None
        best_score = (float("inf"), float("inf"), float("inf"))
        yaw_values = (0.0, 90.0, -90.0, 180.0)
        for yaw_extra_deg in yaw_values:
            R_yaw = _world_z_rotation(float(yaw_extra_deg))
            T_tcp_obj_try = T_tcp_obj.copy()
            T_tcp_obj_try[:3, :3] = (T_tcp_obj_try[:3, :3] @ R_yaw.T).astype(np.float32)
            T_release_try = (release_obj_T @ np.linalg.inv(T_tcp_obj_try).astype(np.float32)).astype(np.float32)
            predicted_final = (T_release_try @ T_tcp_obj_try).astype(np.float32)
            pos_err = float(np.linalg.norm(predicted_final[:3, 3] - release_obj_T[:3, 3]))
            z_score = -float(T_release_try[2, 3])
            orient = float(abs(T_release_try[2, 2]))
            score = (z_score, pos_err, orient)
            if score < best_score:
                best_score = score
                best_release_T = T_release_try
        if best_release_T is None:
            return None
        T_world_tcp_release = best_release_T.astype(np.float32)
        T_world_obj_target = final_flat_T.copy()
    elif floor_edge_drop:
        release_pose_src = place_candidate.get("release_pose", place_candidate.get("place_pose"))
        if release_pose_src is None:
            return None
        try:
            T_world_tcp_release = direct._pose_to_matrix_from_pose_obj(release_pose_src).astype(np.float32)
        except Exception:
            return None
    elif exact_grid16_target_pose:
        for key, source_label in (
            ("jimu_triangle_target_release_pose", "grasp_candidate"),
            ("jimu_triangle_target_release_pose", "place_candidate"),
            ("release_pose", "place_candidate"),
            ("place_pose", "place_candidate"),
        ):
            owner = grasp_candidate if source_label == "grasp_candidate" else place_candidate
            value = owner.get(key) if isinstance(owner, dict) else None
            if value is None:
                continue
            try:
                release_pose_override = direct._pose_to_matrix_from_pose_obj(value).astype(np.float32)
                release_pose_override_source = f"{source_label}.{key}"
                break
            except Exception:
                release_pose_override = None
                release_pose_override_source = ""
        if release_pose_override is not None:
            T_world_tcp_release = release_pose_override
        else:
            T_world_tcp_release = (T_world_obj_target @ np.linalg.inv(T_tcp_obj).astype(np.float32)).astype(np.float32)
    else:
        R_z = _world_z_rotation(yaw_delta_deg)
        T_world_tcp_release = np.eye(4, dtype=np.float32)
        T_world_tcp_release[:3, :3] = (R_z @ T_world_tcp_grasp[:3, :3]).astype(np.float32)
        T_world_tcp_release[:3, 3] = (
            target_center - T_world_tcp_release[:3, :3] @ T_tcp_obj[:3, 3].astype(np.float32)
        ).astype(np.float32)
    release_pose = direct._pose_from_world_matrix(T_world_tcp_release)

    place_mode = str(place_candidate.get("place_mode", "vertical_place") or "vertical_place")
    approach_dir = _normalize_vec(np.asarray(place_candidate.get("jimu_approach_direction_world", []), dtype=np.float32))
    approach_distance = float(max(place_candidate.get("jimu_approach_distance_m", 0.0) or 0.0, 0.0))
    if approach_dir is not None and approach_distance > 1e-6:
        hover_pose = direct.targeted.base.make_pose_with_position(
            release_pose,
            (T_world_tcp_release[:3, 3] + approach_dir * approach_distance).astype(np.float32),
        )
    else:
        try:
            hover_pose = direct.build_hover_pose(
                release_pose,
                place_mode,
                args,
                rule,
                candidate_pre_place_pose=None,
            )
        except Exception:
            hover_height = float(max(getattr(args, "vertical_place_hover_height_m", 0.08), 0.0))
            hover_pose = direct.targeted.base.make_pose_with_position(
                release_pose,
                (T_world_tcp_release[:3, 3] + np.asarray([0.0, 0.0, hover_height], dtype=np.float32)).astype(np.float32),
            )
    hover_extra = float(max(place_candidate.get("hover_extra_height_m", 0.0) or 0.0, 0.0))
    if hover_extra > 1e-6:
        try:
            hover_pose = direct._extend_hover_pose_along_release_approach(release_pose, hover_pose, hover_extra)
        except Exception:
            pass

    predicted_obj = (T_world_tcp_release @ T_tcp_obj).astype(np.float32)
    desired_obj = T_world_obj_target.copy() if (exact_grid16_target_pose or floor_edge_drop) else predicted_obj.copy()
    item = dict(place_candidate)
    base_label = str(item.get("label", "transport_hover") or "transport_hover")
    base_variant = str(item.get("variant_label", "") or "")
    yaw_label = f"z_yaw_{float(yaw_delta_deg):+.1f}"
    item["label"] = f"{base_label}_parallel_grasp_{yaw_label}"
    item["pose"] = hover_pose
    item["hover_pose"] = hover_pose
    item["pre_place_pose"] = hover_pose
    item["place_pose"] = release_pose
    item["release_pose"] = release_pose
    item["raw_release_pose"] = release_pose
    item["retreat_pose"] = hover_pose
    item["variant_label"] = f"{base_variant}+parallel_grasp+{yaw_label}" if base_variant else f"parallel_grasp+{yaw_label}"
    item["T_world_obj_desired"] = desired_obj
    item["jimu_parallel_grasp_place"] = True
    item["jimu_parallel_world_z_yaw_deg"] = float(yaw_delta_deg)
    item["jimu_parallel_exact_target_pose"] = bool(exact_grid16_target_pose)
    item["jimu_triangle_release_pose_override"] = bool(release_pose_override is not None)
    if floor_edge_drop:
        final_flat_T = np.asarray(T_world_obj_target, dtype=np.float32).reshape(4, 4).copy()
        release_T = predicted_obj.copy()
        item["jimu_floor_edge_drop"] = True
        item["jimu_floor_release_pose_is_tilted"] = True
        item["jimu_floor_grasped_edge_id"] = str(place_candidate.get("jimu_floor_grasped_edge_id", ""))
        item["jimu_floor_selected_contact_edge_id"] = str(place_candidate.get("jimu_floor_selected_contact_edge_id", ""))
        item["jimu_floor_existing_floor_role"] = str(place_candidate.get("jimu_floor_existing_floor_role", ""))
        item["jimu_floor_contact_edge_is_not_grasped_edge"] = bool(
            place_candidate.get("jimu_floor_contact_edge_is_not_grasped_edge", False)
        )
        item["jimu_floor_release_tilt_deg"] = float(place_candidate.get("jimu_floor_release_tilt_deg", 0.0) or 0.0)
        item["jimu_floor_release_edge_gap_m"] = float(place_candidate.get("jimu_floor_release_edge_gap_m", 0.0) or 0.0)
        item["jimu_floor_release_edge_parallel_error_deg"] = float(
            place_candidate.get("jimu_floor_release_edge_parallel_error_deg", 999.0) or 999.0
        )
        item["jimu_floor_settle_final_edge_gap_m"] = float(place_candidate.get("jimu_floor_settle_final_edge_gap_m", 0.0) or 0.0)
        item["jimu_floor_release_edge_axis_offset_m"] = float(place_candidate.get("jimu_floor_release_edge_axis_offset_m", 999.0))
        item["jimu_floor_release_edge_overlap_ratio"] = float(place_candidate.get("jimu_floor_release_edge_overlap_ratio", 0.0))
        item["floor_edge_drop_target_deviation_m"] = float(place_candidate.get("floor_edge_drop_target_deviation_m", 0.0))
        item["floor_edge_drop_axis_sample_m"] = float(place_candidate.get("floor_edge_drop_axis_sample_m", 0.0))
        item["floor_edge_drop_gap_sample_m"] = float(place_candidate.get("floor_edge_drop_gap_sample_m", 0.0))
        item["jimu_floor_release_tcp_z"] = float(place_candidate.get("jimu_floor_release_tcp_z", T_world_tcp_release[2, 3]) or 0.0)
        item["jimu_floor_tilted_T_world_obj_release"] = release_T.copy()
        item["jimu_floor_final_flat_T_world_obj"] = final_flat_T.copy()
        item["jimu_floor_settle_correction_used"] = True
        item["jimu_floor_retreat_direction_source"] = "grasp_tilt_release_to_hover"
        item["jimu_floor_retreat_requires_partial_open"] = True
        if floor_edge_drop_free_yaw:
            item["jimu_floor_release_yaw_alignment_used"] = True
    if release_pose_override_source:
        item["jimu_triangle_release_pose_override_source"] = release_pose_override_source
        item["jimu_triangle_release_override_predicted_goal_pos_err_m"] = float(
            np.linalg.norm(predicted_obj[:3, 3] - desired_obj[:3, 3])
        )
        try:
            R_delta = np.asarray(predicted_obj[:3, :3], dtype=np.float64).T @ np.asarray(
                desired_obj[:3, :3],
                dtype=np.float64,
            )
            cos_angle = float(np.clip((np.trace(R_delta) - 1.0) * 0.5, -1.0, 1.0))
            item["jimu_triangle_release_override_predicted_goal_rot_err_deg"] = float(
                np.rad2deg(np.arccos(cos_angle))
            )
        except Exception:
            item["jimu_triangle_release_override_predicted_goal_rot_err_deg"] = float("nan")
    item["jimu_parallel_target_center"] = target_center.astype(float).tolist()
    item["jimu_parallel_release_tcp_position"] = T_world_tcp_release[:3, 3].astype(float).tolist()
    item["jimu_parallel_source_place_label"] = base_label
    if bool(grasp_candidate.get("jimu_grid16_relation", False)):
        place_lateral = _jimu_grid16_effective_place_lateral_offset_m(grasp_candidate, place_candidate)
        pair_ok, pair_penalty, pair_reason = _jimu_grid16_offset_pair_penalty(grasp_candidate, place_candidate)
        item["grid_lateral_offset_m"] = float(grasp_candidate.get("grid_lateral_offset_m", 0.0) or 0.0)
        item["grid_approach_bias_m"] = float(grasp_candidate.get("grid_approach_bias_m", 0.0) or 0.0)
        item["grid_relation_index"] = int(grasp_candidate.get("grid_relation_index", 99) or 99)
        item["grid_place_lateral_offset_m"] = None if place_lateral is None else float(place_lateral)
        item["grid_offset_pair_valid"] = bool(pair_ok)
        item["grid_offset_pair_penalty"] = float(pair_penalty)
        item["grid_offset_pair_reason"] = str(pair_reason)
        item["grid_place_symmetry_yaw_deg"] = float(_jimu_grid16_symmetry_yaw_deg(place_candidate))
    if approach_dir is not None and approach_distance > 1e-6:
        item["jimu_approach_direction_world"] = approach_dir.astype(float).tolist()
        item["jimu_approach_distance_m"] = float(approach_distance)
        item["jimu_approach_mode"] = str(place_candidate.get("jimu_approach_mode", "explicit"))
    item["_fast_chain_yaw_expansion"] = True
    item["_fast_chain_yaw_expansion_token"] = "parallel_grasp"
    try:
        item["pad_tilt"] = float(direct._tcp_pad_tilt_z(release_pose))
    except Exception:
        pass
    for stale_key in (
        "result",
        "q_path",
        "q_goal",
        "q_hover",
        "q_release",
        "fast_chain_hover_q",
        "fast_chain_release_q",
        "fast_chain_score",
        "pair_score",
        "ik_pos_error",
        "ik_rot_error",
        "ik_score",
    ):
        item.pop(stale_key, None)
    return item


def _jimu_predicted_place_T_world_obj_from_runtime(demo, object_args) -> np.ndarray | None:
    for value in (
        getattr(object_args, "_jimu_last_predicted_place_T_world_obj", None),
        getattr(demo, "_jimu_last_predicted_place_T_world_obj", None),
    ):
        if value is None:
            continue
        try:
            return np.asarray(value, dtype=np.float32).reshape(4, 4).copy()
        except Exception:
            continue
    return None


def _jimu_runtime_place_prediction(place_choice) -> np.ndarray | None:
    if not isinstance(place_choice, dict):
        return None
    for value in (
        place_choice.get("T_world_obj_desired"),
        getattr(place_choice.get("place_plan", None), "T_world_obj_desired", None),
    ):
        if value is None:
            continue
        try:
            return np.asarray(value, dtype=np.float32).reshape(4, 4).copy()
        except Exception:
            continue
    return None


def record_placed_pose_prediction_error_jimu_source_stack(args, demo, place_choice) -> None:
    predicted_T = _jimu_runtime_place_prediction(place_choice)
    if predicted_T is not None and _is_complex_source_stack_mode(args):
        demo._jimu_last_predicted_place_T_world_obj = predicted_T.copy()
        try:
            args._jimu_last_predicted_place_T_world_obj = predicted_T.copy()
        except Exception:
            pass
        if bool(getattr(args, "jimu_pin_released_piece_to_goal", False)):
            demo._scene_cache_placed_object_world_pose = predicted_T.copy()
            cache_message = "cached predicted final target pose before scene-cache update"
        else:
            cache_message = "remembered predicted final target pose without overriding released pose"
        print(
            f"[jimu-source-stack] {cache_message}: "
            f"object={getattr(args, 'object_name', None)}, "
            f"world translation={np.round(predicted_T[:3, 3], 6).tolist()}"
        )
        if bool(getattr(args, "jimu_snap_released_piece_to_goal_if_valid", False)):
            actual_T = getattr(demo, "_scene_cache_placed_object_world_pose", None)
            snapped_T = _jimu_maybe_snap_released_piece_to_goal_if_valid(
                demo,
                args,
                actual_T,
                predicted_T_override=predicted_T,
            )
            if snapped_T is not None and actual_T is not None and not np.allclose(
                np.asarray(snapped_T, dtype=np.float32).reshape(4, 4),
                np.asarray(actual_T, dtype=np.float32).reshape(4, 4),
                atol=1e-7,
            ):
                demo._scene_cache_placed_object_world_pose = snapped_T.copy()
            if snapped_T is not None and isinstance(place_choice, dict):
                snapped_T = np.asarray(snapped_T, dtype=np.float32).reshape(4, 4).copy()
                place_choice["T_world_obj_desired"] = snapped_T.copy()
                place_plan = place_choice.get("place_plan")
                if place_plan is not None:
                    try:
                        place_plan.T_world_obj_desired = snapped_T.copy()
                    except Exception:
                        pass
                predicted_T = snapped_T.copy()
    original = _ORIGINAL_RECORD_PLACED_POSE_PREDICTION_ERROR
    if callable(original):
        return original(args, demo, place_choice)
    return None


def _select_jimu_parallel_place_source_candidates(place_candidates, args) -> list[dict]:
    ordered = sorted([dict(item) for item in list(place_candidates or [])], key=direct._pre_place_screen_sort_key)
    if not ordered:
        return []
    try:
        limit = max(1, int(getattr(args, "jimu_parallel_grasp_place_max_sources_per_grasp", 1) or 1))
    except Exception:
        limit = 1
    selected: list[dict] = []
    seen: set[tuple] = set()
    def append_unique(item: dict) -> None:
        key = (
            direct._pose_dedupe_key(item.get("pose")),
            direct._pose_dedupe_key(item.get("release_pose", item.get("place_pose"))),
        )
        if key in seen:
            return
        seen.add(key)
        selected.append(item)

    for item in ordered:
        append_unique(item)
        if len(selected) >= limit:
            break
    return selected


def _select_jimu_grid16_parallel_place_source_candidates(place_candidates, args, source_name: str | None) -> list[dict]:
    ordered = sorted([dict(item) for item in list(place_candidates or [])], key=direct._pre_place_screen_sort_key)
    if not ordered:
        return []
    source = str(source_name or "").lower()
    if direct._is_jimu_floor_source_name(source):
        floor_ordered = direct._jimu_floor_sort_place_candidates(ordered)
        try:
            limit = max(1, min(int(getattr(args, "jimu_floor_edge_drop_parallel_place_sources_per_grasp", 9) or 9), 9))
        except Exception:
            limit = 9
        selected: list[dict] = []
        seen: set[tuple] = set()
        for item in floor_ordered:
            key = (
                direct._pose_dedupe_key(item.get("pose")),
                direct._pose_dedupe_key(item.get("release_pose", item.get("place_pose"))),
            )
            if key in seen:
                continue
            seen.add(key)
            selected.append(item)
            if len(selected) >= limit:
                break
        if selected:
            print(
                f"[floor-edge-drop] {source_name}: selected {len(selected)} tilted non-grasped-edge place source(s): "
                + ", ".join(str(item.get("label", "")) for item in selected[:6])
            )
            return selected
    if _jimu_is_triangle_second_layer_role(args, source):
        def triangle_distance_mm(item: dict, token: str) -> float:
            label = str(item.get("label", "") or "").lower()
            match = re.search(rf"{re.escape(token)}_([0-9]+(?:\.[0-9]+)?)mm", label)
            if not match:
                return 9999.0
            try:
                return float(match.group(1))
            except Exception:
                return 9999.0

        def triangle_preferred_distance_key(item: dict, token: str, preferred_mm: tuple[float, ...]) -> tuple:
            distance = triangle_distance_mm(item, token)
            if distance >= 9999.0:
                return (9999.0, 9999, str(item.get("label", "")))
            best_rank = 9999
            best_delta = float("inf")
            for rank, preferred in enumerate(preferred_mm):
                delta = abs(float(distance) - float(preferred))
                if delta < best_delta:
                    best_delta = delta
                    best_rank = rank
            return (best_delta, best_rank, str(item.get("label", "")))

        def triangle_oblique_sort_key(item: dict) -> tuple:
            return (
                triangle_preferred_distance_key(item, "oblique", (15.0, 20.0, 30.0, 60.0)),
                triangle_preferred_distance_key(item, "up", (40.0, 70.0, 100.0)),
                str(item.get("label", "")),
            )

        def family_label(item: dict) -> str:
            raw = str(item.get("jimu_triangle_place_family", "") or "").strip().lower()
            if raw:
                if raw == "side_push":
                    return "horizontal_side_push"
                if raw == "oblique_side":
                    return "oblique_side_push"
                if raw == "topdown":
                    return "vertical_topdown"
                return raw
            label_text = " ".join(
                str(item.get(key, "") or "").lower()
                for key in ("label", "variant_label", "approach_mode")
            )
            if "outside_oblique" in label_text or "oblique" in label_text:
                return "oblique_side_push"
            if "outside_approach" in label_text:
                return "horizontal_side_push"
            if "topdown" in label_text or "vertical" in label_text:
                return "vertical_topdown"
            return "unknown"

        pool_counts: dict[str, int] = {}
        valid_counts: dict[str, int] = {}
        selected: list[dict] = []
        seen: set[tuple] = set()

        def append_unique(item: dict) -> None:
            key = (
                direct._pose_dedupe_key(item.get("pose")),
                direct._pose_dedupe_key(item.get("release_pose", item.get("place_pose"))),
            )
            if key in seen:
                return
            seen.add(key)
            selected.append(item)

        def is_valid_triangle_outside_candidate(item: dict) -> bool:
            label = str(item.get("label", "")).lower()
            if "outside_approach_flip" in label or "outside_oblique_flip" in label:
                return False
            if "topdown_approach" in label or "topdown" in label:
                return True
            approach_dir = _normalize_vec(np.asarray(item.get("jimu_approach_direction_world", []), dtype=np.float32))
            if approach_dir is None:
                return True
            expected = direct._jimu_triangle_second_layer_outside_direction_world(source)
            if expected is None:
                return True
            return float(np.dot(approach_dir, np.asarray(expected, dtype=np.float32).reshape(3))) > 0.9

        for item in ordered:
            family = family_label(item)
            pool_counts[family] = int(pool_counts.get(family, 0)) + 1
            if is_valid_triangle_outside_candidate(item):
                valid_counts[family] = int(valid_counts.get(family, 0)) + 1

        try:
            limit = max(1, int(getattr(args, "jimu_triangle_parallel_place_sources_per_grasp", 12) or 12))
        except Exception:
            limit = 12
        priority_groups = (
            ("outside_approach",),
            ("outside_oblique",),
            ("topdown_approach",),
        )
        side_limit = min(4, max(1, limit // 2))
        remaining_after_side = max(0, limit - side_limit)
        oblique_limit = min(4, max(1, remaining_after_side // 2)) if remaining_after_side > 0 else 0
        topdown_limit = max(0, limit - side_limit - oblique_limit)
        if limit >= 3 and topdown_limit <= 0:
            if side_limit > 1:
                side_limit -= 1
            elif oblique_limit > 1:
                oblique_limit -= 1
            topdown_limit = 1
        group_limits = (
            side_limit,
            oblique_limit,
            topdown_limit,
        )
        for group_index, tokens in enumerate(priority_groups):
            group_count = 0
            group_limit = int(group_limits[min(group_index, len(group_limits) - 1)])
            if group_index == 0:
                group_ordered = sorted(
                    ordered,
                    key=lambda item: triangle_preferred_distance_key(
                        item,
                        "approach",
                        (60.0, 40.0, 25.0, 15.0, 80.0),
                    ),
                )
            elif group_index == 1:
                group_ordered = sorted(ordered, key=triangle_oblique_sort_key)
            else:
                group_ordered = sorted(ordered, key=lambda item: (triangle_distance_mm(item, "approach"), str(item.get("label", ""))))
            for item in group_ordered:
                label = str(item.get("label", "")).lower()
                if not any(token in label for token in tokens):
                    continue
                if not is_valid_triangle_outside_candidate(item):
                    continue
                append_unique(item)
                group_count += 1
                if len(selected) >= limit:
                    break
                if group_count >= group_limit and group_index < len(priority_groups) - 1:
                    break
            if len(selected) >= limit:
                break
        if selected:
            selected_counts: dict[str, int] = {}
            for item in selected:
                family = family_label(item)
                selected_counts[family] = int(selected_counts.get(family, 0)) + 1
            print(
                f"[jimu-grid16] {source_name}: selected {len(selected)} triangle pre-place source(s): "
                f"pool={pool_counts}, valid={valid_counts}, selected_family={selected_counts}; "
                + ", ".join(str(item.get("label", "")) for item in selected)
            )
            return selected
    if _jimu_square_wall_xy_robust_v1_enabled(args, source):
        def square_distance_mm(item: dict) -> float:
            label = str(item.get("label", "") or "").lower()
            match = re.search(r"outside_approach(?:_flip)?_([0-9]+(?:\.[0-9]+)?)mm", label)
            if not match:
                return 9999.0
            try:
                return float(match.group(1))
            except Exception:
                return 9999.0

        budget_wide = _jimu_square_wall_robust_budget_wide(args)
        preferred_mm = (
            (20.0, 25.0, 30.0, 15.0, 40.0, 10.0, 50.0, 60.0)
            if budget_wide
            else (15.0,)
        )
        source_limit = 4 if budget_wide else 1

        def square_robust_key(item: dict) -> tuple:
            distance = square_distance_mm(item)
            preferred_rank = 999
            preferred_delta = 9999.0
            for rank, preferred in enumerate(preferred_mm):
                delta = abs(distance - preferred)
                if delta < preferred_delta:
                    preferred_delta = delta
                    preferred_rank = rank
            yaw = abs(_jimu_grid16_symmetry_yaw_deg(item))
            yaw_rank = 0 if direct._yaw_distance_deg(yaw, 0.0) <= 1.0 else 1 if direct._yaw_distance_deg(yaw, 180.0) <= 1.0 else 9
            label = str(item.get("label", "") or "").lower()
            flip_rank = 1 if "outside_approach_flip" in label else 0
            return (flip_rank, yaw_rank, preferred_rank, preferred_delta, str(item.get("label", "")))

        selected: list[dict] = []
        seen: set[tuple] = set()
        for item in sorted(ordered, key=square_robust_key):
            label = str(item.get("label", "") or "").lower()
            if "outside_approach" not in label:
                continue
            if "outside_approach_flip" in label:
                continue
            yaw = abs(_jimu_grid16_symmetry_yaw_deg(item))
            if direct._yaw_distance_deg(yaw, 0.0) > 1.0 and direct._yaw_distance_deg(yaw, 180.0) > 1.0:
                continue
            key = (
                direct._pose_dedupe_key(item.get("pose")),
                direct._pose_dedupe_key(item.get("release_pose", item.get("place_pose"))),
            )
            if key in seen:
                continue
            seen.add(key)
            selected.append(item)
            if len(selected) >= source_limit:
                break
        if selected:
            print(
                f"[square-robust] {source_name}: selected {len(selected)} generic outside-in pre-place source(s): "
                + ", ".join(str(item.get("label", "")) for item in selected)
            )
            return selected
    if "_wall_ext_" in source and ("_right_l" in source or "_left_l" in source):
        selected: list[dict] = []
        seen: set[tuple] = set()
        source_order = (False,)
        symmetry_targets = (0.0, 180.0) if bool(getattr(args, "jimu_grid16_relation_profile", False)) else (0.0,)
        for prefer_flip in source_order:
            for target_yaw in symmetry_targets:
                for item in ordered:
                    label = str(item.get("label", "")).lower()
                    if "outside_approach" not in label:
                        continue
                    is_flip = "outside_approach_flip" in label
                    if is_flip != prefer_flip:
                        continue
                    yaw = direct._variant_yaw_deg_from_labels(item.get("variant_label"), item.get("label"))
                    if direct._yaw_distance_deg(yaw, float(target_yaw)) > 1.0:
                        continue
                    key = (
                        direct._pose_dedupe_key(item.get("pose")),
                        direct._pose_dedupe_key(item.get("release_pose", item.get("place_pose"))),
                    )
                    if key in seen:
                        continue
                    seen.add(key)
                    selected.append(item)
        if selected:
            side = "right" if "_right_l" in source else "left"
            print(
                f"[jimu-grid16] {source_name}: selected {len(selected)} exterior pre-place source(s) "
                f"for {side} cap wall: {', '.join(str(item.get('label', '')) for item in selected)}"
            )
            return selected
    return _select_jimu_parallel_place_source_candidates(ordered, args)


def _jimu_parallel_yaw_biases_for_source(source_name: str | None) -> tuple[float, ...]:
    return (0.0,)


def _jimu_grid16_symmetry_yaw_deg(item: dict | None) -> float:
    if not item:
        return 0.0
    try:
        return float(
            direct._variant_yaw_deg_from_labels(
                item.get("variant_label"),
                item.get("label"),
            )
        )
    except Exception:
        return 0.0


def _jimu_grid16_effective_place_lateral_offset_m(grasp_candidate: dict, place_candidate: dict) -> float | None:
    if not bool(grasp_candidate.get("jimu_grid16_relation", False)):
        return None
    try:
        grasp_lateral = float(grasp_candidate.get("grid_lateral_offset_m", 0.0) or 0.0)
    except Exception:
        return None
    yaw_deg = _jimu_grid16_symmetry_yaw_deg(place_candidate)
    if direct._yaw_distance_deg(yaw_deg, 180.0) <= 1.0:
        return -grasp_lateral
    if direct._yaw_distance_deg(yaw_deg, 0.0) <= 1.0:
        return grasp_lateral
    return None


def _jimu_grid16_offset_pair_penalty(grasp_candidate: dict, place_candidate: dict) -> tuple[bool, float, str]:
    if not bool(grasp_candidate.get("jimu_grid16_relation", False)):
        return True, 0.0, "not_grid16"
    place_lateral = _jimu_grid16_effective_place_lateral_offset_m(grasp_candidate, place_candidate)
    if place_lateral is None:
        return False, 0.0, "unsupported_symmetry"
    grasp_lateral = float(grasp_candidate.get("grid_lateral_offset_m", 0.0) or 0.0)
    grasp_bias = float(grasp_candidate.get("grid_approach_bias_m", 0.0) or 0.0)
    if abs(abs(grasp_lateral) - abs(place_lateral)) > 0.0025:
        return (
            False,
            0.0,
            f"lateral_magnitude_mismatch grasp={grasp_lateral:+.3f} place={place_lateral:+.3f}",
        )
    magnitude_penalty = 25.0 * round(abs(grasp_lateral) * 100.0)
    bias_penalty = 60.0 * round(abs(grasp_bias) * 100.0)
    reverse_penalty = 12.0 if abs(grasp_lateral) > 1e-6 and np.sign(grasp_lateral) != np.sign(place_lateral) else 0.0
    symmetry_penalty = 20.0 if reverse_penalty > 0.0 else 0.0
    return True, float(magnitude_penalty + bias_penalty + reverse_penalty + symmetry_penalty), "ok"


def _jimu_parallel_candidate_goal_valid(
    demo,
    args,
    source_name: str | None,
    place_candidate: dict,
) -> tuple[bool, str]:
    if not bool(getattr(args, "jimu_reject_place_candidates_not_matching_goal_pose", True)):
        return True, "disabled"
    goal_T = _jimu_goal_pose_for_role(demo, args, source_name)
    if goal_T is None:
        return True, "missing_goal"
    candidate_T = place_candidate.get("T_world_obj_desired")
    if candidate_T is None:
        return False, "missing_candidate_pose"
    try:
        candidate_T = np.asarray(candidate_T, dtype=np.float32).reshape(4, 4)
    except Exception:
        return False, "invalid_candidate_pose"
    pos_err_m, rot_err_deg = _jimu_goal_preview_pose_errors(candidate_T, goal_T)
    if _jimu_is_triangle_second_layer_role(args, source_name) and rot_err_deg > 1e-3:
        try:
            triangle_extents = _load_scaled_jimu_triangle_extents()
            height_idx = int(np.argmax(np.asarray(triangle_extents, dtype=np.float32).reshape(3)))
            R_local_height_180 = np.eye(4, dtype=np.float32)
            for axis_idx in range(3):
                if int(axis_idx) != int(height_idx):
                    R_local_height_180[int(axis_idx), int(axis_idx)] = -1.0
            sym_goal_T = (np.asarray(goal_T, dtype=np.float32).reshape(4, 4) @ R_local_height_180).astype(np.float32)
            sym_pos_err_m, sym_rot_err_deg = _jimu_goal_preview_pose_errors(candidate_T, sym_goal_T)
            if (sym_pos_err_m, sym_rot_err_deg) < (pos_err_m, rot_err_deg):
                pos_err_m, rot_err_deg = sym_pos_err_m, sym_rot_err_deg
        except Exception:
            pass
    pos_tol_m = float(max(getattr(args, "jimu_candidate_goal_pos_tol_m", 0.005), 0.0))
    rot_tol_deg = float(max(getattr(args, "jimu_candidate_goal_rot_tol_deg", 5.0), 0.0))
    place_candidate["jimu_goal_pos_err_m"] = float(pos_err_m)
    place_candidate["jimu_goal_rot_err_deg"] = float(rot_err_deg)
    if pos_err_m > pos_tol_m or rot_err_deg > rot_tol_deg:
        return (
            False,
            f"goal_mismatch pos={pos_err_m * 1000.0:.1f}mm/{pos_tol_m * 1000.0:.1f}mm "
            f"rot={rot_err_deg:.2f}deg/{rot_tol_deg:.2f}deg",
        )
    return True, f"goal_match pos={pos_err_m * 1000.0:.1f}mm rot={rot_err_deg:.2f}deg"


def _jimu_grid16_relation_profile_enabled(args) -> bool:
    return bool(getattr(args, "jimu_grid16_relation_profile", False))


def _jimu_square_wall_xy_robust_v1_enabled(args, source_name: str | None) -> bool:
    source = direct.curobo_wrapper.normalize_object_name(source_name)
    if not bool(getattr(args, "jimu_square_wall_xy_robust_v1", False)):
        return False
    if source not in set(_jimu_all_pick_roles()):
        return False
    if not direct._is_jimu_wall_source_name(source):
        return False
    if _jimu_is_triangle_second_layer_role(args, source):
        return False
    return True


def _jimu_square_wall_robust_budget_wide(args) -> bool:
    budget = str(getattr(args, "jimu_square_wall_robust_wide_budget", "auto") or "auto").lower()
    fast_v2 = bool(getattr(args, "jimu_square_wall_robust_fast_v2", True))
    if budget == "on":
        return True
    if budget == "auto" and not fast_v2:
        return True
    return False


def _append_jimu_square_wall_robust_report(args, source_name: str | None, payload: dict[str, Any]) -> None:
    if not _jimu_square_wall_xy_robust_v1_enabled(args, source_name):
        return
    try:
        report_dir = Path(str(getattr(args, "jimu_square_wall_robust_report_dir", "D:/codex_media/jimu") or "D:/codex_media/jimu")).expanduser()
        report_dir.mkdir(parents=True, exist_ok=True)
        run_name = Path(str(getattr(args, "debug_dir", "") or "jimu_run")).name or "jimu_run"
        path = report_dir / f"{run_name}_square_wall_xy_robust_v1.jsonl"
        record = {
            "timestamp_s": round(time.time(), 3),
            "source_name": str(source_name or ""),
            **dict(payload),
        }
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        setattr(args, "_jimu_square_wall_robust_report_path", str(path))
    except Exception as exc:
        print(f"[square-robust] failed to write report for {source_name}: {type(exc).__name__}: {exc}")


def _jimu_grid_relation_count(args) -> int:
    try:
        count = max(16, min(64, int(getattr(args, "jimu_grid_relation_count", 16) or 16)))
        if bool(getattr(args, "jimu_square_wall_xy_robust_v1", False)):
            budget = str(getattr(args, "jimu_square_wall_robust_wide_budget", "auto") or "auto").lower()
            if budget == "on" or _jimu_square_wall_robust_budget_wide(args):
                count = max(count, 64)
            elif bool(getattr(args, "jimu_square_wall_robust_fast_v2", True)) and budget == "auto":
                count = 48
        return count
    except Exception:
        return 16


def _jimu_grid16_pregrasp_lift_m(base_grasp_pose, base_pregrasp_pose, args) -> float:
    if base_grasp_pose is not None and base_pregrasp_pose is not None:
        try:
            grasp_p = direct.targeted.base.flatten_np(base_grasp_pose.p)[:3].astype(np.float32)
            pregrasp_p = direct.targeted.base.flatten_np(base_pregrasp_pose.p)[:3].astype(np.float32)
            lift = float(pregrasp_p[2] - grasp_p[2])
            if np.isfinite(lift) and lift > 0.005:
                return lift
        except Exception:
            pass
    return float(max(getattr(args, "vertical_place_hover_height_m", 0.08), 0.04))


def _jimu_local_axis_rotation(axis_index: int, angle_deg: float) -> np.ndarray:
    axis_index = int(axis_index)
    angle = float(np.deg2rad(float(angle_deg)))
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    if axis_index == 0:
        return np.asarray([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float32)
    if axis_index == 1:
        return np.asarray([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
    return np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def _jimu_grid16_relation_bases(source_name: str | None, candidates: list[dict]) -> tuple[dict | None, dict | None]:
    source = str(source_name or "").lower()
    place_first = [
        dict(item)
        for item in list(candidates or [])
        if bool(item.get("place_first", False)) or "place_first" in str(item.get("label", "")).lower()
    ]
    raw_topdown = [
        dict(item)
        for item in list(candidates or [])
        if not bool(item.get("place_first", False))
        and "place_first" not in str(item.get("label", "")).lower()
        and "tilt" not in str(item.get("label", "")).lower()
    ]
    is_left_cap_wall = "_wall_ext_" in source and "_left_l" in source
    is_right_cap_wall = "_wall_ext_" in source and "_right_l" in source
    is_cap_wall = is_left_cap_wall or is_right_cap_wall

    def label_text(item: dict) -> str:
        return str(item.get("label", "") or "").lower()

    primary = None
    if is_left_cap_wall:
        primary = next(
            (
                item
                for item in place_first
                if "long_flip" not in label_text(item) and "flat_topdown_long" in label_text(item)
            ),
            None,
        )
        if primary is None:
            primary = next((item for item in place_first if "long_flip" not in label_text(item)), None)
    if primary is None and is_right_cap_wall:
        primary = next((item for item in raw_topdown if "grasp_direct_lift_20mm" in label_text(item)), None)
        if primary is None:
            primary = next((item for item in raw_topdown if "grasp_direct_lift_10mm" in label_text(item)), None)
    if primary is None:
        primary = next(
            (
                item
                for item in raw_topdown
                if label_text(item) == "grasp_direct" or label_text(item).endswith("_grasp_direct")
            ),
            None,
        )
    if primary is None:
        primary = next((item for item in place_first if "long_flip" not in label_text(item)), None)
    if primary is None:
        primary = raw_topdown[0] if raw_topdown else place_first[0] if place_first else None

    backup = next((item for item in place_first if "long_flip" in str(item.get("label", "")).lower()), None)
    if backup is None:
        backup = next((item for item in place_first if item is not primary), None)
    if backup is None:
        backup = next((item for item in raw_topdown if item is not primary), primary)
    return primary, backup


def _jimu_grid16_relation_candidates_from_bases(demo, args, source_name: str, candidates: list[dict]) -> list[dict]:
    primary, backup = _jimu_grid16_relation_bases(source_name, candidates)
    if primary is None or primary.get("pose") is None:
        print(f"[jimu-grid16] {source_name}: no usable base grasp; keeping original candidates")
        return []
    try:
        obj_p, obj_q = demo.get_obj_pose()
        T_world_obj = direct.targeted.base.pose_to_matrix(obj_p, obj_q).astype(np.float32)
    except Exception as exc:
        print(f"[jimu-grid16] {source_name}: failed to read current object pose: {exc}; keeping original candidates")
        return []

    target_count = _jimu_grid_relation_count(args)
    lateral_offsets = [0.0, -0.01, 0.01, -0.02, 0.02]
    approach_bias_offsets = [0.0, -0.02, 0.02]
    grid_specs = [
        (lat, bias, 2, 0.0, primary, "main")
        for bias in approach_bias_offsets
        for lat in lateral_offsets
    ]
    grid_specs.append((0.0, 0.0, 2, 0.0, backup if backup is not None else primary, "long_flip_backup"))
    if target_count > 16:
        source_lower = str(source_name or "").lower()
        preferred_signs = (-1.0, 1.0)
        if "_wall_ext_" in source_lower and "_right_l" in source_lower:
            preferred_signs = (1.0, -1.0)
        elif "_wall_ext_" in source_lower and "_left_l" in source_lower:
            preferred_signs = (-1.0, 1.0)
        backup_base = backup if backup is not None else primary

        def signed_offsets(magnitudes: tuple[float, ...]) -> list[float]:
            offsets: list[float] = []
            for magnitude in magnitudes:
                for sign in preferred_signs:
                    offsets.append(float(sign) * float(magnitude))
            return offsets

        extra_specs = []
        for offset in signed_offsets((0.005, 0.015, 0.025, 0.030)):
            extra_specs.append((offset, 0.0, 2, 0.0, primary, "lateral_refine"))
        for offset in signed_offsets((0.010, 0.015, 0.020)):
            extra_specs.append((offset, 0.0, 2, 0.0, backup_base, "sym_lateral"))
        extra_specs.extend(
            [
                (0.0, -0.010, 2, 0.0, primary, "fine_approach"),
                (0.0, 0.010, 2, 0.0, primary, "fine_approach"),
            ]
        )
        if target_count > 32:
            tilt_specs = []
            for axis_index, axis_name in ((0, "tilt_lat_axis"), (1, "tilt_bias_axis")):
                for angle_deg in (10.0, -10.0, 20.0, -20.0, 30.0, -30.0):
                    tilt_specs.append((0.0, 0.0, axis_index, angle_deg, primary, axis_name))
            for offset in signed_offsets((0.010, 0.020)):
                for angle_deg in (10.0, -10.0):
                    tilt_specs.append((offset, 0.0, 0, angle_deg, primary, "lateral_tilt"))
                    tilt_specs.append((offset, 0.0, 1, angle_deg, primary, "lateral_bias_tilt"))
            for angle_deg in (10.0, -10.0, 20.0, -20.0):
                tilt_specs.append((0.0, 0.0, 0, angle_deg, backup_base, "sym_tilt"))
            extra_specs.extend(tilt_specs)
        if _jimu_square_wall_xy_robust_v1_enabled(args, source_name):
            robust_specs = []
            for offset in signed_offsets((0.035, 0.040)):
                robust_specs.append((offset, 0.0, 2, 0.0, primary, "robust_lateral_boundary"))
            for bias in (-0.030, 0.030):
                robust_specs.append((0.0, bias, 2, 0.0, primary, "robust_approach_boundary"))
            for angle_deg in (5.0, -5.0):
                robust_specs.append((0.0, 0.0, 0, angle_deg, primary, "robust_micro_tilt"))
            extra_specs.extend(robust_specs)
        grid_specs.extend(extra_specs[: target_count - len(grid_specs)])

    out: list[dict] = []
    for idx, (lateral_offset, approach_bias, tilt_axis_index, tilt_deg, base, kind) in enumerate(grid_specs):
        try:
            base_pose = base["pose"]
            T_world_tcp = direct._pose_to_matrix_from_pose_obj(base_pose).astype(np.float32)
            lateral_axis = _normalize_vec(T_world_tcp[:3, 0])
            bias_axis = _normalize_vec(T_world_tcp[:3, 1])
            if lateral_axis is None or bias_axis is None:
                continue
            shifted_T = T_world_tcp.copy()
            shifted_T[:3, 3] = (
                T_world_tcp[:3, 3]
                + lateral_axis * float(lateral_offset)
                + bias_axis * float(approach_bias)
            ).astype(np.float32)
            if abs(float(tilt_deg)) > 1e-6:
                shifted_T[:3, :3] = (
                    shifted_T[:3, :3]
                    @ _jimu_local_axis_rotation(int(tilt_axis_index), float(tilt_deg))
                ).astype(np.float32)
            grasp_pose = direct._pose_from_world_matrix(shifted_T)
            lift = _jimu_grid16_pregrasp_lift_m(base.get("pose"), base.get("pregrasp_pose"), args)
            pregrasp_pose = direct.targeted.base.make_pose_with_position(
                grasp_pose,
                (shifted_T[:3, 3] + np.array([0.0, 0.0, lift], dtype=np.float32)).astype(np.float32),
            )
            T_tcp_obj = (np.linalg.inv(shifted_T).astype(np.float32) @ T_world_obj).astype(np.float32)
            label = (
                f"grasp_direct_jimu_grid16_r{idx:02d}_{kind}"
                f"_lat_{int(round(float(lateral_offset) * 1000.0)):+d}mm"
                f"_approach_{int(round(float(approach_bias) * 1000.0)):+d}mm"
                f"_tilt_{float(tilt_deg):+.0f}deg"
            )
            item = dict(base)
            item.update(
                {
                    "label": label,
                    "pose": grasp_pose,
                    "pregrasp_pose": pregrasp_pose,
                    "T_tcp_obj": T_tcp_obj,
                    "grasp_axis_shift_m": float(lateral_offset),
                    "grasp_z_lift_m": 0.0,
                    "grasp_approach_roll_deg": 0.0,
                    "place_first": True,
                    "jimu_grid16_relation": True,
                    "grid_lateral_offset_m": float(lateral_offset),
                    "grid_approach_bias_m": float(approach_bias),
                    "grid_tilt_axis_index": int(tilt_axis_index),
                    "grid_tilt_deg": float(tilt_deg),
                    "grid_pregrasp_lift_m": float(lift),
                    "grid_base_label": str(base.get("label", "")),
                    "grid_relation_index": int(idx),
                }
            )
            if "_wall_ext_" in str(source_name or "").lower() and "_left_l" in str(source_name or "").lower():
                item["jimu_parallel_yaw_bias_deg"] = 90.0
                item["grid_yaw_bias_deg"] = 90.0
            for stale_key in (
                "q_pregrasp",
                "q_grasp",
                "_winner_preselect_pregrasp_success",
                "_winner_preselect_grasp_success",
                "_winner_preselect_q_pregrasp",
                "_winner_preselect_q_grasp",
                "_winner_preselect_grasp_approach_q_path",
                "_winner_preselect_pregrasp_ik_score",
                "_winner_preselect_grasp_ik_score",
            ):
                item.pop(stale_key, None)
            out.append(item)
        except Exception as exc:
            print(f"[jimu-grid16] {source_name}: skipped grid candidate {idx}: {type(exc).__name__}: {exc}")
    if len(out) != target_count:
        print(f"[jimu-grid16] {source_name}: built {len(out)}/{target_count} candidates; keeping original candidates")
        return []
    offsets_text = ", ".join(
        f"r{int(item['grid_relation_index']):02d}:lat={float(item['grid_lateral_offset_m']) * 1000.0:+.0f}mm,"
        f"approach={float(item['grid_approach_bias_m']) * 1000.0:+.0f}mm,"
        f"tilt={float(item.get('grid_tilt_deg', 0.0) or 0.0):+.0f}deg"
        for item in out
    )
    print(f"[jimu-grid16] {source_name}: enabled {target_count} bound relation candidates: {offsets_text}")
    print(
        f"[jimu-grid16] {source_name}: base primary={primary.get('label', '')}, "
        f"backup={backup.get('label', '') if backup is not None else ''}"
    )
    print("[jimu-grid16] labels: " + ", ".join(str(item.get("label", "")) for item in out))
    return out


def build_direct_grasp_candidates_jimu_grid16(
    demo,
    args,
    *,
    bridge_mod=None,
    scene_capture_cache=None,
    place_state_cache=None,
):
    original = _ORIGINAL_BUILD_DIRECT_GRASP_CANDIDATES
    if original is None:
        return []
    candidates = list(
        original(
            demo,
            args,
            bridge_mod=bridge_mod,
            scene_capture_cache=scene_capture_cache,
            place_state_cache=place_state_cache,
        )
        or []
    )
    source_name = direct.curobo_wrapper.normalize_object_name(direct._current_source_object_name(args))
    if (
        not _jimu_grid16_relation_profile_enabled(args)
        or source_name not in set(_jimu_all_pick_roles())
        or not direct._is_jimu_wall_source_name(source_name)
    ):
        return candidates
    if _jimu_is_triangle_second_layer_role(args, source_name) or any(
        "triangle" in str(item.get("label", "")).lower() for item in candidates
    ):
        return candidates
    grid_candidates = _jimu_grid16_relation_candidates_from_bases(demo, args, source_name, candidates)
    return grid_candidates if grid_candidates else candidates


def _apply_jimu_grid16_stability_order(args, pair_records: list[dict], source_name: str | None) -> list[dict]:
    square_robust = _jimu_square_wall_xy_robust_v1_enabled(args, source_name)
    out: list[dict] = []
    for record in list(pair_records or []):
        item = dict(record)
        grasp_candidate = dict(item.get("grasp_candidate") or {})
        if bool(grasp_candidate.get("jimu_grid16_relation", False)):
            raw_relation_index = grasp_candidate.get("grid_relation_index", 99)
            relation_index = 99 if raw_relation_index is None else int(raw_relation_index)
            lateral_offset = abs(float(grasp_candidate.get("grid_lateral_offset_m", 0.0) or 0.0))
            approach_bias = abs(float(grasp_candidate.get("grid_approach_bias_m", 0.0) or 0.0))
            tilt_deg = abs(float(grasp_candidate.get("grid_tilt_deg", 0.0) or 0.0))
            place_candidate = dict(item.get("place_candidate") or {})
            symmetry_yaw = abs(_jimu_grid16_symmetry_yaw_deg(place_candidate))
            symmetry_penalty = 0.0
            if direct._yaw_distance_deg(symmetry_yaw, 180.0) <= 1.0:
                symmetry_penalty = 20.0
            elif direct._yaw_distance_deg(symmetry_yaw, 0.0) > 1.0:
                symmetry_penalty = 80.0
            pair_ok, offset_pair_penalty, offset_pair_reason = _jimu_grid16_offset_pair_penalty(
                grasp_candidate,
                place_candidate,
            )
            if not pair_ok:
                offset_pair_penalty = 100000.0
            backup_penalty = 2.0 if relation_index >= 15 else 0.0
            if square_robust:
                place_candidate = dict(item.get("place_candidate") or {})
                release_pos_err_m = abs(float(place_candidate.get("jimu_goal_pos_err_m", 0.0) or 0.0))
                release_rot_err_deg = abs(float(place_candidate.get("jimu_goal_rot_err_deg", 0.0) or 0.0))
                transport_joint_norm = abs(float(place_candidate.get("transport_joint_norm", 0.0) or 0.0))
                pre_place_label = str(place_candidate.get("label", "") or "").lower()
                long_standoff_penalty = 0.0
                match = re.search(r"outside_approach(?:_flip)?_([0-9]+(?:\.[0-9]+)?)mm", pre_place_label)
                if match:
                    try:
                        distance_mm = float(match.group(1))
                        long_standoff_penalty = max(0.0, distance_mm - 30.0) * 0.35
                    except Exception:
                        long_standoff_penalty = 0.0
                inside_out_penalty = 100000.0 if "outside_approach_flip" in pre_place_label else 0.0
                stability_penalty = (
                    8.0 * float(relation_index)
                    + 35.0 * float(round(lateral_offset * 100.0))
                    + 35.0 * float(round(approach_bias * 100.0))
                    + 8.0 * float(tilt_deg)
                    + 250.0 * float(release_pos_err_m)
                    + 0.8 * float(release_rot_err_deg)
                    + 0.4 * float(transport_joint_norm)
                    + float(long_standoff_penalty)
                    + float(symmetry_penalty)
                    + float(offset_pair_penalty)
                    + float(inside_out_penalty)
                    + backup_penalty
                )
                item["square_wall_xy_robust_v1_score_terms"] = {
                    "relation_index_penalty": 8.0 * float(relation_index),
                    "lateral_penalty": 35.0 * float(round(lateral_offset * 100.0)),
                    "approach_penalty": 35.0 * float(round(approach_bias * 100.0)),
                    "tilt_penalty": 8.0 * float(tilt_deg),
                    "release_pos_err_mm": round(release_pos_err_m * 1000.0, 3),
                    "release_rot_err_deg": round(release_rot_err_deg, 3),
                    "long_standoff_penalty": round(float(long_standoff_penalty), 3),
                    "inside_out_penalty": round(float(inside_out_penalty), 3),
                }
            else:
                stability_penalty = (
                    100.0 * float(relation_index)
                    + 10.0 * float(round(lateral_offset * 100.0))
                    + 50.0 * float(round(approach_bias * 100.0))
                    + 6.0 * float(tilt_deg)
                    + float(symmetry_penalty)
                    + float(offset_pair_penalty)
                    + backup_penalty
                )
            item["score"] = float(item.get("score", 0.0) or 0.0) + float(stability_penalty)
            item["grid16_stability_order_penalty"] = float(stability_penalty)
            place_candidate["grid16_stability_order_penalty"] = float(stability_penalty)
            place_candidate["grid16_symmetry_yaw_penalty"] = float(symmetry_penalty)
            place_candidate["grid_offset_pair_valid"] = bool(pair_ok)
            place_candidate["grid_offset_pair_penalty"] = float(offset_pair_penalty)
            place_candidate["grid_offset_pair_reason"] = str(offset_pair_reason)
            item["place_candidate"] = place_candidate
        out.append(item)
    before = [
        str((rec.get("grasp_candidate") or {}).get("label", ""))
        for rec in list(pair_records or [])[:5]
    ]
    after_records = sorted(out, key=lambda rec: float(rec.get("score", 0.0) or 0.0))
    after = [
        str((rec.get("grasp_candidate") or {}).get("label", ""))
        for rec in after_records[:5]
    ]
    if before != after:
        print(f"[jimu-grid16] {source_name}: stability reordered pair records; before={before}; after={after}")
    return out


def _jimu_tilt_abs_relation_label(label: str) -> str:
    text = str(label or "").lower()
    # Jimu plates are symmetric for the paired-relation screen: a +tilt and a
    # -tilt with the same magnitude should share the same hover/release bucket.
    text = re.sub(
        r"tilt_(?:toward|away)_robot_([+-]?\d+(?:\.\d+)?)deg",
        lambda m: f"tilt_abs_{abs(float(m.group(1))):.1f}deg",
        text,
    )
    text = re.sub(
        r"tilt_([+-]?\d+(?:\.\d+)?)deg",
        lambda m: f"tilt_abs_{abs(float(m.group(1))):.1f}deg",
        text,
    )
    text = re.sub(r"tilt_([+-]?\d+(?:\.\d+)?)(?=_(?:x|y|shift|lift|yaw|$))", lambda m: f"tilt_abs_{abs(float(m.group(1))):.1f}", text)
    return text


def fast_chain_relation_match_key_jimu(item: dict | None, source_name: str | None) -> tuple:
    source = direct.curobo_wrapper.normalize_object_name(source_name)
    if source not in set(_jimu_all_pick_roles()):
        original = _ORIGINAL_FAST_CHAIN_RELATION_MATCH_KEY
        if original is None:
            return ("label", "" if item is None else str(item.get("label", "") or ""))
        return original(item, source_name)
    label = "" if item is None else str(item.get("label", "") or "")
    return ("jimu_tilt_abs_label", _jimu_tilt_abs_relation_label(label))


def fast_chain_rank_paired_relation_candidates_jimu(
    planner,
    demo,
    bridge_mod,
    args,
    scene_capture_cache,
    place_state_cache,
    rule,
    grasp_relation_candidates,
    start_q,
    *,
    source_name: str | None,
    label: str,
    disabled_world_collision_links: list[str] | None,
):
    original = _ORIGINAL_FAST_CHAIN_RANK_PAIRED_RELATION_CANDIDATES
    source = direct.curobo_wrapper.normalize_object_name(source_name)
    if (
        source not in set(_jimu_all_pick_roles())
        or not bool(getattr(args, "jimu_parallel_grasp_place", True))
    ):
        if original is None:
            return [], {"status": "NO_ORIGINAL_FAST_CHAIN_RANKER"}
        return original(
            planner,
            demo,
            bridge_mod,
            args,
            scene_capture_cache,
            place_state_cache,
            rule,
            grasp_relation_candidates,
            start_q,
            source_name=source_name,
            label=label,
            disabled_world_collision_links=disabled_world_collision_links,
        )

    relation_slots = direct._fast_chain_relation_ik_slots(args)
    if _jimu_is_triangle_second_layer_role(args, source):
        disabled_world_collision_links = direct._post_grasp_lift_disabled_world_links(
            planner,
            disabled_world_collision_links,
        )
        disabled_world_collision_links = sorted(set(disabled_world_collision_links or []) | {"attached_object"})
        print(
            f"[winner_chain] {source} triangle place IK uses contact-tolerant attached payload screening: "
            f"{disabled_world_collision_links}"
        )
    records: list[dict] = []
    missing_place_count = 0
    missing_relation_count = 0
    skipped_grasp_chain_count = 0
    goal_filtered_count = 0
    offset_pair_filtered_count = 0
    offset_pair_filter_examples: list[str] = []
    goal_filter_examples: list[str] = []
    triangle_family_debug: dict[str, dict[str, Any]] = {}

    def triangle_family(item: dict | None) -> str:
        if not _jimu_is_triangle_second_layer_role(args, source):
            return "not_triangle"
        if not isinstance(item, dict):
            return "unknown"
        raw = str(item.get("jimu_triangle_place_family", "") or "").strip().lower()
        if raw:
            if raw == "side_push":
                return "horizontal_side_push"
            if raw == "oblique_side":
                return "oblique_side_push"
            if raw == "topdown":
                return "vertical_topdown"
            return raw
        text = " ".join(str(item.get(key, "") or "").lower() for key in ("label", "variant_label", "approach_mode"))
        if "outside_oblique" in text or "oblique" in text:
            return "oblique_side_push"
        if "outside_approach" in text:
            return "horizontal_side_push"
        if "topdown" in text or "vertical" in text:
            return "vertical_topdown"
        return "unknown"

    def triangle_family_bucket(family: str) -> dict[str, Any]:
        bucket = triangle_family_debug.get(family)
        if not isinstance(bucket, dict):
            bucket = {
                "selected": 0,
                "yaw_expanded": 0,
                "offset_filtered": 0,
                "goal_filtered": 0,
                "records": 0,
                "examples": [],
                "offset_filter_examples": [],
                "goal_filter_examples": [],
                "record_examples": [],
            }
            triangle_family_debug[family] = bucket
        return bucket

    def triangle_family_note(bucket: dict[str, Any], key: str, text: str, limit: int = 4) -> None:
        values = bucket.get(key)
        if not isinstance(values, list):
            values = []
            bucket[key] = values
        if text and len(values) < limit:
            values.append(text)

    for grasp_candidate in list(grasp_relation_candidates or [])[:relation_slots]:
        if grasp_candidate.get("T_tcp_obj") is None:
            missing_relation_count += 1
            continue
        if not (
            bool(grasp_candidate.get("_winner_preselect_pregrasp_success", False))
            and bool(grasp_candidate.get("_winner_preselect_grasp_success", False))
            and bool(grasp_candidate.get("_winner_preselect_grasp_approach_q_path"))
        ):
            skipped_grasp_chain_count += 1
            continue
        place_candidates = direct._build_direct_place_candidates(
            demo,
            bridge_mod,
            scene_capture_cache,
            rule,
            place_state_cache,
            args,
            T_tcp_obj_override=grasp_candidate.get("T_tcp_obj"),
        )
        if _jimu_grid16_relation_profile_enabled(args):
            source_place_candidates = _select_jimu_grid16_parallel_place_source_candidates(place_candidates, args, source)
        else:
            source_place_candidates = _select_jimu_parallel_place_source_candidates(place_candidates, args)
        if not source_place_candidates:
            missing_place_count += 1
            continue
        if _jimu_is_triangle_second_layer_role(args, source):
            for place_candidate in source_place_candidates:
                bucket = triangle_family_bucket(triangle_family(place_candidate))
                bucket["selected"] = int(bucket.get("selected", 0) or 0) + 1
                triangle_family_note(bucket, "examples", str(place_candidate.get("label", "") or ""))
        parallel_candidates = []
        for place_candidate in source_place_candidates:
            for yaw_bias_deg in _jimu_parallel_yaw_biases_for_source(source):
                family = triangle_family(place_candidate)
                bucket = triangle_family_bucket(family)
                if _jimu_is_triangle_second_layer_role(args, source):
                    bucket["yaw_expanded"] = int(bucket.get("yaw_expanded", 0) or 0) + 1
                grasp_for_place = dict(grasp_candidate)
                try:
                    grasp_for_place["jimu_parallel_yaw_bias_deg"] = (
                        float(grasp_for_place.get("jimu_parallel_yaw_bias_deg", 0.0) or 0.0)
                        + float(yaw_bias_deg)
                    )
                except Exception:
                    grasp_for_place["jimu_parallel_yaw_bias_deg"] = float(yaw_bias_deg)
                parallel_candidate = _make_jimu_parallel_grasp_place_candidate(
                    demo,
                    grasp_for_place,
                    place_candidate,
                    args,
                    rule,
                )
                if parallel_candidate is None:
                    continue
                if abs(float(yaw_bias_deg)) > 1e-6:
                    parallel_candidate["label"] = f"{parallel_candidate.get('label', '')}_goal_yaw_bias_{yaw_bias_deg:+.0f}"
                    parallel_candidate["variant_label"] = (
                        f"{parallel_candidate.get('variant_label', '')}+goal_yaw_bias_{yaw_bias_deg:+.0f}"
                    )
                    parallel_candidate["jimu_parallel_goal_yaw_bias_deg"] = float(yaw_bias_deg)
                if _jimu_grid16_relation_profile_enabled(args):
                    pair_ok, pair_penalty, pair_reason = _jimu_grid16_offset_pair_penalty(
                        grasp_for_place,
                        parallel_candidate,
                    )
                    parallel_candidate["grid_offset_pair_valid"] = bool(pair_ok)
                    parallel_candidate["grid_offset_pair_penalty"] = float(pair_penalty)
                    parallel_candidate["grid_offset_pair_reason"] = str(pair_reason)
                    if not pair_ok:
                        offset_pair_filtered_count += 1
                        if _jimu_is_triangle_second_layer_role(args, source):
                            bucket["offset_filtered"] = int(bucket.get("offset_filtered", 0) or 0) + 1
                            triangle_family_note(
                                bucket,
                                "offset_filter_examples",
                                f"{parallel_candidate.get('label', '')}: {pair_reason}",
                            )
                        if len(offset_pair_filter_examples) < 5:
                            offset_pair_filter_examples.append(
                                f"{parallel_candidate.get('label', '')}: {pair_reason}"
                            )
                        continue
                goal_ok, goal_reason = _jimu_parallel_candidate_goal_valid(
                    demo,
                    args,
                    source,
                    parallel_candidate,
                )
                if not goal_ok:
                    goal_filtered_count += 1
                    if _jimu_is_triangle_second_layer_role(args, source):
                        bucket["goal_filtered"] = int(bucket.get("goal_filtered", 0) or 0) + 1
                        triangle_family_note(
                            bucket,
                            "goal_filter_examples",
                            f"{parallel_candidate.get('label', '')}: {goal_reason}",
                        )
                    if len(goal_filter_examples) < 5:
                        goal_filter_examples.append(f"{parallel_candidate.get('label', '')}: {goal_reason}")
                    continue
                if _jimu_is_triangle_second_layer_role(args, source):
                    bucket["records"] = int(bucket.get("records", 0) or 0) + 1
                    triangle_family_note(bucket, "record_examples", str(parallel_candidate.get("label", "") or ""))
                parallel_candidates.append(parallel_candidate)
        if not parallel_candidates:
            missing_place_count += 1
            continue
        for place_candidate in parallel_candidates:
            records.append(
                {
                    "grasp_candidate": grasp_candidate,
                    "place_candidate": dict(place_candidate),
                    "place_candidates": [dict(item) for item in parallel_candidates],
                    "place_candidate_count": len(parallel_candidates),
                    "relation_token_suffix": "parallel_grasp",
                    "yaw_expansion": True,
                    "place_expansion_kind": "jimu_parallel_grasp",
                }
            )

    debug = {
        "status": "NO_PLACE_CANDIDATES",
        "relation_slots": int(relation_slots),
        "missing_place_count": int(missing_place_count),
        "missing_relation_count": int(missing_relation_count),
        "skipped_grasp_chain_count": int(skipped_grasp_chain_count),
        "goal_filtered_count": int(goal_filtered_count),
        "offset_pair_filtered_count": int(offset_pair_filtered_count),
        "paired_jimu_parallel_grasp_place": True,
        "paired_jimu_parallel_candidate_count": int(len(records)),
        "paired_place_expansion_kind": "jimu_parallel_grasp",
    }
    if _jimu_square_wall_xy_robust_v1_enabled(args, source):
        failure_reason_counts = {
            "missing_place": int(missing_place_count),
            "missing_relation": int(missing_relation_count),
            "skipped_grasp_chain": int(skipped_grasp_chain_count),
            "goal_filtered": int(goal_filtered_count),
            "offset_pair_filtered": int(offset_pair_filtered_count),
        }
        debug.update(
            {
                "square_wall_xy_robust_v1_enabled": True,
                "graph_ik_input_count": int(relation_slots),
                "full_chain_count": 0,
                "low_redundancy": True,
                "failure_reason_counts": failure_reason_counts,
                "feasibility_class": "NO_FULL_IK_RELATION_BOUNDARY",
            }
        )
    if offset_pair_filtered_count:
        print(
            f"[jimu-grid16] {source}: rejected {offset_pair_filtered_count} offset-pair candidate(s); "
            f"examples={offset_pair_filter_examples}"
        )
    if goal_filtered_count:
        print(
            f"[jimu-goal-filter] {source}: rejected {goal_filtered_count} candidate(s) whose carried tile pose "
            f"did not match the structure goal; examples={goal_filter_examples}"
        )
    if _jimu_is_triangle_second_layer_role(args, source) and triangle_family_debug:
        compact = {
            family: {
                "selected": int(values.get("selected", 0) or 0),
                "yaw": int(values.get("yaw_expanded", 0) or 0),
                "offset_filtered": int(values.get("offset_filtered", 0) or 0),
                "goal_filtered": int(values.get("goal_filtered", 0) or 0),
                "records": int(values.get("records", 0) or 0),
            }
            for family, values in sorted(triangle_family_debug.items())
        }
        print(f"[jimu-grid16] {source} triangle family selection summary: {compact}")
    if not records:
        debug["triangle_family_selection_summary"] = triangle_family_debug
        if _jimu_square_wall_xy_robust_v1_enabled(args, source):
            _append_jimu_square_wall_robust_report(
                args,
                source,
                {
                    "stage": "paired_relation",
                    "square_wall_xy_robust_v1_enabled": True,
                    "full_chain_count": 0,
                    "low_redundancy": True,
                    "failure_reason_counts": debug.get("failure_reason_counts", {}),
                    "feasibility_class": "NO_FULL_IK_RELATION_BOUNDARY",
                },
            )
        return [], debug

    print(
        f"[winner_chain] {source} jimu parallel-grasp place IK: "
        f"{len(records)} relation-place candidate(s); keeping grasp TCP rotation and translating to target center"
    )
    pair_records, paired_debug = direct._fast_chain_evaluate_paired_relation_records(
        planner,
        demo,
        args,
        records,
        start_q,
        source_name=source_name,
        label=f"{label}_jimu_parallel_grasp_place",
        disabled_world_collision_links=disabled_world_collision_links,
    )
    paired_debug = dict(paired_debug or {})
    if _jimu_grid16_relation_profile_enabled(args):
        pair_records = _apply_jimu_grid16_stability_order(args, pair_records, source)
    paired_debug["relation_slots"] = int(relation_slots)
    paired_debug["missing_place_count"] = int(missing_place_count)
    paired_debug["missing_relation_count"] = int(missing_relation_count)
    paired_debug["skipped_grasp_chain_count"] = int(skipped_grasp_chain_count)
    paired_debug["goal_filtered_count"] = int(goal_filtered_count)
    paired_debug["offset_pair_filtered_count"] = int(offset_pair_filtered_count)
    paired_debug["paired_jimu_parallel_grasp_place"] = True
    paired_debug["paired_jimu_parallel_candidate_count"] = int(len(records))
    paired_debug["paired_place_expansion_kind"] = "jimu_parallel_grasp"
    paired_debug["triangle_family_selection_summary"] = triangle_family_debug
    if _jimu_grid16_relation_profile_enabled(args):
        grid_slots = list(grasp_relation_candidates or [])[:relation_slots]
        grid_pregrasp_ok = sum(
            1 for item in grid_slots if bool(item.get("_winner_preselect_pregrasp_success", False))
        )
        grid_grasp_ok = sum(
            1 for item in grid_slots if bool(item.get("_winner_preselect_grasp_success", False))
        )
        grid_hover_ok = int(paired_debug.get("paired_hover_success_count", 0) or 0)
        grid_release_ok = int(paired_debug.get("paired_release_success_count", 0) or 0)
        grid_full_ok = int(paired_debug.get("paired_pair_count", 0) or 0)
        paired_debug["grid16_pregrasp_success_count"] = int(grid_pregrasp_ok)
        paired_debug["grid16_grasp_success_count"] = int(grid_grasp_ok)
        paired_debug["grid16_hover_success_count"] = int(grid_hover_ok)
        paired_debug["grid16_release_success_count"] = int(grid_release_ok)
        paired_debug["grid16_full_relation_count"] = int(grid_full_ok)
        if _jimu_square_wall_xy_robust_v1_enabled(args, source):
            failure_reason_counts = {
                "missing_place": int(missing_place_count),
                "missing_relation": int(missing_relation_count),
                "skipped_grasp_chain": int(skipped_grasp_chain_count),
                "goal_filtered": int(goal_filtered_count),
                "offset_pair_filtered": int(offset_pair_filtered_count),
            }
            feasibility_class = (
                "STRICT_CHAIN_AVAILABLE"
                if grid_full_ok > 0
                else "NO_FULL_IK_RELATION_BOUNDARY"
            )
            paired_debug.update(
                {
                    "square_wall_xy_robust_v1_enabled": True,
                    "graph_ik_input_count": int(relation_slots),
                    "full_chain_count": int(grid_full_ok),
                    "low_redundancy": bool(grid_full_ok < 2),
                    "failure_reason_counts": failure_reason_counts,
                    "selected_chain_family": "square_wall_grid_relation",
                    "feasibility_class": feasibility_class,
                }
            )
            _append_jimu_square_wall_robust_report(
                args,
                source,
                {
                    "stage": "paired_relation",
                    "square_wall_xy_robust_v1_enabled": True,
                    "graph_ik_input_count": int(relation_slots),
                    "pregrasp_success_count": int(grid_pregrasp_ok),
                    "grasp_success_count": int(grid_grasp_ok),
                    "hover_success_count": int(grid_hover_ok),
                    "release_success_count": int(grid_release_ok),
                    "full_chain_count": int(grid_full_ok),
                    "low_redundancy": bool(grid_full_ok < 2),
                    "failure_reason_counts": failure_reason_counts,
                    "selected_chain_family": "square_wall_grid_relation",
                    "feasibility_class": feasibility_class,
                    "top_pair_labels": [
                        {
                            "grasp": str((rec.get("grasp_candidate") or {}).get("label", "")),
                            "place": str((rec.get("place_candidate") or {}).get("label", "")),
                            "score": float(rec.get("score", 0.0) or 0.0),
                        }
                        for rec in list(pair_records or [])[:8]
                    ],
                },
            )
        print(
            f"[jimu-grid16] {source} IK summary: "
            f"pregrasp {grid_pregrasp_ok}/{relation_slots}, "
            f"grasp {grid_grasp_ok}/{relation_slots}, "
            f"hover {grid_hover_ok}/{int(paired_debug.get('paired_relation_count', 0) or 0)}, "
            f"release {grid_release_ok}/{int(paired_debug.get('paired_relation_count', 0) or 0)}, "
            f"full {grid_full_ok}/{int(paired_debug.get('paired_relation_count', 0) or 0)}"
        )
    return pair_records, paired_debug


def _jimu_motiongen_success(result) -> bool:
    return bool(getattr(result, "success", False)) and getattr(result, "joint_path", None) is not None


def _record_jimu_motiongen_result(planner, kind: str, result) -> None:
    if planner is None or result is None:
        return
    status = str(getattr(result, "status", "UNKNOWN") or "UNKNOWN")
    success = _jimu_motiongen_success(result)
    counts = getattr(planner, "_jimu_motiongen_status_counts", None)
    failure_counts = getattr(planner, "_jimu_motiongen_failure_status_counts", None)
    success_counts = getattr(planner, "_jimu_motiongen_success_status_counts", None)
    events = getattr(planner, "_jimu_motiongen_status_events", None)
    if not isinstance(counts, dict):
        counts = {}
        planner._jimu_motiongen_status_counts = counts
    if not isinstance(failure_counts, dict):
        failure_counts = {}
        planner._jimu_motiongen_failure_status_counts = failure_counts
    if not isinstance(success_counts, dict):
        success_counts = {}
        planner._jimu_motiongen_success_status_counts = success_counts
    if not isinstance(events, list):
        events = []
        planner._jimu_motiongen_status_events = events
    counts[status] = int(counts.get(status, 0)) + 1
    if success:
        success_counts[status] = int(success_counts.get(status, 0)) + 1
    else:
        failure_counts[status] = int(failure_counts.get(status, 0)) + 1
    if len(events) < 32:
        events.append(
            {
                "kind": str(kind),
                "status": status,
                "success": bool(success),
                "has_path": bool(getattr(result, "joint_path", None) is not None),
            }
        )


def _record_jimu_motiongen_results(planner, kind: str, results) -> None:
    if isinstance(results, (list, tuple)):
        for result in results:
            _record_jimu_motiongen_result(planner, kind, result)
    else:
        _record_jimu_motiongen_result(planner, kind, results)


def _jimu_start_collision_diagnosis(planner, args_ns, candidates, label: str, disabled_world_collision_links):
    if planner is None:
        return None
    candidate_list = list(candidates or [])
    if not candidate_list:
        return None
    first = candidate_list[0]
    if not isinstance(first, dict) or first.get("start_q") is None:
        return None
    start_q = np.asarray(first["start_q"], dtype=np.float32).reshape(-1)[:7]
    disabled = []
    try:
        disabled = direct._set_world_collision_for_links(
            planner,
            disabled_world_collision_links,
            enabled=False,
            label=f"{label}_jimu_start_collision_diag",
        )
        diag = planner.diagnose_start_state_world_collision(start_q)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    finally:
        try:
            direct._set_world_collision_for_links(
                planner,
                disabled,
                enabled=True,
                label=f"{label}_jimu_start_collision_diag",
            )
        except Exception:
            pass
    ablation = []
    valid_after_removing = []
    for item in list((diag or {}).get("ablation", []) or []):
        entry = {
            "removed": str(item.get("removed", "") or ""),
            "valid": bool(item.get("valid", False)),
            "status": str(item.get("status", "") or ""),
        }
        ablation.append(entry)
        if entry["valid"]:
            valid_after_removing.append(entry["removed"])
    group_ablation = []
    obstacle_names = [str(x) for x in list((diag or {}).get("world_obstacle_names", []) or [])]
    group_specs = {
        "virtual_walls": [name for name in obstacle_names if "virtual_side_wall" in name or "virtual_top_wall" in name],
        "assembly_blocks": [
            name
            for name in obstacle_names
            if name.startswith("scene_obstacle_") and "virtual_" not in name
        ],
        "virtual_table": [name for name in obstacle_names if name == "virtual_table_plane"],
        "virtual_walls_and_table": [
            name
            for name in obstacle_names
            if "virtual_side_wall" in name or "virtual_top_wall" in name or name == "virtual_table_plane"
        ],
        "all_scene_obstacles": list(obstacle_names),
    }
    original_world = getattr(planner, "_world", None)
    if original_world is not None and hasattr(planner, "_world_without_obstacles"):
        try:
            for group_name, removed_names in group_specs.items():
                removed_names = [name for name in removed_names if name]
                if not removed_names:
                    continue
                ablated_world = planner._world_without_obstacles(original_world, excluded_names=set(removed_names))
                planner.motion_gen.update_world(ablated_world)
                planner.ik_solver.update_world(ablated_world)
                group_valid, group_status = planner.check_start_state(start_q)
                group_ablation.append(
                    {
                        "removed_group": group_name,
                        "removed": removed_names[:32],
                        "valid": bool(group_valid),
                        "status": str(group_status),
                    }
                )
        except Exception as exc:
            group_ablation.append({"error": f"{type(exc).__name__}: {exc}"})
        finally:
            try:
                planner.motion_gen.update_world(original_world)
                planner.ik_solver.update_world(original_world)
                planner._world = original_world
            except Exception:
                pass
    attached_disabled_diag = None
    source_name = direct.curobo_wrapper.normalize_object_name(getattr(args_ns, "object_name", None))
    if direct._is_jimu_floor_source_name(source_name):
        attached_disabled_diag = {"skipped": "floor_dynamic_link_toggle_native_risk"}
    else:
        try:
            disabled_attached = direct._set_world_collision_for_links(
                planner,
                ["attached_object"],
                enabled=False,
                label=f"{label}_jimu_start_collision_diag_attached_disabled",
            )
            attached_valid, attached_status = planner.check_start_state(start_q)
            attached_disabled_diag = {
                "valid": bool(attached_valid),
                "status": str(attached_status),
                "disabled_links": list(disabled_attached or []),
            }
        except Exception as exc:
            attached_disabled_diag = {"error": f"{type(exc).__name__}: {exc}"}
        finally:
            try:
                direct._set_world_collision_for_links(
                    planner,
                    ["attached_object"],
                    enabled=True,
                    label=f"{label}_jimu_start_collision_diag_attached_disabled",
                )
            except Exception:
                pass
    bottom_z = None
    try:
        bottom_z = direct._attached_sphere_bottom_z(planner, start_q)
    except Exception:
        bottom_z = None
    result = {
        "valid": bool((diag or {}).get("valid", False)),
        "status": str((diag or {}).get("status", "") or ""),
        "world_obstacle_names": [str(x) for x in list((diag or {}).get("world_obstacle_names", []) or [])[:32]],
        "ablation": ablation[:32],
        "group_ablation": group_ablation[:16],
        "attached_disabled_diag": attached_disabled_diag,
        "valid_after_removing": valid_after_removing[:16],
        "attached_sphere_bottom_z": None if bottom_z is None else float(bottom_z),
        "virtual_table_top_z": float(getattr(args_ns, "curobo_table_z_offset", -0.01)),
        "candidate_label": str(first.get("label", "") or ""),
    }
    return result


def profile_plan_to_joint_state_jimu(planner, *args, **kwargs):
    original = _ORIGINAL_PROFILE_PLAN_TO_JOINT_STATE
    if original is None:
        return planner.plan_to_joint_state(*args, **kwargs)
    result = original(planner, *args, **kwargs)
    _record_jimu_motiongen_result(planner, "plan_to_joint_state", result)
    return result


def profile_plan_goalset_to_poses_jimu(planner, *args, **kwargs):
    original = _ORIGINAL_PROFILE_PLAN_GOALSET_TO_POSES
    if original is None:
        return planner.plan_goalset_to_poses(*args, **kwargs)
    result = original(planner, *args, **kwargs)
    _record_jimu_motiongen_result(planner, "plan_goalset_to_poses", result)
    return result


def profile_plan_batch_start_goal_pairs_jimu(planner, *args, **kwargs):
    original = _ORIGINAL_PROFILE_PLAN_BATCH_START_GOAL_PAIRS
    if original is None:
        return planner.plan_batch_start_goal_pairs(*args, **kwargs)
    results = original(planner, *args, **kwargs)
    _record_jimu_motiongen_results(planner, "plan_batch_start_goal_pairs", results)
    return results


def evaluate_curobo_pose_candidates_multi_start_jimu(planner, *args, **kwargs):
    original = _ORIGINAL_EVALUATE_CUROBO_POSE_CANDIDATES_MULTI_START
    if original is None:
        raise RuntimeError("original _evaluate_curobo_pose_candidates_multi_start is not installed")
    label = str(kwargs.get("label", "") or "")
    planner._jimu_motiongen_capture_active = True
    planner._jimu_motiongen_capture_label = label
    planner._jimu_motiongen_status_counts = {}
    planner._jimu_motiongen_failure_status_counts = {}
    planner._jimu_motiongen_success_status_counts = {}
    planner._jimu_motiongen_status_events = []
    planner._jimu_start_collision_diag = None
    winners = original(planner, *args, **kwargs)
    failure_counts = dict(getattr(planner, "_jimu_motiongen_failure_status_counts", {}) or {})
    success_counts = dict(getattr(planner, "_jimu_motiongen_success_status_counts", {}) or {})
    if "MotionGenStatus.INVALID_START_STATE_WORLD_COLLISION" in failure_counts:
        candidates = args[2] if len(args) >= 3 else kwargs.get("candidates", [])
        args_ns = args[1] if len(args) >= 2 else None
        start_diag = _jimu_start_collision_diagnosis(
            planner,
            args_ns,
            candidates,
            label,
            kwargs.get("disabled_world_collision_links"),
        )
        planner._jimu_start_collision_diag = start_diag
        if isinstance(start_diag, dict):
            print(
                f"[jimu-curobo-diag] {label or 'unknown'} start collision diag: "
                f"status={start_diag.get('status')} "
                f"attached_bottom_z={start_diag.get('attached_sphere_bottom_z')} "
                f"valid_if_remove={start_diag.get('valid_after_removing')} "
                f"obstacles={start_diag.get('world_obstacle_names')}"
            )
    if failure_counts or success_counts:
        print(
            f"[jimu-curobo-diag] {label or 'unknown'} MotionGen statuses: "
            f"success={success_counts} failure={failure_counts}"
        )
    return winners


def copy_last_candidate_counts_to_profile_jimu(prof: dict, planner) -> None:
    original = _ORIGINAL_COPY_LAST_CANDIDATE_COUNTS_TO_PROFILE
    if original is not None:
        original(prof, planner)
    if planner is None or not bool(getattr(planner, "_jimu_motiongen_capture_active", False)):
        return
    counts = dict(getattr(planner, "_jimu_motiongen_status_counts", {}) or {})
    failure_counts = dict(getattr(planner, "_jimu_motiongen_failure_status_counts", {}) or {})
    success_counts = dict(getattr(planner, "_jimu_motiongen_success_status_counts", {}) or {})
    events = list(getattr(planner, "_jimu_motiongen_status_events", []) or [])
    if counts:
        prof["motiongen_status_counts"] = counts
        prof["motiongen_failure_status_counts"] = failure_counts
        prof["motiongen_success_status_counts"] = success_counts
        prof["motiongen_status_events"] = events[:16]
        prof["motiongen_diag_label"] = str(getattr(planner, "_jimu_motiongen_capture_label", "") or "")
    start_diag = getattr(planner, "_jimu_start_collision_diag", None)
    if isinstance(start_diag, dict):
        prof["start_collision_diag"] = start_diag
    planner._jimu_motiongen_capture_active = False


def _jimu_grid_axis_positions(dim: float, count: int, radius: float, span_scale: float) -> np.ndarray:
    count = max(1, int(count))
    usable_half = max(0.0, 0.5 * float(dim) * float(span_scale) - 0.5 * float(radius))
    if count <= 1 or usable_half <= 1e-6:
        return np.zeros((1,), dtype=np.float32)
    return np.linspace(-usable_half, usable_half, count, dtype=np.float32)


def _attach_jimu_planar_spheres_to_robot(
    planner,
    q,
    *,
    object_pose_base: np.ndarray,
    dims: np.ndarray,
    radius: float,
    long_count: int,
    wide_count: int,
    span_scale: float,
    world_z_offset: float,
    skip_center: bool = True,
    link_name: str = "attached_object",
) -> bool:
    if not getattr(planner, "collision_enabled", False):
        return False
    planner._invalidate_cuda_graph_batch_ik_solvers()
    torch = planner.mods["torch"]
    q_np = planner._normalize_q(q)
    dims = np.asarray(dims, dtype=np.float32).reshape(3)
    object_pose_base = np.asarray(object_pose_base, dtype=np.float32).reshape(4, 4)
    thin_axis = int(np.argmin(dims))
    plane_axes = sorted([idx for idx in range(3) if idx != thin_axis], key=lambda idx: float(dims[idx]), reverse=True)
    long_axis, wide_axis = int(plane_axes[0]), int(plane_axes[1])
    long_positions = _jimu_grid_axis_positions(float(dims[long_axis]), int(long_count), radius, span_scale)
    wide_positions = _jimu_grid_axis_positions(float(dims[wide_axis]), int(wide_count), radius, span_scale)
    local_centers = []
    for long_pos in long_positions:
        for wide_pos in wide_positions:
            if (
                bool(skip_center)
                and int(long_count) % 2 == 1
                and int(wide_count) % 2 == 1
                and abs(float(long_pos)) <= 1e-7
                and abs(float(wide_pos)) <= 1e-7
            ):
                continue
            center = np.zeros(3, dtype=np.float32)
            center[long_axis] = float(long_pos)
            center[wide_axis] = float(wide_pos)
            local_centers.append(center)
    local_centers = np.asarray(local_centers, dtype=np.float32).reshape(-1, 3)

    joint_state = planner._make_start_state(q_np)
    kin_state = planner.motion_gen.compute_kinematics(joint_state)
    ee_p = planner._to_numpy(kin_state.ee_pose.position).reshape(-1, 3)[0].astype(np.float32)
    ee_q = planner._to_numpy(kin_state.ee_pose.quaternion).reshape(-1, 4)[0].astype(np.float32)
    ee_R = planner._quat_wxyz_to_rotmat(ee_q)
    obj_R = object_pose_base[:3, :3].astype(np.float32)
    obj_p = object_pose_base[:3, 3].astype(np.float32).copy()
    obj_p[2] += float(world_z_offset)
    base_centers = (obj_R @ local_centers.T).T + obj_p.reshape(1, 3)
    ee_centers = ((ee_R.T) @ (base_centers - ee_p.reshape(1, 3)).T).T

    max_spheres = int(planner.motion_gen.robot_cfg.kinematics.kinematics_config.get_number_of_spheres(str(link_name)))
    sphere_tensor = np.zeros((max_spheres, 4), dtype=np.float32)
    sphere_tensor[:, 3] = -10.0
    fill_count = min(int(len(ee_centers)), max_spheres)
    if int(len(ee_centers)) > max_spheres:
        print(
            f"[jimu-curobo] requested {int(len(ee_centers))} attached payload spheres but "
            f"link {link_name} only supports {max_spheres}; increase the robot cfg or lower "
            "jimu-attached-sphere counts to avoid an asymmetric truncated collision model"
        )
    sphere_tensor[:fill_count, :3] = ee_centers[:fill_count]
    sphere_tensor[:fill_count, 3] = float(radius)
    sphere_tensor_t = torch.as_tensor(sphere_tensor, device=planner.tensor_args.device, dtype=planner.tensor_args.dtype)
    planner.motion_gen.attach_spheres_to_robot(
        sphere_radius=0.0,
        sphere_tensor=sphere_tensor_t,
        link_name=str(link_name),
    )
    try:
        planner.ik_solver.attach_object_to_robot(
            sphere_radius=0.0,
            sphere_tensor=sphere_tensor_t.clone(),
            link_name=str(link_name),
        )
    except Exception as exc:
        print(f"[jimu-curobo] failed to mirror Jimu attached sphere grid to ik_solver: {exc}")
    planner._attached_object_active = True
    enabled_spheres = planner.get_attached_sphere_count(link_name=str(link_name))
    print(
        f"[jimu-curobo] attached planar Jimu payload grid: "
        f"dims={np.round(dims * 1000.0, 1).tolist()}mm, "
        f"thin_axis={thin_axis}, plane_axes={[long_axis, wide_axis]}, "
        f"spheres={fill_count}/{max_spheres}, enabled={enabled_spheres}, "
        f"radius={float(radius) * 1000.0:.1f}mm, "
        f"span_scale={float(span_scale):.2f}, z_offset={float(world_z_offset) * 1000.0:.1f}mm"
    )
    return bool(enabled_spheres > 0)


def attach_transport_payload_to_curobo_jimu(planner, demo, args, *, label: str) -> bool:
    original = _ORIGINAL_ATTACH_TRANSPORT_PAYLOAD_TO_CUROBO
    source = direct.curobo_wrapper.normalize_object_name(getattr(args, "object_name", None))
    if source not in set(_jimu_all_pick_roles()):
        if original is None:
            return False
        return original(planner, demo, args, label=label)

    start_t = time.perf_counter()
    counter_start = direct._snapshot_profile_counters()
    profile_success = False
    profile_status = "disabled"
    if not bool(getattr(args, "curobo_attach_object", True)):
        direct._record_profile(
            args,
            "transport_attach",
            success=False,
            status=profile_status,
            elapsed_ms=round((time.perf_counter() - start_t) * 1000.0, 3),
            **direct._profile_counter_delta(counter_start),
        )
        return False
    try:
        if getattr(planner, "attached_object_active", False):
            planner.detach_object_from_robot()
        raw_dims = np.asarray(
            direct.targeted.base.get_asset_box_size(args.sim_asset_file, args.sim_asset_scale),
            dtype=np.float32,
        ).reshape(3)
        dim_scale = float(np.clip(getattr(args, "jimu_attached_sphere_dim_scale", 0.94), 0.6, 1.05))
        dims = np.maximum(raw_dims * dim_scale, 1e-4).astype(np.float32)
        radius = float(np.clip(getattr(args, "jimu_attached_sphere_radius_m", 0.004), 0.003, 0.030))
        long_count = int(max(getattr(args, "jimu_attached_sphere_long_count", 3), 1))
        wide_count = int(max(getattr(args, "jimu_attached_sphere_wide_count", 3), 1))
        span_scale = float(np.clip(getattr(args, "jimu_attached_sphere_span_scale", 0.88), 0.4, 1.0))
        current_q = np.asarray(demo.current_arm_qpos(), dtype=np.float32).reshape(-1)[:7]
        obj_p_attach, obj_q_attach = demo.get_obj_pose()
        T_world_obj_attach = direct.targeted.base.pose_to_matrix(
            np.asarray(obj_p_attach, dtype=np.float32).reshape(3),
            np.asarray(obj_q_attach, dtype=np.float32).reshape(4),
        )
        T_base_obj_attach = np.linalg.inv(direct._get_robot_base_world_transform(demo)) @ T_world_obj_attach
        base_z_offset = float(getattr(args, "curobo_attach_world_z_offset_m", 0.002))
        direct._bump_profile_counter("attach_object_count")
        ok = _attach_jimu_planar_spheres_to_robot(
            planner,
            current_q,
            object_pose_base=T_base_obj_attach,
            dims=dims,
            radius=radius,
            long_count=long_count,
            wide_count=wide_count,
            span_scale=span_scale,
            world_z_offset=base_z_offset,
            skip_center=bool(getattr(args, "jimu_attached_sphere_skip_center", True)),
        )
        if ok and getattr(planner, "attached_object_active", False):
            bottom_z = direct._attached_sphere_bottom_z(planner, current_q)
            min_clearance = float(max(getattr(args, "curobo_attach_min_start_clearance_m", 0.003), 0.0))
            max_auto_offset = float(max(getattr(args, "curobo_attach_max_auto_z_offset_m", 0.030), base_z_offset))
            if bottom_z is not None:
                print(
                    f"[jimu-curobo] {label} attached grid bottom after attach: "
                    f"z={bottom_z:.4f}m, min_clearance={min_clearance:.4f}m"
                )
            if bottom_z is not None and bottom_z < min_clearance - 1e-5 and base_z_offset < max_auto_offset:
                adjusted_offset = min(max_auto_offset, base_z_offset + (min_clearance - bottom_z))
                planner.detach_object_from_robot()
                direct._bump_profile_counter("attach_object_count")
                ok = _attach_jimu_planar_spheres_to_robot(
                    planner,
                    current_q,
                    object_pose_base=T_base_obj_attach,
                    dims=dims,
                    radius=radius,
                    long_count=long_count,
                    wide_count=wide_count,
                    span_scale=span_scale,
                    world_z_offset=adjusted_offset,
                    skip_center=bool(getattr(args, "jimu_attached_sphere_skip_center", True)),
                )
                adjusted_bottom_z = direct._attached_sphere_bottom_z(planner, current_q)
                print(
                    f"[jimu-curobo] {label} reattached grid with z_offset={adjusted_offset:.4f}m, "
                    f"bottom_z={adjusted_bottom_z}"
                )
        if ok and getattr(planner, "attached_object_active", False):
            profile_success = True
            profile_status = "Success"
            return True
        profile_status = str(ok)
        return False
    except Exception as exc:
        print(f"[jimu-curobo] failed to attach planar Jimu payload for {label}: {exc}")
        profile_status = type(exc).__name__
        return False
    finally:
        direct._record_profile(
            args,
            "transport_attach",
            success=profile_success,
            status=profile_status,
            elapsed_ms=round((time.perf_counter() - start_t) * 1000.0, 3),
            **direct._profile_counter_delta(counter_start),
        )


def _jimu_partial_release_gripper_value(args: argparse.Namespace) -> float:
    open_value = float(getattr(args, "real_gripper_open", 0.0))
    close_value = float(getattr(args, "real_gripper_close", 0.91))
    fraction_closed = float(np.clip(getattr(args, "jimu_release_partial_open_fraction", 0.70), 0.0, 1.0))
    return float(open_value + (close_value - open_value) * fraction_closed)


def _jimu_partial_release_sim_gripper_value(args: argparse.Namespace | None) -> float:
    open_value = float(getattr(args, "gripper_open", -1.0) if args is not None else -1.0)
    close_value = float(getattr(args, "gripper_close", 1.0) if args is not None else 1.0)
    fraction_closed = float(np.clip(getattr(args, "jimu_release_partial_open_fraction", 0.70), 0.0, 1.0))
    return float(open_value + (close_value - open_value) * fraction_closed)


def _jimu_partial_release_required_for_role(args: argparse.Namespace | None) -> bool:
    if args is None:
        return False
    if not bool(getattr(args, "jimu_center_floor_expanded_roof", False)):
        return True
    role = direct.curobo_wrapper.normalize_object_name(getattr(args, "object_name", None))
    if role is None:
        role = direct.curobo_wrapper.normalize_object_name(getattr(args, "_single_scene_active_object_name", None))
    spec = get_active_jimu_structure().role_specs.get(str(role or ""))
    return spec is not None and _jimu_role_kind(spec) == "floor"


def _jimu_partial_release_enabled(args: argparse.Namespace | None) -> bool:
    return bool(
        args is not None
        and getattr(args, "jimu_partial_open_during_post_place_clearance", True)
        and _jimu_partial_release_required_for_role(args)
    )


def _jimu_floor_front_face_flat_place_enabled(args: argparse.Namespace | None) -> bool:
    return bool(args is not None and getattr(args, "jimu_floor_front_face_flat_place", False))


def _jimu_active_source_name(args: argparse.Namespace | None) -> str | None:
    if args is None:
        return None
    role = direct.curobo_wrapper.normalize_object_name(getattr(args, "object_name", None))
    if role is None:
        role = direct.curobo_wrapper.normalize_object_name(getattr(args, "_single_scene_active_object_name", None))
    return role


def _jimu_floor_front_face_close_applies(args: argparse.Namespace | None, stage: str, closed: bool) -> bool:
    if not closed or stage != "gripper_close" or not _jimu_floor_front_face_flat_place_enabled(args):
        return False
    role = _jimu_active_source_name(args)
    try:
        return bool(direct._is_jimu_floor_source_name(role))
    except Exception:
        return False


def _jimu_floor_front_face_target_pad_gap_m(args: argparse.Namespace | None) -> float:
    return float(_jimu_floor_front_face_grip_span_m(args))


def _jimu_floor_front_face_object_thickness_m(args: argparse.Namespace | None) -> float:
    thickness = 0.0065
    if args is not None:
        try:
            dims = np.asarray(
                direct.targeted.base.get_asset_box_size(args.sim_asset_file, args.sim_asset_scale),
                dtype=np.float32,
            ).reshape(3)
            finite_dims = [float(v) for v in dims if np.isfinite(float(v)) and float(v) > 1e-6]
            if finite_dims:
                thickness = float(min(finite_dims))
        except Exception:
            pass
    return float(thickness)


def _jimu_floor_front_face_grip_span_m(args: argparse.Namespace | None) -> float:
    span = 0.074
    if args is not None:
        try:
            dims = np.asarray(
                direct.targeted.base.get_asset_box_size(args.sim_asset_file, args.sim_asset_scale),
                dtype=np.float32,
            ).reshape(3)
            finite_dims = [float(v) for v in dims if np.isfinite(float(v)) and float(v) > 1e-6]
            if finite_dims:
                span = float(max(finite_dims))
        except Exception:
            pass
    return float(span)


def _jimu_floor_front_face_max_close_fraction(args: argparse.Namespace | None) -> float:
    try:
        return float(np.clip(getattr(args, "jimu_floor_front_face_max_close_fraction", 0.85), 0.0, 1.0))
    except Exception:
        return 0.85


def _jimu_floor_front_face_real_contact_probe_enabled(args: argparse.Namespace | None) -> bool:
    return bool(args is not None and getattr(args, "jimu_floor_front_face_real_contact_probe", True))


def _jimu_floor_front_face_probe_float_list(args: argparse.Namespace | None, attr: str, default: list[float]) -> list[float]:
    values = list(getattr(args, attr, None) or default) if args is not None else list(default)
    parsed: list[float] = []
    for value in values:
        try:
            f_value = float(value)
        except Exception:
            continue
        if np.isfinite(f_value):
            parsed.append(f_value)
    return parsed or list(default)


def _jimu_floor_front_face_object_pose_snapshot(demo) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        pose = demo.base_env.obj.pose
        p = direct.targeted.base.flatten_np(pose.p)[:3].astype(np.float32).copy()
        q = direct.targeted.base.flatten_np(pose.q)[:4].astype(np.float32).copy()
        return p, q
    except Exception:
        return None


def _jimu_floor_front_face_set_object_pose(demo, p: np.ndarray, q: np.ndarray) -> None:
    obj = getattr(getattr(demo, "base_env", None), "obj", None)
    if obj is None:
        return
    obj.set_pose(
        direct.targeted.Pose.create_from_pq(
            p=np.asarray(p, dtype=np.float32).reshape(3),
            q=np.asarray(q, dtype=np.float32).reshape(4),
        )
    )
    zero_vel = np.zeros(3, dtype=np.float32)
    for method_name in ("set_linear_velocity", "set_velocity"):
        method = getattr(obj, method_name, None)
        if callable(method):
            try:
                method(zero_vel)
            except Exception:
                pass
    ang_method = getattr(obj, "set_angular_velocity", None)
    if callable(ang_method):
        try:
            ang_method(zero_vel)
        except Exception:
            pass


def _jimu_floor_front_face_contact_force_metrics(demo) -> dict[str, object]:
    try:
        env = demo.base_env
        agent = env.agent
        obj = env.obj
        scene = getattr(agent, "scene", None) or getattr(env, "scene", None)
        if scene is None:
            return {"floor_real_contact_force_available": False, "floor_real_contact_status": "MISSING_SCENE"}

        def _force_for(*link_attrs: str) -> tuple[float | None, list[float] | None, str | None]:
            best_norm = None
            best_vec = None
            best_attr = None
            for link_attr in link_attrs:
                link = getattr(agent, link_attr, None)
                if link is None:
                    continue
                try:
                    force = scene.get_pairwise_contact_forces(link, obj)
                    arr = direct.targeted.base.flatten_np(force).astype(np.float32).reshape(-1)
                    if arr.size < 3:
                        continue
                    vec = arr[:3].copy()
                    norm = float(np.linalg.norm(vec))
                except Exception:
                    continue
                if best_norm is None or norm > best_norm:
                    best_norm = norm
                    best_vec = [float(v) for v in vec.tolist()]
                    best_attr = link_attr
            return best_norm, best_vec, best_attr

        left_force, left_vec, left_attr = _force_for("finger1_pad", "finger1_link")
        right_force, right_vec, right_attr = _force_for("finger2_pad", "finger2_link")
        min_force = min(float(left_force or 0.0), float(right_force or 0.0))
        return {
            "floor_real_contact_force_available": True,
            "floor_real_contact_left_force_n": None if left_force is None else float(left_force),
            "floor_real_contact_right_force_n": None if right_force is None else float(right_force),
            "floor_real_contact_min_force_n": float(min_force),
            "floor_real_contact_left_force_vec": left_vec,
            "floor_real_contact_right_force_vec": right_vec,
            "floor_real_contact_left_link": left_attr,
            "floor_real_contact_right_link": right_attr,
        }
    except Exception as exc:
        return {
            "floor_real_contact_force_available": False,
            "floor_real_contact_status": type(exc).__name__,
            "floor_real_contact_error": str(exc),
        }


def _jimu_floor_front_face_actual_gap_metrics(demo) -> dict[str, object]:
    try:
        surface_metrics = direct.targeted.base.get_sim_gripper_pad_surface_metrics(demo)
    except Exception as exc:
        surface_metrics = {"success": False, "status": type(exc).__name__, "error": str(exc)}
    try:
        origin_gap = direct.targeted.base.get_sim_gripper_pad_gap(demo)
    except Exception:
        origin_gap = None
    actual_gap = None
    source = "unavailable"
    origin_inner_offset = 0.009
    try:
        origin_inner_offset = float(max(getattr(getattr(demo, "args", None), "jimu_floor_front_face_pad_origin_inner_offset_m", 0.009), 0.0))
    except Exception:
        origin_inner_offset = 0.009
    if origin_gap is not None:
        actual_gap = float(max(float(origin_gap) - origin_inner_offset, 0.0))
        source = "pad_origin_minus_inner_offset"
    elif bool(surface_metrics.get("success", False)) and surface_metrics.get("surface_abs_gap_m") is not None:
        actual_gap = float(surface_metrics["surface_abs_gap_m"])
        source = "pad_surface_bbox_fallback"
    return {
        "floor_grasp_actual_gap_source": source,
        "floor_grasp_pad_origin_inner_offset_m": float(origin_inner_offset),
        "floor_grasp_origin_minus_inner_offset_gap_m": None
        if origin_gap is None
        else float(max(float(origin_gap) - origin_inner_offset, 0.0)),
        "floor_grasp_actual_surface_gap_m": None
        if surface_metrics.get("surface_abs_gap_m") is None
        else float(surface_metrics["surface_abs_gap_m"]),
        "floor_grasp_signed_surface_gap_m": None
        if surface_metrics.get("surface_gap_m") is None
        else float(surface_metrics["surface_gap_m"]),
        "floor_grasp_origin_pad_gap_m": None if origin_gap is None else float(origin_gap),
        "floor_grasp_surface_metrics_status": str(surface_metrics.get("status", "")),
        "floor_grasp_pad_axis_world": surface_metrics.get("pad_axis_world", None),
        "floor_grasp_surface_mid_world": surface_metrics.get("surface_mid_world", None),
        "actual_gap_m": actual_gap,
    }


def _jimu_floor_front_face_real_contact_probe(
    demo,
    args: argparse.Namespace | None,
    *,
    target_gap: float,
    nominal_close_value: float,
    open_value: float,
    close_value: float,
    max_close: float,
    total_steps: int,
    object_dims: np.ndarray | None,
) -> dict[str, object]:
    if not _jimu_floor_front_face_real_contact_probe_enabled(args):
        return {"enabled": False, "success": True, "status": "DISABLED"}
    pose_snapshot = _jimu_floor_front_face_object_pose_snapshot(demo)
    if pose_snapshot is None:
        return {"enabled": True, "success": False, "status": "MISSING_OBJECT_POSE"}
    obj_p0, obj_q0 = pose_snapshot
    try:
        qpos0 = direct.targeted.base.flatten_np(demo.robot.get_qpos()).astype(np.float32).copy()
    except Exception:
        qpos0 = None
    freeze0 = getattr(demo, "_freeze_active_object_before_grasp", None)
    frozen_pose0 = getattr(demo, "_frozen_active_object_pose", None)
    height_offsets = _jimu_floor_front_face_probe_float_list(
        args,
        "jimu_floor_front_face_real_contact_height_offsets_m",
        [0.0],
    )
    approach_offsets = _jimu_floor_front_face_probe_float_list(
        args,
        "jimu_floor_front_face_real_contact_approach_offsets_m",
        [-0.010, -0.008, -0.006, -0.004, -0.002, 0.0, 0.002, 0.004],
    )
    close_offsets = _jimu_floor_front_face_probe_float_list(
        args,
        "jimu_floor_front_face_real_contact_close_offsets",
        [0.0, 0.02, 0.04],
    )
    min_force = float(max(getattr(args, "jimu_floor_front_face_real_contact_min_force_n", 0.05), 0.0)) if args is not None else 0.05
    max_object_shift = (
        float(max(getattr(args, "jimu_floor_front_face_real_contact_max_object_shift_m", 0.012), 0.0))
        if args is not None
        else 0.012
    )
    allow_gap_proxy = bool(getattr(args, "jimu_floor_front_face_real_contact_allow_gap_proxy", True)) if args is not None else True
    max_clamp_margin = (
        float(max(getattr(args, "jimu_floor_front_face_real_contact_max_clamp_margin_m", 0.0015), 0.0))
        if args is not None
        else 0.0015
    )
    max_air_gap = (
        float(max(getattr(args, "jimu_floor_front_face_real_contact_max_air_gap_m", 0.00010), 0.0))
        if args is not None
        else 0.00010
    )
    min_tip_clearance = _jimu_floor_front_face_tip_clearance_tol_m_for_task(args)
    samples: list[dict[str, object]] = []
    approach_axis = np.zeros(3, dtype=np.float32)
    try:
        tcp_p = direct.targeted.base.flatten_np(demo.tcp.pose.p)[:3].astype(np.float32)
        approach_axis = (np.asarray(obj_p0, dtype=np.float32).reshape(3) - tcp_p).astype(np.float32)
        approach_axis[2] = 0.0
        axis_norm = float(np.linalg.norm(approach_axis))
        if axis_norm > 1e-6:
            approach_axis = (approach_axis / axis_norm).astype(np.float32)
        else:
            approach_axis[:] = 0.0
    except Exception:
        approach_axis[:] = 0.0

    def _restore_state() -> None:
        if qpos0 is not None:
            try:
                demo.robot.set_qpos(qpos0)
                set_qvel = getattr(demo.robot, "set_qvel", None)
                if callable(set_qvel):
                    set_qvel(np.zeros_like(qpos0, dtype=np.float32))
            except Exception:
                pass
        _jimu_floor_front_face_set_object_pose(demo, obj_p0, obj_q0)
        if freeze0 is None:
            try:
                delattr(demo, "_freeze_active_object_before_grasp")
            except Exception:
                pass
        else:
            demo._freeze_active_object_before_grasp = bool(freeze0)
        if frozen_pose0 is None:
            try:
                delattr(demo, "_frozen_active_object_pose")
            except Exception:
                pass
        else:
            demo._frozen_active_object_pose = frozen_pose0
        try:
            demo.refresh_runtime_handles(rebuild_visual=False)
            direct.targeted.base.sync_planner_qpos_from_demo(demo)
        except Exception:
            pass

    try:
        denom = max(abs(close_value - open_value), 1e-6)
        for height_offset in height_offsets:
            for approach_offset in approach_offsets:
                for close_offset in close_offsets:
                    sim_value = float(np.clip(float(nominal_close_value) + float(close_offset), min(open_value, max_close), max(open_value, max_close)))
                    _restore_state()
                    probe_p = obj_p0.copy()
                    probe_p[2] = float(probe_p[2] + float(height_offset))
                    if float(np.linalg.norm(approach_axis)) > 0.0 and abs(float(approach_offset)) > 1e-7:
                        probe_p[:3] = (
                            np.asarray(probe_p, dtype=np.float32).reshape(3)
                            - approach_axis * float(approach_offset)
                        ).astype(np.float32)
                    _jimu_floor_front_face_set_object_pose(demo, probe_p, obj_q0)
                    try:
                        demo._freeze_active_object_before_grasp = False
                    except Exception:
                        pass
                    try:
                        demo.hold_current_and_set_gripper(float(open_value), steps=max(4, int(total_steps // 2)))
                        _jimu_floor_front_face_set_object_pose(demo, probe_p, obj_q0)
                        demo.hold_current_and_set_gripper(float(sim_value), steps=max(int(total_steps), 1))
                        demo.refresh_runtime_handles(rebuild_visual=False)
                        direct.targeted.base.sync_planner_qpos_from_demo(demo)
                    except Exception as exc:
                        samples.append(
                            {
                                "success": False,
                                "status": type(exc).__name__,
                                "height_offset_m": float(height_offset),
                                "approach_offset_m": float(approach_offset),
                                "sim_close_value": float(sim_value),
                                "error": str(exc),
                            }
                        )
                        continue
                    final_pose = _jimu_floor_front_face_object_pose_snapshot(demo)
                    final_p = probe_p if final_pose is None else final_pose[0]
                    object_shift = float(np.linalg.norm(np.asarray(final_p, dtype=np.float32).reshape(3) - probe_p))
                    gap_metrics = _jimu_floor_front_face_actual_gap_metrics(demo)
                    actual_gap = gap_metrics.get("actual_gap_m")
                    T_world_obj = direct.targeted.base.get_current_active_object_world_pose_matrix(demo)
                    pad_metric = direct._jimu_floor_front_face_pad_contact_metrics(demo, args, object_dims, T_world_obj)
                    force_metric = _jimu_floor_front_face_contact_force_metrics(demo)
                    tip_clearance = direct._jimu_floor_front_face_tip_clearance_m(demo, args, object_dims)
                    table_ok = True
                    table_status = "Success"
                    try:
                        _jimu_check_robot_table_clearance(demo, args, label="floor_real_contact_probe")
                    except Exception as exc:
                        table_ok = False
                        table_status = type(exc).__name__
                    left_force = float(force_metric.get("floor_real_contact_left_force_n") or 0.0)
                    right_force = float(force_metric.get("floor_real_contact_right_force_n") or 0.0)
                    gap_error = None if actual_gap is None else abs(float(actual_gap) - float(target_gap))
                    bilateral = bool(left_force >= min_force and right_force >= min_force)
                    clamp_margin = None if actual_gap is None else float(target_gap) - float(actual_gap)
                    air_gap = None if clamp_margin is None else max(0.0, -float(clamp_margin))
                    compression = None if clamp_margin is None else max(0.0, float(clamp_margin))
                    gap_proxy = bool(
                        allow_gap_proxy
                        and clamp_margin is not None
                        and float(air_gap) <= max_air_gap
                        and float(compression) <= max_clamp_margin
                        and float(compression) >= 0.0
                    )
                    tip_ok = bool(tip_clearance is not None and float(tip_clearance) >= min_tip_clearance)
                    close_fraction = float(np.clip(abs(sim_value - open_value) / denom, 0.0, 1.0))
                    sample_success = bool(
                        (bilateral or gap_proxy)
                        and bool(pad_metric.get("success", False))
                        and gap_error is not None
                        and gap_error <= _jimu_floor_front_face_pad_gap_tol_m_for_task(args)
                        and object_shift <= max_object_shift
                        and tip_ok
                        and table_ok
                    )
                    contact_term = 0.0
                    if clamp_margin is None:
                        contact_term = 10.0
                    elif float(air_gap or 0.0) > 0.0:
                        contact_term = float(air_gap) * 3000.0
                    else:
                        contact_term = float(compression or 0.0) * 1000.0
                    score = (
                        (0.0 if sample_success else 1000.0)
                        + abs(float(height_offset)) * 120.0
                        + abs(float(approach_offset)) * 40.0
                        + contact_term
                        + float(object_shift) * 1000.0
                        + max(0.0, min_force - min(left_force, right_force)) * 10.0
                        + (0.0 if table_ok else 100.0)
                    )
                    pad_mid_z = None
                    try:
                        p1 = direct.targeted.base.flatten_np(demo.base_env.agent.finger1_pad.pose.p)[:3].astype(np.float32)
                        p2 = direct.targeted.base.flatten_np(demo.base_env.agent.finger2_pad.pose.p)[:3].astype(np.float32)
                        pad_mid_z = float(0.5 * (float(p1[2]) + float(p2[2])))
                    except Exception:
                        pad_mid_z = None
                    sample = {
                        "success": bool(sample_success),
                        "status": "Success" if sample_success else "CONTACT_PROBE_FAIL",
                        "height_offset_m": float(height_offset),
                        "approach_offset_m": float(approach_offset),
                        "approach_axis_world": approach_axis.astype(float).tolist(),
                        "sim_close_value": float(sim_value),
                        "close_fraction": float(close_fraction),
                        "actual_pad_gap_m": None if actual_gap is None else float(actual_gap),
                        "pad_gap_source": str(gap_metrics.get("floor_grasp_actual_gap_source", "")),
                        "origin_pad_gap_m": gap_metrics.get("floor_grasp_origin_pad_gap_m", None),
                        "surface_pad_gap_m": gap_metrics.get("floor_grasp_actual_surface_gap_m", None),
                        "signed_surface_pad_gap_m": gap_metrics.get("floor_grasp_signed_surface_gap_m", None),
                        "surface_metrics_status": gap_metrics.get("floor_grasp_surface_metrics_status", None),
                        "pad_gap_error_m": None if gap_error is None else float(gap_error),
                        "clamp_margin_m": None if clamp_margin is None else float(clamp_margin),
                        "air_gap_m": None if air_gap is None else float(air_gap),
                        "compression_m": None if compression is None else float(compression),
                        "gap_contact_proxy": bool(gap_proxy),
                        "gap_contact_proxy_enabled": bool(allow_gap_proxy),
                        "max_clamp_margin_m": float(max_clamp_margin),
                        "max_air_gap_m": float(max_air_gap),
                        "object_shift_m": float(object_shift),
                        "tip_clearance_m": None if tip_clearance is None else float(tip_clearance),
                        "pad_mid_z_m": pad_mid_z,
                        "object_center_z_m": float(probe_p[2]),
                        "pad_mid_above_object_center_m": None if pad_mid_z is None else float(pad_mid_z - float(probe_p[2])),
                        "bilateral_contact": bool(bilateral),
                        "robot_table_clearance_ok": bool(table_ok),
                        "robot_table_clearance_status": str(table_status),
                        "score": float(score),
                    }
                    sample.update({k: v for k, v in gap_metrics.items() if k.startswith("floor_grasp_")})
                    sample.update({k: v for k, v in pad_metric.items() if k not in {"success", "status"}})
                    sample.update(force_metric)
                    samples.append(sample)
        best = None
        if samples:
            best = min(samples, key=lambda item: float(item.get("score", 1e9) or 1e9))
        best_bilateral = None
        bilateral_samples = [
            item
            for item in samples
            if bool(item.get("bilateral_contact", False)) and bool(item.get("robot_table_clearance_ok", False))
        ]
        if bilateral_samples:
            best_bilateral = min(
                bilateral_samples,
                key=lambda item: (
                    abs(float(item.get("pad_gap_error_m", 1e9) or 1e9)),
                    float(item.get("object_shift_m", 1e9) or 1e9),
                    abs(float(item.get("approach_offset_m", 1e9) or 1e9)),
                ),
            )
        success = bool(best is not None and best.get("success", False))
        summary: dict[str, object] = {
            "enabled": True,
            "success": bool(success),
            "status": "Success" if success else "NO_REAL_CONTACT_PROBE_WINNER",
            "sample_count": int(len(samples)),
            "min_force_n": float(min_force),
            "max_object_shift_m": float(max_object_shift),
            "allow_gap_proxy": bool(allow_gap_proxy),
            "max_clamp_margin_m": float(max_clamp_margin),
            "max_air_gap_m": float(max_air_gap),
            "samples": samples[:24],
        }
        if best is not None:
            summary.update({f"best_{k}": v for k, v in best.items() if k != "samples"})
        if best_bilateral is not None:
            summary.update({f"best_bilateral_{k}": v for k, v in best_bilateral.items() if k != "samples"})
        return summary
    finally:
        _restore_state()


def _jimu_floor_front_face_pad_gap_tol_m_for_task(args: argparse.Namespace | None) -> float:
    try:
        return float(max(getattr(args, "jimu_floor_front_face_pad_gap_tol_m", 0.0015), 0.0))
    except Exception:
        return 0.0015


def _jimu_floor_front_face_tip_clearance_tol_m_for_task(args: argparse.Namespace | None) -> float:
    try:
        return float(max(getattr(args, "jimu_floor_front_face_tip_clearance_tol_m", 0.001), 0.0))
    except Exception:
        return 0.001


def _jimu_floor_front_face_effective_closed_gripper_pos(
    args: argparse.Namespace | None,
    label_text: str,
    gripper_pos: float,
) -> float:
    if not _jimu_floor_front_face_flat_place_enabled(args):
        return float(gripper_pos)
    if args is None:
        return float(gripper_pos)
    role = direct.curobo_wrapper.normalize_object_name(getattr(args, "object_name", None))
    if not direct._is_jimu_floor_source_name(role):
        return float(gripper_pos)
    try:
        real_close = float(getattr(args, "real_gripper_close", 0.91))
        real_open = float(getattr(args, "real_gripper_open", 0.0))
        if float(gripper_pos) < real_close - 1e-6:
            return float(gripper_pos)
        sim_open = float(getattr(args, "gripper_open", -1.0))
        sim_close = float(getattr(args, "gripper_close", 1.0))
        sim_value = float(getattr(args, "_jimu_floor_front_face_last_sim_close_value"))
        if not np.isfinite(sim_value):
            return float(gripper_pos)
        denom = max(abs(sim_close - sim_open), 1e-6)
        alpha = float(np.clip((sim_value - sim_open) / denom, 0.0, 1.0))
        return float(real_open + alpha * (real_close - real_open))
    except Exception:
        return float(gripper_pos)


def _jimu_sync_floor_front_face_gripper_close(demo, args: argparse.Namespace | None, steps: int) -> None:
    target_gap = _jimu_floor_front_face_target_pad_gap_m(args)
    tol = float(max(getattr(args, "jimu_floor_front_face_pad_gap_tol_m", 0.0015), 0.0)) if args is not None else 0.0015
    open_value = float(getattr(args, "gripper_open", -1.0) if args is not None else -1.0)
    close_value = float(getattr(args, "gripper_close", 1.0) if args is not None else 1.0)
    max_close = float(getattr(args, "jimu_floor_front_face_max_sim_close_value", 0.98) if args is not None else 0.98)
    max_close = float(np.clip(max_close, min(open_value, close_value), max(open_value, close_value)))
    if close_value < open_value:
        max_close = min(max_close, open_value)
    else:
        max_close = max(max_close, open_value)
    min_steps = int(max(getattr(args, "sim_gripper_sync_min_steps", 20), 0)) if args is not None else 20
    total_steps = max(int(steps), min_steps)
    role = _jimu_active_source_name(args)
    thickness = _jimu_floor_front_face_object_thickness_m(args)
    grip_span = _jimu_floor_front_face_grip_span_m(args)
    max_close_fraction = _jimu_floor_front_face_max_close_fraction(args)
    best_value = max_close
    best_gap = None
    best_error = float("inf")
    best_gap_metrics: dict[str, object] = {}

    fixed_close_value = None
    if args is not None:
        try:
            raw_fixed_close = getattr(args, "jimu_floor_front_face_fixed_sim_close_value", None)
            if raw_fixed_close is not None:
                fixed_close_value = float(raw_fixed_close)
                if np.isfinite(fixed_close_value):
                    fixed_close_value = float(
                        np.clip(fixed_close_value, min(open_value, close_value), max(open_value, close_value))
                    )
                else:
                    fixed_close_value = None
        except Exception:
            fixed_close_value = None

    def apply_close_and_measure(value: float, *, close_steps: int | None = None) -> dict[str, object]:
        demo.hold_current_and_set_gripper(float(value), steps=max(int(close_steps or total_steps), 1))
        direct.targeted.base.refresh_frozen_active_object_pose(demo)
        demo.refresh_runtime_handles(rebuild_visual=False)
        direct.targeted.base.sync_planner_qpos_from_demo(demo)
        direct.targeted.base.update_attached_box_visual(demo)
        return dict(_jimu_floor_front_face_actual_gap_metrics(demo))

    try:
        if fixed_close_value is not None:
            best_value = float(fixed_close_value)
            fixed_close_steps = max(int(total_steps), 96)
            best_gap_metrics = apply_close_and_measure(best_value, close_steps=fixed_close_steps)
            fixed_gap = best_gap_metrics.get("actual_gap_m")
            if fixed_gap is not None:
                best_gap = float(fixed_gap)
                best_error = abs(best_gap - target_gap)
            real_contact_probe = {
                "enabled": False,
                "success": True,
                "status": "SKIPPED_FIXED_SIM_CLOSE_VALUE",
                "samples": [],
                "sample_count": 0,
            }
        else:
            if close_value >= open_value:
                scan_values = np.linspace(open_value, max_close, 33, dtype=np.float32)
            else:
                scan_values = np.linspace(open_value, max_close, 33, dtype=np.float32)
            for value in scan_values:
                mid = float(value)
                gap_metrics = apply_close_and_measure(mid)
                gap = gap_metrics.get("actual_gap_m")
                if gap is None:
                    break
                gap = float(gap)
                err = abs(gap - target_gap)
                if err < best_error:
                    best_error = err
                    best_gap = gap
                    best_value = mid
                    best_gap_metrics = dict(gap_metrics)
            if best_gap is not None:
                fine_low = max(min(open_value, max_close), best_value - abs(max_close - open_value) / 32.0)
                fine_high = min(max(open_value, max_close), best_value + abs(max_close - open_value) / 32.0)
                for value in np.linspace(fine_low, fine_high, 17, dtype=np.float32):
                    mid = float(value)
                    gap_metrics = apply_close_and_measure(mid)
                    gap = gap_metrics.get("actual_gap_m")
                    if gap is None:
                        continue
                    gap = float(gap)
                    err = abs(gap - target_gap)
                    if err < best_error:
                        best_error = err
                        best_gap = gap
                        best_value = mid
                        best_gap_metrics = dict(gap_metrics)
            final_gap_metrics = apply_close_and_measure(float(best_value))
            final_gap = final_gap_metrics.get("actual_gap_m")
            if final_gap is not None:
                best_gap = float(final_gap)
                best_error = abs(best_gap - target_gap)
                best_gap_metrics = dict(final_gap_metrics)
            object_dims = None
            try:
                object_dims = direct.targeted.base.get_asset_box_size(args.sim_asset_file, args.sim_asset_scale) if args is not None else None
            except Exception:
                object_dims = None
            real_contact_probe = _jimu_floor_front_face_real_contact_probe(
                demo,
                args,
                target_gap=float(target_gap),
                nominal_close_value=float(best_value),
                open_value=float(open_value),
                close_value=float(close_value),
                max_close=float(max_close),
                total_steps=int(total_steps),
                object_dims=object_dims,
            )
            pre_probe_best_value = float(best_value)
            pre_probe_best_gap = None if best_gap is None else float(best_gap)
            pre_probe_best_error = float(best_error)
            pre_probe_best_metrics = dict(best_gap_metrics)
            if bool(real_contact_probe.get("enabled", False)) and real_contact_probe.get("best_sim_close_value") is not None:
                try:
                    probe_best_value = float(real_contact_probe["best_sim_close_value"])
                    final_gap_metrics = apply_close_and_measure(float(probe_best_value))
                    final_gap = final_gap_metrics.get("actual_gap_m")
                    if final_gap is not None:
                        probe_best_gap = float(final_gap)
                        probe_best_error = abs(probe_best_gap - target_gap)
                        if probe_best_error <= min(float(tol), pre_probe_best_error + 1e-9):
                            best_value = probe_best_value
                            best_gap = probe_best_gap
                            best_error = probe_best_error
                            best_gap_metrics = dict(final_gap_metrics)
                        else:
                            best_value = pre_probe_best_value
                            best_gap = pre_probe_best_gap
                            best_error = pre_probe_best_error
                            best_gap_metrics = dict(pre_probe_best_metrics)
                            apply_close_and_measure(float(best_value))
                except Exception:
                    pass
        if fixed_close_value is not None:
            final_gap_metrics = apply_close_and_measure(float(best_value), close_steps=max(int(total_steps), 96))
            final_gap = final_gap_metrics.get("actual_gap_m")
            if final_gap is not None:
                best_gap = float(final_gap)
                best_error = abs(best_gap - target_gap)
                best_gap_metrics = dict(final_gap_metrics)
        if fixed_close_value is not None and best_gap is None:
            best_error = float("inf")
        if args is not None:
            setattr(args, "_jimu_floor_front_face_last_target_pad_gap_m", float(target_gap))
            setattr(args, "_jimu_floor_front_face_last_actual_pad_gap_m", None if best_gap is None else float(best_gap))
            setattr(args, "_jimu_floor_front_face_last_pad_gap_error_m", None if best_gap is None else float(best_error))
            setattr(args, "_jimu_floor_front_face_last_sim_close_value", float(best_value))
            setattr(args, "_jimu_floor_front_face_last_real_contact_probe", dict(real_contact_probe))
        denom = max(abs(close_value - open_value), 1e-6)
        close_fraction = float(np.clip(abs(float(best_value) - open_value) / denom, 0.0, 1.0))
        real_open = float(getattr(args, "real_gripper_open", 0.0) if args is not None else 0.0)
        real_close = float(getattr(args, "real_gripper_close", 0.91) if args is not None else 0.91)
        mapped_gripper_pos = float(real_open + close_fraction * (real_close - real_open))
        real_probe_ok = bool((not bool(real_contact_probe.get("enabled", False))) or real_contact_probe.get("success", False))
        success = bool(best_gap is not None and best_error <= tol and close_fraction <= max_close_fraction and real_probe_ok)
        if best_gap is None or best_error > tol:
            status = "PAD_GAP_OUT_OF_TOLERANCE"
        elif close_fraction > max_close_fraction:
            status = "GRIPPER_VISUALLY_TOO_CLOSED"
        elif not real_probe_ok:
            status = str(real_contact_probe.get("status", "REAL_CONTACT_PROBE_FAIL") or "REAL_CONTACT_PROBE_FAIL")
        else:
            status = "Success"
        real_contact_fields = {
            "floor_real_contact_probe_enabled": bool(real_contact_probe.get("enabled", False)),
            "floor_real_contact_probe_success": bool(real_contact_probe.get("success", False)),
            "floor_real_contact_probe_status": str(real_contact_probe.get("status", "")),
            "floor_real_contact_probe_sample_count": real_contact_probe.get("sample_count", None),
            "floor_real_contact_selected_height_offset_m": real_contact_probe.get("best_height_offset_m", None),
            "floor_real_contact_selected_approach_offset_m": real_contact_probe.get("best_approach_offset_m", None),
            "floor_real_contact_selected_sim_close_value": real_contact_probe.get("best_sim_close_value", None),
            "floor_real_contact_selected_close_fraction": real_contact_probe.get("best_close_fraction", None),
            "floor_real_contact_selected_actual_pad_gap_m": real_contact_probe.get("best_actual_pad_gap_m", None),
            "floor_real_contact_selected_pad_gap_error_m": real_contact_probe.get("best_pad_gap_error_m", None),
            "floor_real_contact_clamp_margin_m": real_contact_probe.get("best_clamp_margin_m", None),
            "floor_real_contact_air_gap_m": real_contact_probe.get("best_air_gap_m", None),
            "floor_real_contact_compression_m": real_contact_probe.get("best_compression_m", None),
            "floor_real_contact_gap_proxy_success": real_contact_probe.get("best_gap_contact_proxy", None),
            "floor_real_contact_left_force_n": real_contact_probe.get("best_floor_real_contact_left_force_n", None),
            "floor_real_contact_right_force_n": real_contact_probe.get("best_floor_real_contact_right_force_n", None),
            "floor_real_contact_min_force_n": real_contact_probe.get("best_floor_real_contact_min_force_n", None),
            "floor_real_contact_object_shift_m": real_contact_probe.get("best_object_shift_m", None),
            "floor_real_contact_tip_clearance_m": real_contact_probe.get("best_tip_clearance_m", None),
            "floor_real_contact_pad_mid_above_object_center_m": real_contact_probe.get("best_pad_mid_above_object_center_m", None),
            "floor_real_contact_bilateral_contact": real_contact_probe.get("best_bilateral_contact", None),
            "floor_real_contact_score": real_contact_probe.get("best_score", None),
            "floor_real_contact_probe_samples": real_contact_probe.get("samples", None),
            "floor_real_contact_best_bilateral_approach_offset_m": real_contact_probe.get("best_bilateral_approach_offset_m", None),
            "floor_real_contact_best_bilateral_sim_close_value": real_contact_probe.get("best_bilateral_sim_close_value", None),
            "floor_real_contact_best_bilateral_close_fraction": real_contact_probe.get("best_bilateral_close_fraction", None),
            "floor_real_contact_best_bilateral_actual_pad_gap_m": real_contact_probe.get("best_bilateral_actual_pad_gap_m", None),
            "floor_real_contact_best_bilateral_pad_gap_error_m": real_contact_probe.get("best_bilateral_pad_gap_error_m", None),
            "floor_real_contact_best_bilateral_left_force_n": real_contact_probe.get("best_bilateral_floor_real_contact_left_force_n", None),
            "floor_real_contact_best_bilateral_right_force_n": real_contact_probe.get("best_bilateral_floor_real_contact_right_force_n", None),
            "floor_real_contact_best_bilateral_object_shift_m": real_contact_probe.get("best_bilateral_object_shift_m", None),
        }
        direct._record_profile(
            args,
            "jimu_floor_front_face_grasp_close",
            success=success,
            status=status,
            object_name=str(role or ""),
            floor_front_face_grasp=True,
            floor_front_face_flat_place=True,
            floor_front_face_clamp_face_span=True,
            floor_grasp_object_thickness_m=float(thickness),
            floor_grasp_face_span_m=float(grip_span),
            floor_grasp_target_pad_gap_m=float(target_gap),
            floor_grasp_actual_pad_gap_m=None if best_gap is None else float(best_gap),
            floor_grasp_pad_gap_error_m=None if best_gap is None else float(best_error),
            floor_grasp_pad_gap_tol_m=float(tol),
            floor_grasp_actual_gap_source=str(best_gap_metrics.get("floor_grasp_actual_gap_source", "")),
            floor_grasp_actual_surface_gap_m=best_gap_metrics.get("floor_grasp_actual_surface_gap_m", None),
            floor_grasp_signed_surface_gap_m=best_gap_metrics.get("floor_grasp_signed_surface_gap_m", None),
            floor_grasp_origin_pad_gap_m=best_gap_metrics.get("floor_grasp_origin_pad_gap_m", None),
            floor_grasp_surface_metrics_status=best_gap_metrics.get("floor_grasp_surface_metrics_status", None),
            floor_front_face_sim_close_value=float(best_value),
            floor_front_face_mapped_gripper_pos=float(mapped_gripper_pos),
            floor_front_face_close_fraction=float(close_fraction),
            floor_front_face_max_close_fraction=float(max_close_fraction),
            fully_closed=False,
            **real_contact_fields,
        )
        gap_text = "unknown" if best_gap is None else f"{best_gap:.4f} m"
        print(
            "[jimu floor gripper] front-face close: "
            f"target_gap={target_gap:.4f} m, actual_gap={gap_text}, "
            f"gap_source={best_gap_metrics.get('floor_grasp_actual_gap_source', '')}, "
            f"origin_gap={best_gap_metrics.get('floor_grasp_origin_pad_gap_m')}, "
            f"sim_action={best_value:.3f}, mapped_gripper_pos={mapped_gripper_pos:.4f}, "
            f"full_close_pos={real_close:.4f}, close_fraction={close_fraction:.3f}"
        )
        if bool(real_contact_probe.get("enabled", False)):
            print(
                "[jimu floor gripper] real-contact probe: "
                f"success={bool(real_contact_probe.get('success', False))}, "
                f"height_offset={real_contact_probe.get('best_height_offset_m')}, "
                f"approach_offset={real_contact_probe.get('best_approach_offset_m')}, "
                f"left_force={real_contact_probe.get('best_floor_real_contact_left_force_n')}, "
                f"right_force={real_contact_probe.get('best_floor_real_contact_right_force_n')}, "
                f"object_shift={real_contact_probe.get('best_object_shift_m')}"
            )
    except Exception as exc:
        direct._record_profile(
            args,
            "jimu_floor_front_face_grasp_close",
            success=False,
            status=type(exc).__name__,
            object_name=str(role or ""),
            floor_front_face_grasp=True,
            floor_grasp_target_pad_gap_m=float(target_gap),
            floor_grasp_actual_pad_gap_m=None,
            floor_grasp_pad_gap_error_m=None,
            floor_grasp_pad_gap_tol_m=float(tol),
            fully_closed=False,
            error=str(exc),
        )
        print(f"[warn] failed to sync floor front-face gripper close: {type(exc).__name__}: {exc}")


@contextmanager
def profile_stage_jimu(args, stage_name: str, **fields):
    if _ORIGINAL_PROFILE_STAGE is None:
        raise RuntimeError("Jimu profile stage wrapper was installed before original _profile_stage was captured")
    prev_stage = getattr(_JIMU_RUNTIME_CONTEXT, "profile_stage", None)
    prev_args = getattr(_JIMU_RUNTIME_CONTEXT, "profile_args", None)
    _JIMU_RUNTIME_CONTEXT.profile_stage = str(stage_name)
    _JIMU_RUNTIME_CONTEXT.profile_args = args
    try:
        with _ORIGINAL_PROFILE_STAGE(args, stage_name, **fields) as prof:
            yield prof
    finally:
        if prev_stage is None:
            try:
                delattr(_JIMU_RUNTIME_CONTEXT, "profile_stage")
            except AttributeError:
                pass
        else:
            _JIMU_RUNTIME_CONTEXT.profile_stage = prev_stage
        if prev_args is None:
            try:
                delattr(_JIMU_RUNTIME_CONTEXT, "profile_args")
            except AttributeError:
                pass
        else:
            _JIMU_RUNTIME_CONTEXT.profile_args = prev_args


def realman_set_gripper_jimu(self, gripper_pos: float, repeats: int | None = None, hz: float | None = None):
    if _ORIGINAL_REALMAN_SET_GRIPPER is None:
        raise RuntimeError("Jimu Realman set_gripper wrapper was installed before original method was captured")
    stage = str(getattr(_JIMU_RUNTIME_CONTEXT, "profile_stage", "") or "")
    args = getattr(_JIMU_RUNTIME_CONTEXT, "profile_args", None)
    if stage == "place_open_gripper" and _jimu_partial_release_enabled(args):
        full_open = float(getattr(args, "real_gripper_open", 0.0))
        if abs(float(gripper_pos) - full_open) <= 1e-6:
            partial = _jimu_partial_release_gripper_value(args)
            print(
                "[jimu gripper] place release uses partial open before clearance: "
                f"{full_open:.3f} -> {partial:.3f}"
            )
            setattr(args, "_jimu_release_partial_open_used", True)
            return _ORIGINAL_REALMAN_SET_GRIPPER(self, partial, repeats=repeats, hz=hz)
    return _ORIGINAL_REALMAN_SET_GRIPPER(self, gripper_pos, repeats=repeats, hz=hz)


def sync_demo_gripper_state_jimu(demo, closed: bool, steps: int = 3):
    if _ORIGINAL_SYNC_DEMO_GRIPPER_STATE is None:
        raise RuntimeError("Jimu sync_demo_gripper_state wrapper was installed before original function was captured")
    stage = str(getattr(_JIMU_RUNTIME_CONTEXT, "profile_stage", "") or "")
    args = getattr(_JIMU_RUNTIME_CONTEXT, "profile_args", None) or getattr(demo, "args", None)
    if _jimu_floor_front_face_close_applies(args, stage, bool(closed)):
        _jimu_sync_floor_front_face_gripper_close(demo, args, steps)
        return
    if (
        stage == "place_open_gripper"
        and not bool(closed)
        and _jimu_floor_front_face_flat_place_enabled(args)
        and direct._is_jimu_floor_source_name(_jimu_active_source_name(args))
        and bool(getattr(args, "_jimu_floor_front_face_flat_release_gate_ok", False))
    ):
        direct._record_profile(
            args,
            "jimu_floor_front_face_delay_open_until_clearance",
            success=True,
            status="DELAYED_OPEN",
            object_name=str(_jimu_active_source_name(args) or ""),
        )
        print("[jimu floor gripper] delayed gripper open until after vertical clearance for front-face floor release")
        return
    if stage != "place_open_gripper" or bool(closed) or not _jimu_partial_release_enabled(args):
        return _ORIGINAL_SYNC_DEMO_GRIPPER_STATE(demo, closed, steps=steps)

    sim_value = _jimu_partial_release_sim_gripper_value(args)
    min_steps = int(max(getattr(args, "sim_gripper_sync_min_steps", 20), 0))
    total_steps = max(int(steps), min_steps)
    role = direct.curobo_wrapper.normalize_object_name(getattr(args, "object_name", None))
    target_factor = float(max(getattr(args, "jimu_partial_open_target_width_factor", 2.0), 1.0))
    try:
        demo.hold_current_and_set_gripper(sim_value, steps=total_steps)
        direct.targeted.base.refresh_frozen_active_object_pose(demo)
        demo.refresh_runtime_handles(rebuild_visual=False)
        direct.targeted.base.sync_planner_qpos_from_demo(demo)
        direct.targeted.base.update_attached_box_visual(demo)
        gap = direct.targeted.base.get_sim_gripper_pad_gap(demo)
        gap_text = "unknown" if gap is None else f"{gap:.4f} m"
        setattr(args, "_jimu_release_partial_open_used", True)
        setattr(args, "_jimu_release_partial_open_role", role)
        setattr(args, "_jimu_release_partial_open_target_width_factor", target_factor)
        direct._record_profile(
            args,
            "jimu_partial_open_before_retreat",
            success=True,
            status="PARTIAL_OPEN",
            object_name=role,
            partial_open_width_before_retreat="a",
            partial_open_width_target=f"{target_factor:g}a",
            partial_open_width_factor=target_factor,
            partial_gripper_value=float(sim_value),
            full_open_gripper_value=float(getattr(args, "gripper_open", -1.0)),
        )
        print(
            "[jimu gripper] simulated partial release open before clearance: "
            f"value={sim_value:.3f}, target_width~{target_factor:g}a, steps={total_steps}, pad_gap={gap_text}"
        )
    except Exception as exc:
        print(f"[warn] failed to sync simulated partial release gripper state: {exc}")


def execute_pose_path_stage_jimu(
    demo,
    bridge_mod,
    real_exec,
    label: str,
    pose,
    q_path,
    gripper_pos: float,
    args,
    *,
    use_attach: bool = False,
    allow_start_in_collision: bool = False,
    skip_confirmation: bool = False,
):
    if _ORIGINAL_EXECUTE_POSE_PATH_STAGE is None:
        raise RuntimeError("Jimu execute_pose_path_stage wrapper was installed before original function was captured")
    label_text = str(label or "")
    _jimu_hide_release_visual_residue(demo, args, reason=f"before_execute:{label_text or 'stage'}")
    demo_dict = getattr(demo, "__dict__", {})
    had_instance_preview = isinstance(demo_dict, dict) and "preview_target_pose" in demo_dict
    original_instance_preview = demo_dict.get("preview_target_pose") if isinstance(demo_dict, dict) else None

    def _suppressed_preview_target_pose(_pose):
        _jimu_hide_release_visual_residue(
            demo,
            args,
            reason=f"preview_suppressed:{label_text or 'stage'}",
            capture_frame=False,
        )

    try:
        setattr(demo, "preview_target_pose", _suppressed_preview_target_pose)
    except Exception:
        had_instance_preview = True
    floor_front_face_clearance = (
        label_text == "post_place_clearance"
        and _jimu_floor_front_face_flat_place_enabled(args)
        and direct._is_jimu_floor_source_name(_jimu_active_source_name(args))
        and bool(getattr(args, "_jimu_floor_front_face_flat_release_gate_ok", False))
    )
    if label_text != "post_place_clearance" or not _jimu_partial_release_enabled(args) or floor_front_face_clearance:
        effective_gripper_pos = _jimu_floor_front_face_effective_closed_gripper_pos(args, label_text, gripper_pos)
        if abs(float(effective_gripper_pos) - float(gripper_pos)) > 1e-6:
            if floor_front_face_clearance:
                print(
                    "[jimu floor gripper] keeping front-face floor close value during vertical clearance: "
                    f"real_pos={effective_gripper_pos:.3f} instead of open={float(gripper_pos):.3f}"
                )
            else:
                print(
                    "[jimu floor gripper] carrying floor with front-face close value: "
                    f"real_pos={effective_gripper_pos:.3f} instead of full_close={float(gripper_pos):.3f}"
                )
        try:
            return _ORIGINAL_EXECUTE_POSE_PATH_STAGE(
                demo,
                bridge_mod,
                real_exec,
                label,
                pose,
                q_path,
                effective_gripper_pos,
                args,
                use_attach=use_attach,
                allow_start_in_collision=allow_start_in_collision,
                skip_confirmation=skip_confirmation,
            )
        finally:
            try:
                if had_instance_preview:
                    setattr(demo, "preview_target_pose", original_instance_preview)
                else:
                    delattr(demo, "preview_target_pose")
            except Exception:
                pass

    partial = _jimu_partial_release_gripper_value(args)
    full_open = float(getattr(args, "real_gripper_open", gripper_pos))
    print(
        "[jimu gripper] post-place clearance keeps partial open during lift: "
        f"{partial:.3f}; full open after clearance: {full_open:.3f}"
    )
    try:
        ok, q_sent = _ORIGINAL_EXECUTE_POSE_PATH_STAGE(
            demo,
            bridge_mod,
            real_exec,
            label,
            pose,
            q_path,
            partial,
            args,
            use_attach=use_attach,
            allow_start_in_collision=allow_start_in_collision,
            skip_confirmation=skip_confirmation,
        )
    finally:
        try:
            if had_instance_preview:
                setattr(demo, "preview_target_pose", original_instance_preview)
            else:
                delattr(demo, "preview_target_pose")
        except Exception:
            pass
    if ok and bool(getattr(args, "jimu_full_open_after_post_place_clearance", True)):
        try:
            if real_exec is not None:
                if _ORIGINAL_REALMAN_SET_GRIPPER is None:
                    real_exec.set_gripper(full_open)
                else:
                    _ORIGINAL_REALMAN_SET_GRIPPER(
                        real_exec,
                        full_open,
                        repeats=int(getattr(args, "real_gripper_command_repeats", 2)),
                        hz=float(getattr(args, "real_gripper_command_hz", 10.0)),
                    )
            else:
                sync_fn = getattr(direct.targeted.base, "sync_demo_gripper_state", None)
                if callable(sync_fn):
                    sync_fn(demo, closed=False, steps=max(int(getattr(args, "sim_gripper_sync_min_steps", 8)), 1))
            direct._record_profile(
                args,
                "jimu_full_open_after_post_place_clearance",
                success=True,
                status="Success",
                partial_gripper_pos=partial,
                full_open_gripper_pos=full_open,
            )
            print("[jimu gripper] post-place clearance finished; gripper opened to maximum")
        except Exception as exc:
            direct._record_profile(
                args,
                "jimu_full_open_after_post_place_clearance",
                success=False,
                status=type(exc).__name__,
                partial_gripper_pos=partial,
                full_open_gripper_pos=full_open,
                error=str(exc),
            )
            raise
    return ok, q_sent


def build_arg_parser():
    install_jimu_object_specs()
    parser = direct_sam6d.build_arg_parser()
    def add_arg_if_missing(*option_strings, **kwargs) -> None:
        if any(option in parser._option_string_actions for option in option_strings):
            return
        parser.add_argument(*option_strings, **kwargs)

    add_arg_if_missing("--run-name", default="jimu_run")
    parser.description = (
        "Jimu multi-block SAM6D/SAM3 scene capture -> direct CuRobo grasp/place. "
        "This entrypoint registers floor and wall roles at runtime."
    )
    parser.set_defaults(
        object_name="right_wall",
        cycle_object_names=list(_jimu_all_pick_roles()),
        tracked_scene_object_names=[JIMU_FLOOR_ROLE],
        bridge_script_path=str(RUNTIME_SOURCE_DIR / "foundationpose_bridge.py"),
        pick_script_path=str(RUNTIME_SOURCE_DIR / "grasp_planner.py"),
        target_selection_order="cycle",
        repeat_count=len(_jimu_all_pick_roles()),
        next_cycle_plan_prefetch=False,
        lerobot_sim2real_root=str(PORTABLE_LEROBOT_SIM2REAL_ROOT),
        urdf_path=str(PORTABLE_MANISKILL_RM75_URDF),
        srdf_path=str(PORTABLE_MANISKILL_RM75_SRDF),
        camera_extrinsic_opencv_path=str(PORTABLE_CAMERA_EXTRINSIC),
        curobo_rm75_robot_cfg=RUNTIME_SOURCE_DIR / "rm75.yml",
        curobo_rm75_urdf=PORTABLE_MANISKILL_RM75_PLANNING_URDF,
        sam6d_provider_script=direct_sam6d.DEFAULT_SAM6D_PROVIDER_SCRIPT,
        sam6d_output_root=str(SCRIPT_DIR / "sam6d_jimu_direct_runs"),
        sam6d_fixed_scene_result_file=str(PORTABLE_DEFAULT_SCENE_JSON) if PORTABLE_DEFAULT_SCENE_JSON.exists() else "",
        sam6d_reuse_scene_across_cycles=True,
        sam6d_no_pem_warmup_during_sam3=True,
        sam3_full_scene_keep_multi_instances=True,
        sam3_max_masks_per_item=len(_jimu_all_scene_roles()),
        sam3_confidence_threshold=0.20,
        sam6d_confirm_segmentation=True,
        sam6d_require_full_scene_masks=True,
        empty_grasp_check_after_lift=False,
        empty_grasp_relocalize_target=False,
        empty_grasp_max_relocalize_retries=0,
        snap_low_profile_objects_flat_on_table=False,
        fast_chain_screening=True,
        fast_chain_relation_ik_slots=16,
        fast_chain_ik_seeds=32,
        fast_chain_cuda_graph_ik=True,
        fast_chain_cuda_graph_ik_fixed_batch_size=16,
        fast_chain_cuda_graph_ik_max_batch_size=128,
        fast_chain_top_pairs=16,
        fast_chain_place_rank_grasp_limit=16,
        fixed_tabletop_fast_chain_place_rank_grasp_limit=16,
        joint_search_max_grasp_candidates=16,
        joint_search_start_collision_lift_m=0.13,
        fast_chain_allow_legacy_fallback=False,
        transport_use_prefilter_q_goal=True,
        transport_prefilter_q_goal_max_trials=1,
        transport_prefilter_q_goal_timeout=2.0,
        transport_prefilter_q_goal_num_trajopt_seeds=1,
        vertical_place_hover_height_m=0.08,
        final_contact_clearance_m=0.0,
        final_contact_segmented_ik_fallback=True,
        strict_final_contact_linear=False,
        planner_virtual_top_wall_z=1.5,
    )
    parser.add_argument(
        "--jimu-structure-preset",
        default="four_wall",
        choices=JIMU_STRUCTURE_PRESET_CHOICES,
        help="High-level Jimu structure preset. four_wall preserves the original behavior.",
    )
    parser.add_argument(
        "--jimu-custom-structure-name",
        default=jimu_structures.CUSTOM_ROOM_GRID_PRESET,
        help="Structure name for --jimu-structure-preset custom_room_grid.",
    )
    parser.add_argument(
        "--jimu-custom-room-layers",
        type=int,
        default=1,
        help="Layer count for --jimu-structure-preset custom_room_grid. Supported range: 1 to 4.",
    )
    parser.add_argument(
        "--jimu-custom-room-cells",
        default="0,0",
        help="Room grid cells for --jimu-structure-preset custom_room_grid, for example: 0,0;1,0;0,-1.",
    )
    parser.add_argument(
        "--jimu-center-floor-expanded-roof",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Build the center-floor expanded roof task with four placed surrounding floors, four center shared-edge walls, and four second-layer triangles.",
    )
    parser.add_argument(
        "--jimu-build-stage",
        choices=["all", "floor_expansion_only"],
        default="all",
        help="Restrict the center-floor expanded task to a validation stage.",
    )
    parser.add_argument(
        "--jimu-source-stack-mode",
        dest="jimu_source_stack_mode",
        action="store_true",
        default=True,
        help="For complex structures, treat unplaced same-shape blocks as coming from one external source stack instead of as obstacles.",
    )
    parser.add_argument("--no-jimu-source-stack-mode", dest="jimu_source_stack_mode", action="store_false")
    parser.add_argument("--jimu-refill-source-enabled", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-refill-slot-xy", type=float, nargs=2, default=[-0.615, -0.25])
    parser.add_argument("--jimu-triangle-refill-slot-xy", type=float, nargs=2, default=None)
    parser.add_argument("--jimu-show-source-slot-preview", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--jimu-refill-inventory-xy", type=float, nargs=2, default=[-0.60, 0.0])
    parser.add_argument("--jimu-refill-inventory-count", type=int, default=20)
    parser.add_argument("--jimu-refill-inventory-cols", type=int, default=5)
    parser.add_argument("--jimu-refill-inventory-spacing", type=float, default=0.018)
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
    parser.add_argument(
        "--jimu-reject-place-candidates-not-matching-goal-pose",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Debug filter only: reject Jimu paired place candidates whose carried object pose differs from the structure goal before CuRobo planning.",
    )
    parser.add_argument("--jimu-candidate-goal-pos-tol-m", type=float, default=0.005)
    parser.add_argument("--jimu-candidate-goal-rot-tol-deg", type=float, default=5.0)
    parser.add_argument(
        "--goal-preview-seconds",
        type=float,
        default=30.0,
        help="How long to keep a human goal preview window open. Use a negative value to wait for Enter.",
    )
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
        help="Debug fallback only: after gripper release, force the active Jimu piece to the planned goal pose before caching it.",
    )
    parser.add_argument(
        "--jimu-snap-released-piece-to-goal-if-valid",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="After physical release, snap the piece to the target only if the released pose is within tolerance and the snapped pose is collision-free.",
    )
    parser.add_argument("--jimu-release-pos-tol-m", type=float, default=0.010)
    parser.add_argument("--jimu-release-rot-tol-deg", type=float, default=10.0)
    parser.add_argument(
        "--jimu-wall-final-contact-check-limit",
        type=int,
        default=6,
        help="Limit expensive final-contact validation attempts for Jimu wall placements.",
    )
    parser.add_argument(
        "--jimu-skip-primary-fallback-when-fast-chain-empty",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="For Jimu walls, skip primary transport fallback when fast-chain screening found no ranked pair.",
    )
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
        help="SAPIEN body type for completed Jimu pieces. Kinematic is the stable default for gravity-disabled assembly; dynamic enables drift watchdog debugging.",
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
    parser.add_argument("--jimu-fail-on-robot-table-collision", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-robot-table-collision-z-m", type=float, default=0.0)
    parser.add_argument("--jimu-robot-table-collision-clearance-m", type=float, default=0.00025)
    parser.add_argument("--jimu-fail-on-held-piece-placed-piece-overlap", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-check-held-piece-overlap-during-release", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-held-piece-overlap-penetration-tol-m", type=float, default=0.00025)
    parser.add_argument("--jimu-final-state-collision-check", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-final-state-collision-box-scale", type=float, default=None)
    parser.add_argument("--jimu-final-state-penetration-tol-m", type=float, default=0.0005)
    parser.add_argument(
        "--jimu-live-sam6d",
        action="store_true",
        default=False,
        help="Disable the bundled fixed scene and run live SAM3/SAM6D camera capture.",
    )
    parser.add_argument(
        "--no-jimu-portable-maniskill-env",
        dest="jimu_portable_maniskill_env",
        action="store_false",
        default=True,
        help="Do not force-register the bundled ManiSkill PickJiaobang/RM75 environment.",
    )
    parser.add_argument(
        "--jimu-mesh-file",
        type=str,
        default="",
        help="Override the Jimu GLB mesh used for all roles. Defaults to bundled red_jimu_cube.glb when present.",
    )
    parser.add_argument(
        "--jimu-build-layers",
        choices=["first", "two"],
        default="two",
        help="Default build set: first builds four walls; two also builds four second-layer walls.",
    )
    parser.add_argument(
        "--jimu-second-layer-triangle-profile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use four red isosceles triangle panels as the second-layer pieces on top of the first-layer four walls.",
    )
    parser.add_argument(
        "--jimu-start-from-built-first-layer",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Debug second-layer assembly only: pre-place the first-layer four walls at their target poses and run only second-layer roles.",
    )
    add_arg_if_missing(
        "--jimu-full-roof-fast-v7",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Strict full Jimu roof fast benchmark profile: first-layer square walls plus second-layer triangle walls in one scene.",
    )
    add_arg_if_missing(
        "--jimu-full-roof-robust-fast-v9",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Strict robust-fast full Jimu roof profile using Grid24, triangle slots24, and fixed CUDA graph batch32.",
    )
    add_arg_if_missing(
        "--jimu-full-roof-robust-fast-v10",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Strict robust-fast v10 full Jimu roof profile with native-stage checkpointing.",
    )
    add_arg_if_missing(
        "--jimu-full-roof-robust-reliable-v11",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Strict robust-reliable v11 full Jimu roof profile with conservative triangle attached-object collision handling.",
    )
    add_arg_if_missing(
        "--jimu-full-roof-robust-reliable-v12",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Strict robust-reliable v12 full Jimu roof profile with conservative triangle attached-object native isolation.",
    )
    add_arg_if_missing(
        "--jimu-stable-native-v14-hard-refresh",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Experimental v14 diagnostic path: rebuild a fresh native planner state before triangle transport-hover MotionGen without changing candidates or strict gates.",
    )
    add_arg_if_missing(
        "--jimu-stable-native-v14-subprocess-motiongen",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Experimental v14 diagnostic path: run small floor/triangle transport-hover MotionGen calls from captured replay artifacts in a fresh subprocess.",
    )
    add_arg_if_missing("--jimu-stable-native-v14-subprocess-motiongen-max-candidates", type=int, default=1)
    add_arg_if_missing("--jimu-stable-native-v14-subprocess-motiongen-timeout-s", type=float, default=90.0)
    add_arg_if_missing(
        "--jimu-stable-native-v14-skip-pose-batch-after-q-goal-fail",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Experimental v14 diagnostic path: for tiny triangle transport-hover batches, skip pose-batch MotionGen after every q-goal prefilter MotionGen failed.",
    )
    add_arg_if_missing("--jimu-stable-native-v14-skip-pose-batch-max-candidates", type=int, default=1)
    add_arg_if_missing(
        "--jimu-stable-native-v14-skip-tiny-triangle-transport-motiongen",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Experimental v14 diagnostic path: skip tiny triangle transport-hover MotionGen batches and continue ranked chain search.",
    )
    add_arg_if_missing("--jimu-stable-native-v14-skip-tiny-triangle-transport-motiongen-max-candidates", type=int, default=1)
    add_arg_if_missing(
        "--jimu-replay-collision-world-update-case",
        type=Path,
        default=None,
        help="Replay a captured Jimu collision-world update case JSON and exit without running an episode.",
    )
    add_arg_if_missing(
        "--jimu-stable-native-v15-session-reset-before-triangle-transport",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Experimental v15 diagnostic path: rebuild the active CuRobo native session before floor/triangle transport-hover without changing candidates or strict gates.",
    )
    add_arg_if_missing(
        "--jimu-stable-native-v16-phase-child",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Internal v16 child mode: keep the requested layer/start-from-built settings while using full-roof strict profile defaults.",
    )
    add_arg_if_missing(
        "--jimu-full-roof-v9-disable-native-fd-stdout-suppression",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="For robust-fast v9, avoid low-level file-descriptor stdout/stderr redirection around native CuRobo calls.",
    )
    add_arg_if_missing(
        "--jimu-full-roof-disable-native-fd-stdout-suppression",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="For robust-fast full-roof profiles, avoid low-level file-descriptor stdout/stderr redirection around native CuRobo calls.",
    )
    add_arg_if_missing(
        "--jimu-full-roof-fast-report-dir",
        type=Path,
        default=Path("D:/codex_media/jimu"),
        help="Directory for full-roof fast v7 timing reports.",
    )
    add_arg_if_missing(
        "--jimu-full-roof-fast-quiet-child-stdout",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="For no-video full-roof fast v7 runs, keep stdout compact and write verbose per-cycle logs to the run directory.",
    )
    add_arg_if_missing(
        "--jimu-full-roof-fast-write-detail-log",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Write suppressed full-roof fast per-cycle stdout to a detail log for diagnostics. Disabled for timing runs.",
    )
    add_arg_if_missing(
        "--jimu-triangle-pair-first-direct-transport-before-lift",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="For triangle pair-first chains, try ranked direct transport before the generic start-lift recovery.",
    )
    add_arg_if_missing("--jimu-triangle-fast-onepass", action=argparse.BooleanOptionalAction, default=True)
    add_arg_if_missing("--jimu-triangle-fast-v6", action=argparse.BooleanOptionalAction, default=True)
    add_arg_if_missing("--jimu-triangle-fast-primary-only-first-pass", action=argparse.BooleanOptionalAction, default=False)
    add_arg_if_missing("--jimu-triangle-fast-v6-relation-slots", type=int, default=48)
    add_arg_if_missing("--jimu-triangle-fast-max-motiongen-chains", type=int, default=4)
    add_arg_if_missing("--jimu-triangle-fast-wide-fallback-families", action=argparse.BooleanOptionalAction, default=False)
    add_arg_if_missing("--jimu-triangle-diagnostic-broad-scan", action=argparse.BooleanOptionalAction, default=False)
    add_arg_if_missing("--sim-motion-suppress-solver-stdout", action=argparse.BooleanOptionalAction, default=False)
    add_arg_if_missing("--sim-motion-suppress-step-stdout", action=argparse.BooleanOptionalAction, default=False)
    add_arg_if_missing("--planning-profile-in-memory-only", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--jimu-debug-release-scan-target-role",
        default="",
        help="Debug only: after a selected role is placed, scan final release IK poses for this Jimu role.",
    )
    parser.add_argument(
        "--jimu-debug-release-scan-after-role",
        default="",
        help="Debug only: role placement that triggers --jimu-debug-release-scan-target-role. Defaults to the target's parent wall.",
    )
    parser.add_argument(
        "--jimu-debug-release-scan-max-candidates",
        type=int,
        default=0,
        help="Debug only: cap release IK scan candidates; 0 scans the full generated grid.",
    )
    parser.add_argument(
        "--jimu-debug-release-scan-output",
        default="",
        help="Debug only: JSON path for release IK scan results. Defaults under --debug-dir.",
    )
    parser.add_argument(
        "--jimu-debug-release-scan-relaxed-collision",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Debug only: also scan with gripper/support-link world collision relaxed.",
    )
    parser.add_argument(
        "--jimu-enforce-layer-order",
        dest="jimu_enforce_layer_order",
        action="store_true",
        default=True,
        help="Only allow second-layer Jimu roles after every selectable first-layer role has been placed.",
    )
    parser.add_argument(
        "--no-jimu-enforce-layer-order",
        dest="jimu_enforce_layer_order",
        action="store_false",
        help="Allow first-layer and second-layer Jimu roles to be selected from the same target pool.",
    )
    parser.add_argument(
        "--jimu-scene-roles",
        type=str,
        nargs="*",
        default=None,
        help="Role names represented by the same-object SAM6D detections.",
    )
    parser.add_argument(
        "--jimu-provider-object-name",
        type=str,
        default=JIMU_PROVIDER_OBJECT_NAME,
        help="Object spec sent to SAM6D for every Jimu instance.",
    )
    parser.add_argument(
        "--jimu-sam6d-provider-script",
        "--jimu-assembly-sam6d-provider-script",
        dest="jimu_sam6d_provider_script",
        type=str,
        default="",
        help="SAM6D provider script used by the portable same-object subprocess call.",
    )
    parser.add_argument(
        "--jimu-sam6d-max-pem-batch-size",
        type=int,
        default=5,
        help="Maximum same-object Jimu instances sent to one SAM6D PEM batch; larger scenes are split.",
    )
    parser.add_argument(
        "--jimu-role-instance-map",
        type=str,
        nargs="*",
        default=None,
        help="Optional role:index mapping after checking the SAM3/SAM6D overlay, e.g. floor:3 right_wall:0.",
    )
    parser.add_argument(
        "--jimu-floor-normal-threshold",
        type=float,
        default=0.65,
        help="Minimum abs(dot(block local Y, base Z)) used to auto-select the flat floor plate.",
    )
    parser.add_argument("--jimu-wall-hover-height", type=float, default=0.08)
    parser.add_argument("--jimu-wall-release-retreat-height", type=float, default=0.08)
    parser.add_argument("--jimu-second-layer-hover-height", type=float, default=0.08)
    parser.add_argument("--jimu-second-layer-release-retreat-height", type=float, default=0.08)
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
    parser.add_argument(
        "--jimu-wall-outside-approach-distance-m",
        type=float,
        default=0.06,
        help="Horizontal offset from the final wall pose for exterior-wall outside-in final contact.",
    )
    parser.add_argument(
        "--jimu-wall-outside-approach-distances-m",
        type=float,
        nargs="*",
        default=[],
        help="Optional list of horizontal side-push pre-place offsets for exterior-wall final contact.",
    )
    parser.add_argument(
        "--jimu-strict-final-contact-gripper-collision",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep gripper support-link world collision enabled during Jimu final contact so the hand cannot brush completed walls.",
    )
    parser.add_argument(
        "--jimu-strict-gripper-world-collision",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep gripper support-link world collision enabled during Jimu grasp, lift, transport, and place planning.",
    )
    parser.add_argument(
        "--jimu-strict-attached-object-world-collision",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep the grasped Jimu tile collision enabled against completed pieces during lift, transport, and final contact.",
    )
    parser.add_argument(
        "--jimu-final-contact-attached-validation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reject Jimu final-contact paths where the held tile collides with already placed pieces.",
    )
    parser.add_argument(
        "--jimu-second-layer-z-extra",
        type=float,
        default=0.0,
        help="Extra offset along the parent wall local Z when stacking a second-layer wall.",
    )
    parser.add_argument(
        "--jimu-place-symmetry-deg",
        type=float,
        nargs="*",
        default=[0.0, 90.0, 180.0, 270.0],
        help="Equivalent local-Y in-plane rotations for Jimu wall release poses.",
    )
    parser.add_argument(
        "--jimu-fast-chain-symmetry-expand-max-per-grasp",
        type=int,
        default=12,
        help="Maximum Jimu symmetry place candidates evaluated per grasp relation in the fast-chain expansion pass.",
    )
    parser.add_argument("--jimu-place-symmetry-enabled", dest="jimu_place_symmetry_enabled", action="store_true", default=False)
    parser.add_argument("--no-jimu-place-symmetry", dest="jimu_place_symmetry_enabled", action="store_false")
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
        help="Number of Jimu bound Grid relation candidates. 16 preserves Grid16; 32/64 enable expanded experimental samplers.",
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
    add_arg_if_missing(
        "--jimu-square-wall-xy-robust-v1",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable square-wall-only XY robust candidate ranking and diagnostics.",
    )
    add_arg_if_missing(
        "--jimu-square-wall-robust-report-dir",
        type=Path,
        default=Path("D:/codex_media/jimu"),
        help="Directory for square-wall robust JSONL diagnostic reports.",
    )
    add_arg_if_missing(
        "--jimu-square-wall-robust-wide-budget",
        choices=["auto", "off", "on"],
        default="auto",
        help="Square-wall robust budget mode. auto uses the balanced fast profile; on restores wider diagnostic screening.",
    )
    add_arg_if_missing(
        "--jimu-square-wall-robust-fast-v2",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the balanced square-wall robust speed profile: Grid48/top8 by default, with strict gates unchanged.",
    )
    add_arg_if_missing(
        "--jimu-square-wall-robust-fast-top-pairs",
        type=int,
        default=8,
        help="Square-wall robust fast mode: maximum ranked IK chains sent to sequential MotionGen before failure.",
    )
    parser.add_argument(
        "--jimu-parallel-grasp-place",
        dest="jimu_parallel_grasp_place",
        action="store_true",
        default=True,
        help="For Jimu walls, keep the solved grasp TCP relation and apply only the required world-Z yaw plus translation to the target center.",
    )
    parser.add_argument("--no-jimu-parallel-grasp-place", dest="jimu_parallel_grasp_place", action="store_false")
    parser.add_argument(
        "--jimu-scripted-sim-fallback",
        dest="jimu_scripted_sim_fallback",
        action="store_true",
        default=False,
        help="In dry-run complex-structure demos, complete a failed CuRobo cycle by moving the active Jimu tile directly to the computed target pose.",
    )
    parser.add_argument("--no-jimu-scripted-sim-fallback", dest="jimu_scripted_sim_fallback", action="store_false")
    parser.add_argument("--jimu-scripted-sim-fallback-steps", type=int, default=24)
    parser.add_argument("--jimu-scripted-sim-fallback-lift-m", type=float, default=0.12)
    parser.add_argument(
        "--jimu-scripted-sim-preempt-min-layer",
        type=int,
        default=3,
        help="When scripted sim fallback is enabled, skip CuRobo entirely for Jimu layers at or above this layer.",
    )
    parser.add_argument(
        "--jimu-scripted-sim-preempt-after-cycle",
        type=int,
        default=0,
        help="When scripted sim fallback is enabled, only preempt CuRobo after this 1-based cycle index.",
    )
    parser.add_argument(
        "--jimu-parallel-grasp-place-max-sources-per-grasp",
        type=int,
        default=1,
        help="Number of target-center source place candidates converted to parallel-grasp place per grasp relation.",
    )
    parser.add_argument(
        "--jimu-parallel-grasp-place-snap-yaw-90",
        dest="jimu_parallel_grasp_place_snap_yaw_90",
        action="store_true",
        default=True,
        help="Snap the world-Z release yaw correction to 90-degree increments for Jimu walls.",
    )
    parser.add_argument(
        "--no-jimu-parallel-grasp-place-snap-yaw-90",
        dest="jimu_parallel_grasp_place_snap_yaw_90",
        action="store_false",
    )
    parser.add_argument(
        "--jimu-canonicalize-local-frames",
        dest="jimu_canonicalize_local_frames",
        action="store_true",
        default=True,
        help="Rebuild Jimu local frames before loading SAM6D poses: floor local Y is world Z; wall local Z is world Z.",
    )
    parser.add_argument("--no-jimu-canonicalize-local-frames", dest="jimu_canonicalize_local_frames", action="store_false")
    parser.add_argument(
        "--jimu-canonical-snap-cardinal",
        dest="jimu_canonical_snap_cardinal",
        action="store_true",
        default=True,
        help="Snap canonical Jimu horizontal axes to the nearest base-frame cardinal direction.",
    )
    parser.add_argument("--no-jimu-canonical-snap-cardinal", dest="jimu_canonical_snap_cardinal", action="store_false")
    parser.add_argument(
        "--jimu-cad-to-sim-correction",
        choices=["auto", "none", "red_jimu_cube", "red_bricks_cube"],
        default="none",
        help=(
            "Local-frame correction before loading SAM6D poses into the direct GLB scene. "
            "Default none because this entrypoint uses the same red_jimu_cube.glb mesh for SAM6D and simulation."
        ),
    )
    parser.add_argument(
        "--jimu-cad-to-sim-local-rpy-deg",
        type=str,
        default="",
        help="Override the Jimu CAD-to-sim local rotation as 'roll,pitch,yaw' degrees.",
    )
    parser.add_argument(
        "--jimu-attached-sphere-radius-m",
        type=float,
        default=0.004,
        help="Radius for the Jimu planar attached-payload collision sphere grid used by cuRobo transport.",
    )
    parser.add_argument("--jimu-attached-sphere-long-count", type=int, default=3)
    parser.add_argument("--jimu-attached-sphere-wide-count", type=int, default=3)
    parser.add_argument("--jimu-attached-sphere-skip-center", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-attached-sphere-span-scale", type=float, default=0.89)
    parser.add_argument("--jimu-attached-sphere-dim-scale", type=float, default=1.00)
    parser.add_argument(
        "--jimu-partial-open-during-post-place-clearance",
        dest="jimu_partial_open_during_post_place_clearance",
        action="store_true",
        default=False,
        help="Release with a partial gripper opening, lift away with that opening, then fully open after clearance.",
    )
    parser.add_argument(
        "--no-jimu-partial-open-during-post-place-clearance",
        dest="jimu_partial_open_during_post_place_clearance",
        action="store_false",
    )
    parser.add_argument(
        "--jimu-release-partial-open-fraction",
        type=float,
        default=0.70,
        help="Partial release opening as a fraction from full-open to closed; 0=open, 1=closed.",
    )
    parser.add_argument(
        "--jimu-partial-open-target-width-factor",
        type=float,
        default=2.0,
        help="Semantic release target for Jimu partial opening: if grasped width is a, first open to about factor*a before retreat.",
    )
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
    parser.add_argument(
        "--jimu-floor-front-face-flat-place",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use direct front-face/broad-face floor grasping and flat placement for center-floor expansion.",
    )
    parser.add_argument("--jimu-floor-front-face-pad-gap-tol-m", type=float, default=0.0015)
    parser.add_argument("--jimu-floor-front-face-pad-origin-inner-offset-m", type=float, default=0.009)
    parser.add_argument("--jimu-floor-front-face-tip-clearance-tol-m", type=float, default=0.001)
    parser.add_argument("--jimu-floor-front-face-center-approach-min-dot", type=float, default=0.98)
    parser.add_argument("--jimu-floor-front-face-pad-half-size-m", type=float, default=0.0030)
    parser.add_argument("--jimu-floor-front-face-max-sim-close-value", type=float, default=0.98)
    parser.add_argument("--jimu-floor-front-face-fixed-sim-close-value", type=float, default=None)
    parser.add_argument("--jimu-floor-front-face-visual-debug-continue-after-grasp-gate", action="store_true", default=False)
    parser.add_argument("--jimu-floor-front-face-max-close-fraction", type=float, default=0.85)
    parser.add_argument("--jimu-floor-front-face-real-contact-probe", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-floor-front-face-real-contact-gate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--jimu-floor-front-face-real-contact-height-offsets-m",
        type=float,
        nargs="*",
        default=[0.0],
    )
    parser.add_argument(
        "--jimu-floor-front-face-real-contact-approach-offsets-m",
        type=float,
        nargs="*",
        default=[-0.010, -0.008, -0.006, -0.004, -0.002, 0.0, 0.002, 0.004],
    )
    parser.add_argument(
        "--jimu-floor-front-face-real-contact-close-offsets",
        type=float,
        nargs="*",
        default=[0.0, 0.02, 0.04],
    )
    parser.add_argument("--jimu-floor-front-face-real-contact-min-force-n", type=float, default=0.05)
    parser.add_argument("--jimu-floor-front-face-real-contact-max-object-shift-m", type=float, default=0.012)
    parser.add_argument("--jimu-floor-front-face-real-contact-allow-gap-proxy", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jimu-floor-front-face-real-contact-max-clamp-margin-m", type=float, default=0.0015)
    parser.add_argument("--jimu-floor-front-face-real-contact-max-air-gap-m", type=float, default=0.00010)
    parser.add_argument(
        "--jimu-table-floor-physics-lift-probe",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Stop after a true no-attach physics lift probe on the initial tabletop floor.",
    )
    parser.add_argument("--jimu-table-floor-physics-lift-height-m", type=float, default=0.050)
    parser.add_argument("--jimu-table-floor-physics-min-object-lift-m", type=float, default=0.015)
    parser.add_argument("--jimu-table-floor-physics-min-grasp-force-n", type=float, default=0.05)
    parser.add_argument(
        "--jimu-table-floor-physics-close-only-probe",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Stop the tabletop floor physics probe after the target pad gap is reached and recorded.",
    )
    parser.add_argument(
        "--jimu-table-floor-physics-sustain-close-force-probe",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="After close-only tabletop floor probe, continue closing and record left/right pad contact forces.",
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
        "--jimu-full-open-after-post-place-clearance",
        dest="jimu_full_open_after_post_place_clearance",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--no-jimu-full-open-after-post-place-clearance",
        dest="jimu_full_open_after_post_place_clearance",
        action="store_false",
    )
    parser.add_argument(
        "--jimu-print-role-assignment",
        dest="jimu_print_role_assignment",
        action="store_true",
        default=True,
    )
    parser.add_argument("--no-jimu-print-role-assignment", dest="jimu_print_role_assignment", action="store_false")
    parser.add_argument(
        "--save-final-render-path",
        type=str,
        default="",
        help="Save one final simulator render after the full structure run finishes.",
    )
    return parser


def parse_args():
    args = build_arg_parser().parse_args()
    wall_bottom_clearance_explicit = "--jimu-wall-bottom-clearance-m" in sys.argv[1:]
    build_order_explicit = "--jimu-build-order" in sys.argv[1:]
    floor_pad_gap_tol_explicit = "--jimu-floor-front-face-pad-gap-tol-m" in sys.argv[1:]
    partial_open_explicit = (
        "--jimu-partial-open-during-post-place-clearance" in sys.argv[1:]
        or "--no-jimu-partial-open-during-post-place-clearance" in sys.argv[1:]
    )
    if bool(getattr(args, "jimu_center_floor_expanded_roof", False)):
        args.jimu_structure_preset = CENTER_FLOOR_EXPANDED_ROOF_PRESET
        if bool(getattr(args, "jimu_table_floor_physics_lift_probe", False)):
            args.jimu_build_layers = "first"
            args.jimu_second_layer_triangle_profile = False
            args.jimu_full_roof_fast_v7 = False
            args.jimu_full_roof_robust_fast_v9 = False
            args.jimu_full_roof_robust_fast_v10 = False
            args.jimu_full_roof_robust_reliable_v11 = False
            args.jimu_full_roof_robust_reliable_v12 = False
            args.jimu_curobo_batch_fast_profile = False
            args.jimu_grid16_relation_profile = False
            args.fast_chain_screening = False
            args.fast_chain_cuda_graph_ik = False
            args.fast_chain_allow_legacy_fallback = True
            args.jimu_source_stack_mode = False
            args.jimu_refill_source_enabled = False
            args.jimu_floor_front_face_real_contact_probe = False
            args.jimu_floor_front_face_real_contact_gate = False
        else:
            args.jimu_build_layers = "two"
            args.jimu_second_layer_triangle_profile = True
            args.jimu_full_roof_robust_reliable_v11 = True
            if not partial_open_explicit:
                args.jimu_partial_open_during_post_place_clearance = True
            args.jimu_full_open_after_post_place_clearance = True
        args.jimu_floor_front_face_flat_place = True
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
    if bool(getattr(args, "jimu_full_roof_robust_reliable_v12", False)):
        args.jimu_full_roof_robust_reliable_v11 = True
    if bool(getattr(args, "jimu_full_roof_robust_reliable_v11", False)):
        args.jimu_full_roof_robust_fast_v10 = True
    if bool(getattr(args, "jimu_full_roof_robust_fast_v10", False)):
        args.jimu_full_roof_robust_fast_v9 = True
    if bool(getattr(args, "jimu_full_roof_robust_fast_v9", False)):
        args.jimu_full_roof_fast_v7 = True
    if bool(getattr(args, "jimu_full_roof_fast_v7", False)):
        if not bool(getattr(args, "jimu_stable_native_v16_phase_child", False)):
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
        args.planning_profile_in_memory_only = True
        args.jimu_validate_fused_place_before_playback = False
        args.jimu_release_pos_tol_m = 0.005
        args.jimu_release_rot_tol_deg = 5.0
        args.jimu_fail_on_release_pose_error = True
    if bool(getattr(args, "jimu_start_from_built_first_layer", False)):
        args.jimu_build_layers = "two"
    install_jimu_object_specs(args)
    default_pick_roles = _default_pick_roles_for_layers(getattr(args, "jimu_build_layers", "two"))
    if bool(getattr(args, "jimu_start_from_built_first_layer", False)):
        default_pick_roles = [role for role in default_pick_roles if role in set(JIMU_SECOND_LAYER_ROLES)]
    if str(getattr(args, "jimu_build_stage", "all") or "all") == "floor_expansion_only":
        default_pick_roles = [role for role in default_pick_roles if _jimu_role_kind(get_active_jimu_structure().role_specs[role]) == "floor"]
    default_scene_roles = _default_scene_roles_for_layers(getattr(args, "jimu_build_layers", "two"))
    if str(getattr(args, "jimu_build_stage", "all") or "all") == "floor_expansion_only":
        default_scene_roles = [JIMU_FLOOR_ROLE, *default_pick_roles]
    if _argv_has_option("--cycle-object-names"):
        args.cycle_object_names = _split_names(getattr(args, "cycle_object_names", None)) or default_pick_roles
    else:
        args.cycle_object_names = default_pick_roles
    args.cycle_object_names = _jimu_order_cycle_names_from_active_structure(args.cycle_object_names, args)
    if _argv_has_option("--jimu-scene-roles"):
        args.jimu_scene_roles = _split_names(getattr(args, "jimu_scene_roles", None)) or default_scene_roles
    else:
        args.jimu_scene_roles = default_scene_roles
    args.tracked_scene_object_names = _split_names(getattr(args, "tracked_scene_object_names", None))
    if JIMU_FLOOR_ROLE not in args.tracked_scene_object_names:
        args.tracked_scene_object_names.insert(0, JIMU_FLOOR_ROLE)
    if _argv_has_option("--repeat-count"):
        args.repeat_count = max(int(getattr(args, "repeat_count", len(default_pick_roles))), len(args.cycle_object_names))
    else:
        args.repeat_count = len(args.cycle_object_names)
    args.sam3_full_scene_keep_multi_instances = True
    args.sam3_max_masks_per_item = max(int(getattr(args, "sam3_max_masks_per_item", 1) or 1), len(args.jimu_scene_roles))
    if bool(getattr(args, "jimu_live_sam6d", False)):
        args.sam6d_fixed_scene_result_file = ""
    elif not str(getattr(args, "sam6d_fixed_scene_result_file", "") or "").strip() and PORTABLE_DEFAULT_SCENE_JSON.exists():
        args.sam6d_fixed_scene_result_file = str(PORTABLE_DEFAULT_SCENE_JSON)
    if bool(getattr(args, "skip_foundationpose", False)):
        print("[jimu-sam6d] ignoring --skip-foundationpose; this entrypoint uses SAM6D camera poses")
        args.skip_foundationpose = False
    if (
        bool(getattr(args, "jimu_portable_maniskill_env", True))
        and PORTABLE_MANISKILL_ROOT.exists()
        and not _argv_has_option("--extra-maniskill-package-root")
    ):
        args.extra_maniskill_package_root = str(PORTABLE_MANISKILL_ROOT)
    if PORTABLE_MANISKILL_RM75_URDF.exists() and not _argv_has_option("--urdf-path"):
        args.urdf_path = str(PORTABLE_MANISKILL_RM75_URDF)
    if PORTABLE_MANISKILL_RM75_SRDF.exists() and not _argv_has_option("--srdf-path"):
        args.srdf_path = str(PORTABLE_MANISKILL_RM75_SRDF)
    if PORTABLE_MANISKILL_RM75_PLANNING_URDF.exists() and not _argv_has_option("--curobo-rm75-urdf"):
        args.curobo_rm75_urdf = PORTABLE_MANISKILL_RM75_PLANNING_URDF
    if not _argv_has_option("--curobo-rm75-robot-cfg"):
        args.curobo_rm75_robot_cfg = RUNTIME_SOURCE_DIR / "rm75.yml"
    if PORTABLE_CAMERA_EXTRINSIC.exists() and not _argv_has_option("--camera-extrinsic-opencv-path"):
        args.camera_extrinsic_opencv_path = str(PORTABLE_CAMERA_EXTRINSIC)
    portable_env_loaded = install_portable_maniskill_env(bool(getattr(args, "jimu_portable_maniskill_env", True)))
    install_jimu_runtime_config(args)
    if bool(getattr(args, "jimu_curobo_batch_fast_profile", False)):
        batch_fast_max_complete_chains = max(
            int(getattr(args, "jimu_batch_fast_max_complete_chains", 2) or 0),
            1,
        )
        grid_relation_count = max(int(getattr(args, "jimu_grid_relation_count", 16) or 16), 16)
        square_wall_robust = bool(getattr(args, "jimu_square_wall_xy_robust_v1", False))
        square_wall_robust_budget = str(
            getattr(args, "jimu_square_wall_robust_wide_budget", "auto") or "auto"
        ).lower()
        if square_wall_robust:
            if bool(getattr(args, "jimu_full_roof_fast_v7", False)):
                grid_relation_count = min(max(grid_relation_count, 16), 32)
            elif square_wall_robust_budget == "on":
                grid_relation_count = max(grid_relation_count, 64)
            elif bool(getattr(args, "jimu_square_wall_robust_fast_v2", True)) and square_wall_robust_budget == "auto":
                grid_relation_count = 48
            elif square_wall_robust_budget != "off":
                grid_relation_count = max(grid_relation_count, 64)
        if square_wall_robust and square_wall_robust_budget == "on":
            batch_fast_max_complete_chains = max(batch_fast_max_complete_chains, 6)
        triangle_fast_onepass = bool(
            getattr(args, "jimu_second_layer_triangle_profile", False)
            and getattr(args, "jimu_triangle_fast_onepass", True)
        )
        relation_slot_count = grid_relation_count
        if (
            triangle_fast_onepass
            and bool(getattr(args, "jimu_triangle_fast_v6", True))
            and bool(getattr(args, "jimu_triangle_fast_primary_only_first_pass", False))
            and not bool(getattr(args, "jimu_triangle_fast_wide_fallback_families", False))
            and not bool(getattr(args, "jimu_triangle_diagnostic_broad_scan", False))
        ):
            relation_slot_count = min(
                grid_relation_count,
                max(1, int(getattr(args, "jimu_triangle_fast_v6_relation_slots", 48) or 48)),
            )
        if triangle_fast_onepass:
            batch_fast_max_complete_chains = 1
        args.jimu_grid16_relation_profile = True
        args.jimu_parallel_grasp_place = True
        args.jimu_parallel_grasp_place_max_sources_per_grasp = 1
        args.jimu_parallel_grasp_place_snap_yaw_90 = True
        args.fast_chain_screening = True
        args.fast_chain_relation_ik_slots = relation_slot_count
        args.fast_chain_ik_seeds = 32
        args.fast_chain_cuda_graph_ik = True
        if _argv_has_option("--fast-chain-cuda-graph-ik-fixed-batch-size"):
            args.fast_chain_cuda_graph_ik_fixed_batch_size = max(
                1,
                int(getattr(args, "fast_chain_cuda_graph_ik_fixed_batch_size", 16) or 16),
            )
        else:
            args.fast_chain_cuda_graph_ik_fixed_batch_size = (
                32
                if bool(getattr(args, "jimu_full_roof_fast_v7", False))
                else min(max(grid_relation_count, 16), 64)
            )
        args.fast_chain_top_pairs = (
            grid_relation_count
            if bool(getattr(args, "jimu_full_roof_fast_v7", False))
            else (
                max(1, int(getattr(args, "jimu_triangle_fast_max_motiongen_chains", 4) or 4))
                if triangle_fast_onepass
                else grid_relation_count
            )
        )
        if square_wall_robust:
            square_top_pairs = max(1, int(getattr(args, "jimu_square_wall_robust_fast_top_pairs", 8) or 8))
            args.fast_chain_top_pairs = min(int(args.fast_chain_top_pairs), square_top_pairs)
        args.fast_chain_place_rank_grasp_limit = min(relation_slot_count, 16) if triangle_fast_onepass else grid_relation_count
        args.fixed_tabletop_fast_chain_place_rank_grasp_limit = (
            min(relation_slot_count, 16) if triangle_fast_onepass else grid_relation_count
        )
        args.fast_chain_initial_grasp_winners = 1
        args.fast_chain_allow_legacy_fallback = False
        args.jimu_place_symmetry_enabled = True
        args.jimu_place_symmetry_deg = [0.0, 180.0]
        args.joint_search_primary_fallback_after_fast_ik_fail = False
        args.joint_search_max_feasible_chains = batch_fast_max_complete_chains
        args.jimu_wall_final_contact_check_limit = batch_fast_max_complete_chains
        if square_wall_robust:
            args.jimu_batch_fast_adaptive_complete_chains = False
        args.jimu_batch_fast_adaptive_complete_chains = bool(
            getattr(args, "jimu_batch_fast_adaptive_complete_chains", True)
        )
        args.jimu_fast_standard_profile = False
        args.jimu_fast_standard_cap_fallback_candidates = 0
        args.release_pose_error_safe_retries = 0
        args.empty_grasp_max_relocalize_retries = 0
        args.reselect_target_on_planning_failure = False
        args.jimu_skip_primary_fallback_when_fast_chain_empty = True
        args.sim_motion_playback_hold_steps = 0
        args.sim_motion_playback_goal_hold_max_steps = 0
        args.final_contact_segmented_ik_fallback = False
        print(
            f"[jimu-batch-fast] enabled: Grid{grid_relation_count} CUDA-graph IK, "
            f"top_pairs={int(args.fast_chain_top_pairs)}, "
            f"max_complete_chains={batch_fast_max_complete_chains}, "
            f"adaptive_complete_chains={bool(getattr(args, 'jimu_batch_fast_adaptive_complete_chains', True))}, "
            "fallback/retry disabled"
        )
    grid16_motiongen_top_k = int(getattr(args, "jimu_grid16_motiongen_top_k", 0) or 0)
    if bool(getattr(args, "jimu_grid16_relation_profile", False)) and grid16_motiongen_top_k > 0:
        original_top_pairs = int(getattr(args, "fast_chain_top_pairs", 1) or 1)
        capped_top_pairs = max(1, min(original_top_pairs, grid16_motiongen_top_k))
        args.fast_chain_top_pairs = capped_top_pairs
        args.jimu_grid16_motiongen_top_k_effective = capped_top_pairs
        print(
            "[jimu-grid16] MotionGen top-K cap enabled: "
            f"top_k={grid16_motiongen_top_k}, fast_chain_top_pairs {original_top_pairs}->{capped_top_pairs}"
        )
    mesh_file = _jimu_mesh_file_override(args)
    fixed_scene = str(getattr(args, "sam6d_fixed_scene_result_file", "") or "")
    print(f"[jimu config] mesh_file={mesh_file or 'object_specs default'}")
    print(f"[jimu config] scene_source={'live_sam6d' if not fixed_scene else fixed_scene}")
    print(
        "[jimu config] maniskill_env="
        f"{'portable' if portable_env_loaded else 'external'}, "
        f"extra_root={str(getattr(args, 'extra_maniskill_package_root', '') or '')}"
    )
    print(
        "[jimu config] rm75_assets="
        f"urdf={str(getattr(args, 'urdf_path', '') or '')}, "
        f"srdf={str(getattr(args, 'srdf_path', '') or '')}, "
        f"curobo_urdf={str(getattr(args, 'curobo_rm75_urdf', '') or '')}"
    )
    print(f"[jimu config] cad_to_sim_local_rpy_deg={list(_jimu_cad_to_sim_rpy_deg(args))}")
    print(f"[jimu config] snap_low_profile_objects_flat_on_table={bool(args.snap_low_profile_objects_flat_on_table)}")
    print(
        "[jimu config] build_layers="
        f"{str(args.jimu_build_layers)}, scene_roles={list(args.jimu_scene_roles)}, "
        f"cycle_roles={list(args.cycle_object_names)}, repeat_count={int(args.repeat_count)}, "
        f"enforce_layer_order={bool(args.jimu_enforce_layer_order)}"
    )
    print(
        "[jimu config] fast_chain_flow=ik_batch_intersection, "
        f"slots={int(args.fast_chain_relation_ik_slots)}, "
        f"seeds={int(args.fast_chain_ik_seeds)}, "
        f"cuda_graph={bool(args.fast_chain_cuda_graph_ik)}, "
        f"fixed_batch={int(args.fast_chain_cuda_graph_ik_fixed_batch_size)}, "
        f"top_pairs={int(args.fast_chain_top_pairs)}, "
        f"legacy_fallback={bool(args.fast_chain_allow_legacy_fallback)}"
    )
    print(
        "[jimu config] transport_q_goal_prefilter="
        f"{bool(args.transport_use_prefilter_q_goal)}, "
        f"trials={int(args.transport_prefilter_q_goal_max_trials)}, "
        f"timeout={float(args.transport_prefilter_q_goal_timeout):.2f}, "
        f"trajopt_seeds={int(args.transport_prefilter_q_goal_num_trajopt_seeds)}"
    )
    print(f"[jimu config] empty_grasp_check_after_lift={bool(args.empty_grasp_check_after_lift)}")
    print(
        "[jimu config] release_pose_control="
        f"pin_to_goal={bool(args.jimu_pin_released_piece_to_goal)}, "
        f"snap_if_valid={bool(args.jimu_snap_released_piece_to_goal_if_valid)}, "
        f"pos_tol={float(args.jimu_release_pos_tol_m) * 1000.0:.1f}mm, "
        f"rot_tol={float(args.jimu_release_rot_tol_deg):.1f}deg"
    )
    print(
        "[jimu config] jimu place rules use vertical_place auto-classification, "
        f"vertical_place_hover_height_m={float(args.vertical_place_hover_height_m):.3f}, "
        f"final_contact_clearance_m={float(args.final_contact_clearance_m):.3f}, "
        f"start_collision_lift_m={float(args.joint_search_start_collision_lift_m):.3f}, "
        f"virtual_top_wall_z={float(args.planner_virtual_top_wall_z):.3f}"
    )
    print(
        "[jimu config] canonical_frames="
        f"{bool(args.jimu_canonicalize_local_frames)}, "
        f"snap_cardinal={bool(args.jimu_canonical_snap_cardinal)}, "
        f"place_symmetry_enabled={bool(args.jimu_place_symmetry_enabled)}, "
        f"place_symmetry_deg={np.round(np.asarray(_jimu_symmetry_degrees(args), dtype=np.float32), 1).tolist()}, "
        f"grid16_relation_profile={bool(args.jimu_grid16_relation_profile)}, "
        f"batch_fast_profile={bool(getattr(args, 'jimu_curobo_batch_fast_profile', False))}, "
        f"batch_fast_max_complete_chains={int(getattr(args, 'jimu_batch_fast_max_complete_chains', 0) or 0)}, "
        f"grid16_motiongen_top_k={int(getattr(args, 'jimu_grid16_motiongen_top_k', 0) or 0)}, "
        f"parallel_grasp_place={bool(args.jimu_parallel_grasp_place)}, "
        f"parallel_sources_per_grasp={int(args.jimu_parallel_grasp_place_max_sources_per_grasp)}, "
        f"parallel_snap_yaw_90={bool(args.jimu_parallel_grasp_place_snap_yaw_90)}"
    )
    print(
        "[jimu config] attached_payload_grid="
        f"{int(args.jimu_attached_sphere_long_count)}x{int(args.jimu_attached_sphere_wide_count)}, "
        f"radius={float(args.jimu_attached_sphere_radius_m) * 1000.0:.1f}mm, "
        f"span_scale={float(args.jimu_attached_sphere_span_scale):.2f}, "
        f"dim_scale={float(args.jimu_attached_sphere_dim_scale):.2f}"
    )
    print(
        "[jimu config] post_place_gripper="
        f"partial_enabled={bool(args.jimu_partial_open_during_post_place_clearance)}, "
        f"partial_fraction={float(args.jimu_release_partial_open_fraction):.2f}, "
        f"partial_value={_jimu_partial_release_gripper_value(args):.3f}, "
        f"full_open_after_clearance={bool(args.jimu_full_open_after_post_place_clearance)}"
    )
    direct._configure_curobo_torch_extensions(args)
    return args


def _preparse_option_value(option_name: str) -> str | None:
    prefix = f"{option_name}="
    argv = list(sys.argv[1:])
    for idx, item in enumerate(argv):
        if item == option_name and idx + 1 < len(argv):
            return argv[idx + 1]
        if item.startswith(prefix):
            return item.split("=", 1)[1]
    return None


def _preparse_has_option(option_name: str) -> bool:
    prefix = f"{option_name}="
    return any(arg == option_name or str(arg).startswith(prefix) for arg in sys.argv[1:])


def _remove_replay_args_from_argv() -> None:
    remove_with_value = {
        "--replay-motion-trace",
        "--replay-motion-video-path",
        "--replay-motion-frames-dir",
        "--replay-motion-fps",
        "--replay-motion-every-n",
    }
    remove_flags = {"--replay-motion-only"}
    new_argv = [sys.argv[0]]
    idx = 1
    while idx < len(sys.argv):
        item = sys.argv[idx]
        if item in remove_flags:
            idx += 1
            continue
        if item in remove_with_value:
            idx += 2
            continue
        if any(item.startswith(f"{name}=") for name in remove_with_value):
            idx += 1
            continue
        new_argv.append(item)
        idx += 1
    sys.argv[:] = new_argv


def _rgb_from_render_value(value):
    image = direct.targeted.base._rgb_array_from_render_value(value)
    if image is not None:
        return image
    return None


def _capture_replay_frame(demo, args):
    image = None
    if getattr(args, "render_mode", None) == "human":
        try:
            image = direct.targeted.base.capture_failure_render_image(demo, args)
        except Exception:
            image = None
    if image is None:
        try:
            image = _rgb_from_render_value(demo.env.render())
        except Exception:
            image = None
    return image


def _normalize_replay_frame(image) -> np.ndarray | None:
    if image is None:
        return None
    arr = np.asarray(image)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[-1] < 3:
        return None
    arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        if np.nanmax(arr) <= 1.5:
            arr = arr * 255.0
        arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
    height, width = arr.shape[:2]
    pad_h = height % 2
    pad_w = width % 2
    if pad_h or pad_w:
        arr = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    return np.ascontiguousarray(arr)


def _load_motion_trace(trace_path: Path) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    with trace_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if item.get("type") == "step":
                steps.append(item)
    return steps


def _make_replay_action(env, q: np.ndarray, gripper: float) -> Any:
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    flat = action.reshape(-1)
    flat[: min(7, flat.size)] = np.asarray(q, dtype=np.float32).reshape(-1)[: min(7, flat.size)]
    if flat.size > 7:
        flat[7] = np.float32(gripper)
    try:
        import torch

        device = getattr(getattr(env.unwrapped, "device", None), "type", None) or getattr(env.unwrapped, "device", "cpu")
        return torch.as_tensor(action, dtype=torch.float32, device=device)
    except Exception:
        return action


def _set_replay_robot_qpos(env, q: np.ndarray) -> None:
    try:
        robot = env.unwrapped.agent.robot
        joints = [joint.get_name() for joint in robot.get_active_joints()]
        arm_indices = [joints.index(f"joint_{idx}") for idx in range(1, 8)]
        full_q = np.asarray(robot.get_qpos(), dtype=np.float32).reshape(-1).copy()
        arm_q = np.asarray(q, dtype=np.float32).reshape(-1)[:7]
        full_q[arm_indices] = arm_q[: len(arm_indices)]
        robot.set_qpos(full_q)
        set_qvel = getattr(robot, "set_qvel", None)
        if callable(set_qvel):
            set_qvel(np.zeros_like(full_q, dtype=np.float32))
    except Exception:
        return


def _create_replay_env(args, bridge_mod):
    import gymnasium as gym

    args.env_id = bridge_mod.ensure_pick_jiaobang_env_registered(args.env_id, args.extra_maniskill_package_root)
    env_kwargs = dict(
        robot_uids="RM75",
        obs_mode="none",
        control_mode="pd_joint_pos",
        render_mode=args.render_mode,
        max_episode_steps=args.max_episode_steps,
        object_asset_path=args.sim_asset_file,
        object_scale=args.sim_asset_scale,
    )
    if bool(getattr(args, "jimu_disable_gravity", False)):
        env_kwargs["sim_config"] = {
            "scene_config": {"gravity": np.asarray([0.0, 0.0, 0.0], dtype=np.float64)}
        }
    render_backend = str(getattr(args, "render_backend", "") or "").strip()
    if render_backend:
        env_kwargs["render_backend"] = render_backend
    env = gym.make(args.env_id, **env_kwargs)
    env.reset(seed=args.seed)
    try:
        bridge_mod.apply_pick_object_physics_profile(env, args)
    except Exception:
        pass
    return env


def replay_motion_trace_main() -> int:
    trace_path_raw = _preparse_option_value("--replay-motion-trace")
    if not trace_path_raw:
        raise SystemExit("--replay-motion-trace is required")
    video_path_raw = _preparse_option_value("--replay-motion-video-path")
    if not video_path_raw:
        raise SystemExit("--replay-motion-video-path is required")
    fps = float(_preparse_option_value("--replay-motion-fps") or "20")
    every_n = max(int(_preparse_option_value("--replay-motion-every-n") or "1"), 1)
    frames_dir_raw = _preparse_option_value("--replay-motion-frames-dir")
    trace_path = Path(trace_path_raw).expanduser()
    video_path = Path(video_path_raw).expanduser()
    frames_dir = Path(frames_dir_raw).expanduser() if frames_dir_raw else video_path.with_suffix("").parent / f"{video_path.with_suffix('').name}_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    video_path.parent.mkdir(parents=True, exist_ok=True)

    _remove_replay_args_from_argv()
    args = parse_args()
    args.auto_execute = True
    args.sim_motion_mode = "teleport"
    args.record_sim_motion_video = False
    args.sim_motion_save_step_frames = False

    bridge_mod = direct.targeted.base.load_module_from_path("jiaobang_fp_bridge_replay", args.bridge_script_path)
    env = None
    try:
        steps = _load_motion_trace(trace_path)
        if not steps:
            print(f"[replay] no motion steps found in {trace_path}")
            return 1
        if getattr(args, "object_name", None) is None:
            cycle_names = _split_names(getattr(args, "cycle_object_names", None))
            if cycle_names:
                args.object_name = cycle_names[0]
        if getattr(args, "object_name", None) is not None:
            direct.targeted.base.apply_object_spec_defaults(args)
        env = _create_replay_env(args, bridge_mod)
        demo_view = types.SimpleNamespace(env=env)
        saved_paths: list[Path] = []
        for idx, item in enumerate(steps, start=1):
            q = np.asarray(item["q"], dtype=np.float32).reshape(-1)[:7]
            gripper = float(item.get("gripper", -1.0))
            _set_replay_robot_qpos(env, q)
            action = _make_replay_action(env, q, gripper)
            with direct.targeted.base._TorchLinalgNormNumpyCompatibleContext():
                env.step(action)
            if getattr(args, "render_mode", None) == "human":
                try:
                    env.render()
                except Exception:
                    pass
            if (idx - 1) % every_n != 0:
                continue
            image = _capture_replay_frame(demo_view, args)
            frame = _normalize_replay_frame(image)
            if frame is None:
                continue
            frame_path = frames_dir / f"step_{len(saved_paths) + 1:06d}.png"
            Image.fromarray(frame).save(frame_path)
            saved_paths.append(frame_path)
        if not saved_paths:
            print(f"[replay] no frames captured from {trace_path}")
            return 1
        with imageio.get_writer(str(video_path), fps=max(fps, 1.0), codec="libx264", quality=8, macro_block_size=8) as writer:
            for frame_path in saved_paths:
                writer.append_data(imageio.imread(frame_path))
        print(f"[replay] saved {len(saved_paths)} frame(s): {video_path}")
        print(f"[replay] frame images: {frames_dir}")
        return 0
    finally:
        if env is not None:
            direct.targeted.base.close_env_quietly(env)


def _hide_goal_preview_active_object(env) -> None:
    candidates = [
        getattr(env.unwrapped, "obj", None),
        getattr(env.unwrapped, "object", None),
        getattr(env.unwrapped, "target_object", None),
    ]
    T = np.eye(4, dtype=np.float32)
    T[:3, 3] = np.asarray([2.5, 2.5, -1.0], dtype=np.float32)
    for actor in candidates:
        if actor is None:
            continue
        try:
            _jimu_set_actor_pose(actor, T)
            direct._single_scene_zero_actor_velocity(actor)
        except Exception:
            continue


def _jimu_preview_args_for_spec(args: argparse.Namespace, spec_name: str) -> argparse.Namespace | None:
    spec = object_specs.get_object_spec(spec_name)
    if spec is None:
        return None
    preview_args = copy.copy(args)
    mesh_scale, sim_scale = object_specs.resolve_object_spec_scales(spec)
    preview_args.object_name = spec.name
    preview_args.mesh_file = str(Path(spec.mesh_file).expanduser())
    preview_args.mesh_scale = float(mesh_scale)
    preview_args.sim_asset_file = str(Path(spec.sim_asset_file or spec.mesh_file).expanduser())
    preview_args.sim_asset_scale = float(sim_scale)
    return preview_args


def _jimu_spawn_preview_actor(env, args: argparse.Namespace, actor_name: str, T_world_obj: np.ndarray):
    asset_file = str(Path(str(getattr(args, "sim_asset_file", None) or getattr(args, "mesh_file", ""))).expanduser())
    asset_scale = float(getattr(args, "sim_asset_scale", None) or getattr(args, "mesh_scale", 1.0) or 1.0)
    actor = direct.targeted.base.build_visual_obstacle_actor(
        env,
        asset_file,
        asset_scale,
        actor_name,
        box_size=None,
        body_type="kinematic",
    )
    _jimu_set_actor_pose(actor, T_world_obj)
    direct._single_scene_zero_actor_velocity(actor)
    actors = list(getattr(env.unwrapped, "_jimu_source_slot_preview_actors", []) or [])
    actors.append(actor)
    env.unwrapped._jimu_source_slot_preview_actors = actors
    return actor


def _jimu_spawn_source_slot_preview_visuals(env, args: argparse.Namespace) -> None:
    if bool(getattr(env.unwrapped, "_jimu_source_slot_preview_spawned", False)):
        return
    square_args = _jimu_preview_args_for_spec(args, "red_bricks_cube")
    triangle_args = _jimu_preview_args_for_spec(args, "red_triangle_front")
    spawned: list[str] = []
    if square_args is not None:
        T_square = _jimu_refill_pose_from_args(square_args)
        if T_square is not None:
            _jimu_spawn_preview_actor(env, square_args, "jimu_source_preview_square_01", T_square)
            spawned.append(f"square@{np.round(T_square[:3, 3], 4).tolist()}")
    if triangle_args is not None:
        triangle_xy = getattr(triangle_args, "jimu_triangle_refill_slot_xy", None)
        if triangle_xy is None:
            square_xy = getattr(triangle_args, "jimu_refill_slot_xy", [0.0, -0.15])
            triangle_args.jimu_triangle_refill_slot_xy = [float(square_xy[0]) + 0.10, float(square_xy[1])]
        T_triangle = _jimu_refill_pose_from_args(triangle_args)
        if T_triangle is not None:
            _jimu_spawn_preview_actor(env, triangle_args, "jimu_source_preview_triangle_01", T_triangle)
            spawned.append(f"triangle@{np.round(T_triangle[:3, 3], 4).tolist()}")
    env.unwrapped._jimu_source_slot_preview_spawned = True
    print(f"[jimu-source-preview] spawned source slot preview actors: {spawned}")


def _save_goal_preview_render(env, args: argparse.Namespace) -> None:
    path = getattr(args, "save_final_render_path", None)
    if path is None:
        return
    try:
        image = _rgb_from_render_value(env.render())
        if image is None:
            return
        frame = _normalize_replay_frame(image)
        if frame is None:
            return
        out_path = Path(path).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frame).save(out_path)
        print(f"[goal-preview] saved final render: {out_path}")
    except Exception as exc:
        print(f"[goal-preview] warning: failed to save final render: {type(exc).__name__}: {exc}")


def goal_preview_only_main(args: argparse.Namespace) -> int:
    bridge_mod = direct.targeted.base.load_module_from_path("jiaobang_fp_bridge_goal_preview", args.bridge_script_path)
    args.object_name = JIMU_FLOOR_ROLE
    floor_spec = object_specs.get_object_spec(JIMU_FLOOR_ROLE)
    if floor_spec is not None:
        args.mesh_file = str(Path(floor_spec.mesh_file).expanduser())
        args.mesh_scale = float(floor_spec.mesh_scale)
        args.sim_asset_file = str(Path(floor_spec.sim_asset_file or floor_spec.mesh_file).expanduser())
        args.sim_asset_scale = float(floor_spec.sim_asset_scale or floor_spec.mesh_scale)
    direct.targeted.base.apply_object_spec_defaults(args)
    env = None
    try:
        env = _create_replay_env(args, bridge_mod)
        try:
            direct.targeted.base.hide_env_goal_visual(env)
        except Exception:
            pass
        _hide_goal_preview_active_object(env)
        T_world_floor = _jimu_floor_pose_from_fixed_scene_file(args)
        env.unwrapped._jimu_goal_preview_actors = _jimu_spawn_goal_preview_visuals_for_floor_pose(env, args, T_world_floor)
        if bool(getattr(args, "jimu_show_source_slot_preview", False)):
            _jimu_spawn_source_slot_preview_visuals(env, args)
        seconds = float(getattr(args, "goal_preview_seconds", 30.0))
        if str(getattr(args, "render_mode", "")).lower() == "human":
            try:
                env.render()
            except Exception:
                pass
            if seconds < 0.0:
                input("[goal-preview] Press Enter to close the human preview window...")
            else:
                deadline = time.time() + max(seconds, 0.0)
                while time.time() < deadline:
                    try:
                        env.render()
                    except Exception:
                        pass
                    time.sleep(0.05)
        _save_goal_preview_render(env, args)
        return 0
    finally:
        if env is not None:
            direct.targeted.base.close_env_quietly(env)


def main():
    global _ORIGINAL_TARGETED_BUILD_PLACE_PLAN_VARIANTS
    global _ORIGINAL_BUILD_DIRECT_GRASP_CANDIDATES
    global _ORIGINAL_FAST_CHAIN_RANK_PAIRED_RELATION_CANDIDATES
    global _ORIGINAL_FAST_CHAIN_RELATION_MATCH_KEY
    global _ORIGINAL_EVALUATE_CUROBO_POSE_CANDIDATES_MULTI_START
    global _ORIGINAL_COPY_LAST_CANDIDATE_COUNTS_TO_PROFILE
    global _ORIGINAL_PROFILE_PLAN_TO_JOINT_STATE
    global _ORIGINAL_PROFILE_PLAN_GOALSET_TO_POSES
    global _ORIGINAL_PROFILE_PLAN_BATCH_START_GOAL_PAIRS
    global _ORIGINAL_ATTACH_TRANSPORT_PAYLOAD_TO_CUROBO
    global _ORIGINAL_PROFILE_STAGE
    global _ORIGINAL_EXECUTE_POSE_PATH_STAGE
    global _ORIGINAL_REALMAN_SET_GRIPPER
    global _ORIGINAL_SYNC_DEMO_GRIPPER_STATE
    global _ORIGINAL_SELECT_RANDOM_CYCLE_TARGET
    global _ORIGINAL_DERIVE_CYCLE_OBSTACLE_NAMES
    global _ORIGINAL_SINGLE_SCENE_ACTIVATE_OBJECT
    global _ORIGINAL_CACHE_SUCCESSFULLY_PLACED_OBJECT_WORLD_POSE
    global _ORIGINAL_RECORD_PLACED_POSE_PREDICTION_ERROR
    global _ORIGINAL_SETTLE_RELEASED_ACTIVE_OBJECT_FOR_SCENE_CACHE
    global _JIMU_LAST_SCENE_CAPTURE_CACHE
    install_jimu_runtime_config()
    original_capture = direct.targeted.base.capture_or_reuse_foundationpose_scene
    original_relocalize = direct._relocalize_active_target_after_empty_grasp
    original_run_episode = direct.run_targeted_place_episode_curobo_direct
    original_parse_args = direct.parse_args
    original_build_place_variants = direct.targeted.build_targeted_place_plan_variants
    original_build_direct_grasp_candidates = direct._build_direct_grasp_candidates
    original_rank_paired = direct._fast_chain_rank_paired_relation_candidates
    original_relation_match_key = direct._fast_chain_relation_match_key
    original_evaluate_multi_start = direct._evaluate_curobo_pose_candidates_multi_start
    original_copy_candidate_counts = direct._copy_last_candidate_counts_to_profile
    original_profile_plan_joint = direct._profile_plan_to_joint_state
    original_profile_plan_goalset = direct._profile_plan_goalset_to_poses
    original_profile_plan_batch_pairs = direct._profile_plan_batch_start_goal_pairs
    original_attach_transport_payload = direct._attach_transport_payload_to_curobo
    original_profile_stage = direct._profile_stage
    original_execute_pose_path_stage = direct.targeted.base.execute_pose_path_stage
    original_realman_set_gripper = direct.targeted.base.RealmanJointExecutor.set_gripper
    original_sync_demo_gripper_state = direct.targeted.base.sync_demo_gripper_state
    original_select_random_cycle_target = direct.targeted._select_random_cycle_target
    original_derive_cycle_obstacle_names = direct.targeted._derive_cycle_obstacle_names
    original_single_scene_activate_object = direct._single_scene_activate_object
    original_cache_successfully_placed_object_world_pose = direct.targeted.base.cache_successfully_placed_object_world_pose
    original_record_placed_pose_prediction_error = direct._record_placed_pose_prediction_error
    original_settle_released_active_object_for_scene_cache = direct.targeted.base.settle_released_active_object_for_scene_cache
    original_pre_release_visual_snap = getattr(direct.targeted.base, "jimu_pre_release_visual_snap_if_valid", None)
    original_validate_held_piece_geometry_path = getattr(direct.targeted.base, "validate_jimu_held_piece_geometry_path", None)
    original_scripted_sim_pre_cycle = getattr(direct, "scripted_sim_pre_cycle", None)
    original_scripted_sim_failure_fallback = getattr(direct, "scripted_sim_failure_fallback", None)
    _ORIGINAL_TARGETED_BUILD_PLACE_PLAN_VARIANTS = original_build_place_variants
    _ORIGINAL_BUILD_DIRECT_GRASP_CANDIDATES = original_build_direct_grasp_candidates
    _ORIGINAL_FAST_CHAIN_RANK_PAIRED_RELATION_CANDIDATES = original_rank_paired
    _ORIGINAL_FAST_CHAIN_RELATION_MATCH_KEY = original_relation_match_key
    _ORIGINAL_EVALUATE_CUROBO_POSE_CANDIDATES_MULTI_START = original_evaluate_multi_start
    _ORIGINAL_COPY_LAST_CANDIDATE_COUNTS_TO_PROFILE = original_copy_candidate_counts
    _ORIGINAL_PROFILE_PLAN_TO_JOINT_STATE = original_profile_plan_joint
    _ORIGINAL_PROFILE_PLAN_GOALSET_TO_POSES = original_profile_plan_goalset
    _ORIGINAL_PROFILE_PLAN_BATCH_START_GOAL_PAIRS = original_profile_plan_batch_pairs
    _ORIGINAL_ATTACH_TRANSPORT_PAYLOAD_TO_CUROBO = original_attach_transport_payload
    _ORIGINAL_PROFILE_STAGE = original_profile_stage
    _ORIGINAL_EXECUTE_POSE_PATH_STAGE = original_execute_pose_path_stage
    _ORIGINAL_REALMAN_SET_GRIPPER = original_realman_set_gripper
    _ORIGINAL_SYNC_DEMO_GRIPPER_STATE = original_sync_demo_gripper_state
    _ORIGINAL_SELECT_RANDOM_CYCLE_TARGET = original_select_random_cycle_target
    _ORIGINAL_DERIVE_CYCLE_OBSTACLE_NAMES = original_derive_cycle_obstacle_names
    _ORIGINAL_SINGLE_SCENE_ACTIVATE_OBJECT = original_single_scene_activate_object
    _ORIGINAL_CACHE_SUCCESSFULLY_PLACED_OBJECT_WORLD_POSE = original_cache_successfully_placed_object_world_pose
    _ORIGINAL_RECORD_PLACED_POSE_PREDICTION_ERROR = original_record_placed_pose_prediction_error
    _ORIGINAL_SETTLE_RELEASED_ACTIVE_OBJECT_FOR_SCENE_CACHE = original_settle_released_active_object_for_scene_cache
    try:
        direct.targeted.base.capture_or_reuse_foundationpose_scene = capture_or_reuse_jimu_sam6d_scene
        direct._relocalize_active_target_after_empty_grasp = relocalize_active_target_after_empty_grasp_jimu
        direct.run_targeted_place_episode_curobo_direct = direct_sam6d._wrap_run_targeted_place_episode_for_sam6d_prefetch_fail_fast(
            original_run_episode
        )
        direct.parse_args = parse_args
        direct.targeted.build_targeted_place_plan_variants = build_targeted_place_plan_variants_jimu
        direct._build_direct_grasp_candidates = build_direct_grasp_candidates_jimu_grid16
        direct._fast_chain_rank_paired_relation_candidates = fast_chain_rank_paired_relation_candidates_jimu
        direct._fast_chain_relation_match_key = fast_chain_relation_match_key_jimu
        direct._evaluate_curobo_pose_candidates_multi_start = evaluate_curobo_pose_candidates_multi_start_jimu
        direct._copy_last_candidate_counts_to_profile = copy_last_candidate_counts_to_profile_jimu
        direct._profile_plan_to_joint_state = profile_plan_to_joint_state_jimu
        direct._profile_plan_goalset_to_poses = profile_plan_goalset_to_poses_jimu
        direct._profile_plan_batch_start_goal_pairs = profile_plan_batch_start_goal_pairs_jimu
        direct._attach_transport_payload_to_curobo = attach_transport_payload_to_curobo_jimu
        direct._profile_stage = profile_stage_jimu
        direct.targeted.base.execute_pose_path_stage = execute_pose_path_stage_jimu
        direct.targeted.base.RealmanJointExecutor.set_gripper = realman_set_gripper_jimu
        direct.targeted.base.sync_demo_gripper_state = sync_demo_gripper_state_jimu
        direct.targeted._select_random_cycle_target = select_random_cycle_target_jimu_layered
        direct.targeted._derive_cycle_obstacle_names = derive_cycle_obstacle_names_jimu_source_stack
        direct._single_scene_activate_object = single_scene_activate_object_jimu_source_stack
        direct.targeted.base.cache_successfully_placed_object_world_pose = cache_successfully_placed_object_world_pose_jimu_source_stack
        direct._record_placed_pose_prediction_error = record_placed_pose_prediction_error_jimu_source_stack
        direct.targeted.base.settle_released_active_object_for_scene_cache = settle_released_active_object_for_scene_cache_jimu
        direct.targeted.base.jimu_pre_release_visual_snap_if_valid = jimu_pre_release_visual_snap_if_valid
        direct.targeted.base.validate_jimu_held_piece_geometry_path = validate_jimu_held_piece_geometry_path
        direct.scripted_sim_pre_cycle = run_jimu_scripted_sim_pre_cycle
        direct.scripted_sim_failure_fallback = run_jimu_scripted_sim_fallback
        if _preparse_has_option("--goal-preview-only"):
            preview_args = parse_args()
            raise SystemExit(goal_preview_only_main(preview_args))
        code = direct.main()
        if isinstance(code, int) and code != 0:
            raise SystemExit(code)
    finally:
        direct.targeted.base.capture_or_reuse_foundationpose_scene = original_capture
        direct._relocalize_active_target_after_empty_grasp = original_relocalize
        direct.run_targeted_place_episode_curobo_direct = original_run_episode
        direct.parse_args = original_parse_args
        direct.targeted.build_targeted_place_plan_variants = original_build_place_variants
        direct._build_direct_grasp_candidates = original_build_direct_grasp_candidates
        direct._fast_chain_rank_paired_relation_candidates = original_rank_paired
        direct._fast_chain_relation_match_key = original_relation_match_key
        direct._evaluate_curobo_pose_candidates_multi_start = original_evaluate_multi_start
        direct._copy_last_candidate_counts_to_profile = original_copy_candidate_counts
        direct._profile_plan_to_joint_state = original_profile_plan_joint
        direct._profile_plan_goalset_to_poses = original_profile_plan_goalset
        direct._profile_plan_batch_start_goal_pairs = original_profile_plan_batch_pairs
        direct._attach_transport_payload_to_curobo = original_attach_transport_payload
        direct._profile_stage = original_profile_stage
        direct.targeted.base.execute_pose_path_stage = original_execute_pose_path_stage
        direct.targeted.base.RealmanJointExecutor.set_gripper = original_realman_set_gripper
        direct.targeted.base.sync_demo_gripper_state = original_sync_demo_gripper_state
        direct.targeted._select_random_cycle_target = original_select_random_cycle_target
        direct.targeted._derive_cycle_obstacle_names = original_derive_cycle_obstacle_names
        direct._single_scene_activate_object = original_single_scene_activate_object
        direct.targeted.base.cache_successfully_placed_object_world_pose = original_cache_successfully_placed_object_world_pose
        direct._record_placed_pose_prediction_error = original_record_placed_pose_prediction_error
        direct.targeted.base.settle_released_active_object_for_scene_cache = original_settle_released_active_object_for_scene_cache
        if original_pre_release_visual_snap is None:
            try:
                delattr(direct.targeted.base, "jimu_pre_release_visual_snap_if_valid")
            except Exception:
                pass
        else:
            direct.targeted.base.jimu_pre_release_visual_snap_if_valid = original_pre_release_visual_snap
        if original_validate_held_piece_geometry_path is None:
            try:
                delattr(direct.targeted.base, "validate_jimu_held_piece_geometry_path")
            except Exception:
                pass
        else:
            direct.targeted.base.validate_jimu_held_piece_geometry_path = original_validate_held_piece_geometry_path
        if original_scripted_sim_pre_cycle is None:
            try:
                delattr(direct, "scripted_sim_pre_cycle")
            except AttributeError:
                pass
        else:
            direct.scripted_sim_pre_cycle = original_scripted_sim_pre_cycle
        if original_scripted_sim_failure_fallback is None:
            try:
                delattr(direct, "scripted_sim_failure_fallback")
            except AttributeError:
                pass
        else:
            direct.scripted_sim_failure_fallback = original_scripted_sim_failure_fallback
        _ORIGINAL_TARGETED_BUILD_PLACE_PLAN_VARIANTS = None
        _ORIGINAL_BUILD_DIRECT_GRASP_CANDIDATES = None
        _ORIGINAL_FAST_CHAIN_RANK_PAIRED_RELATION_CANDIDATES = None
        _ORIGINAL_FAST_CHAIN_RELATION_MATCH_KEY = None
        _ORIGINAL_EVALUATE_CUROBO_POSE_CANDIDATES_MULTI_START = None
        _ORIGINAL_COPY_LAST_CANDIDATE_COUNTS_TO_PROFILE = None
        _ORIGINAL_PROFILE_PLAN_TO_JOINT_STATE = None
        _ORIGINAL_PROFILE_PLAN_GOALSET_TO_POSES = None
        _ORIGINAL_PROFILE_PLAN_BATCH_START_GOAL_PAIRS = None
        _ORIGINAL_ATTACH_TRANSPORT_PAYLOAD_TO_CUROBO = None
        _ORIGINAL_PROFILE_STAGE = None
        _ORIGINAL_EXECUTE_POSE_PATH_STAGE = None
        _ORIGINAL_REALMAN_SET_GRIPPER = None
        _ORIGINAL_SYNC_DEMO_GRIPPER_STATE = None
        _ORIGINAL_SELECT_RANDOM_CYCLE_TARGET = None
        _ORIGINAL_DERIVE_CYCLE_OBSTACLE_NAMES = None
        _ORIGINAL_SINGLE_SCENE_ACTIVATE_OBJECT = None
        _ORIGINAL_CACHE_SUCCESSFULLY_PLACED_OBJECT_WORLD_POSE = None
        _ORIGINAL_RECORD_PLACED_POSE_PREDICTION_ERROR = None
        _ORIGINAL_SETTLE_RELEASED_ACTIVE_OBJECT_FOR_SCENE_CACHE = None
        _JIMU_LAST_SCENE_CAPTURE_CACHE = None


if __name__ == "__main__":
    if _preparse_has_option("--replay-motion-trace"):
        raise SystemExit(replay_motion_trace_main())
    main()
