from __future__ import annotations

import argparse
import contextlib
import os
import time

import gymnasium as gym
import mani_skill.envs  # noqa: F401
import numpy as np
from sapien.utils.viewer.path_window import PathWindow
from sapien.utils.viewer.transform_window import TransformWindow

from motion_runtime import patch_maniskill_compute_angle_between_device_mismatch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", default="Two_finger_PickJiaobang-v1")
    parser.add_argument("--robot-uids", default="RM75")
    parser.add_argument("--control-mode", default="pd_joint_pos")
    parser.add_argument("--render-backend", default="cpu")
    parser.add_argument("--max-episode-steps", type=int, default=100000)
    parser.add_argument("--hz", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--quiet-step-stdout", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def disable_pinocchio_dependent_viewer_plugins(viewer) -> None:
    plugins = list(getattr(viewer, "plugins", []) or [])
    filtered = [plugin for plugin in plugins if not isinstance(plugin, (PathWindow, TransformWindow))]
    if len(filtered) != len(plugins):
        viewer.plugins = filtered
        try:
            viewer.selected_entity = None
        except Exception:
            pass
        print("[rm75-human] disabled SAPIEN Path/Transform viewer plugins because pinocchio is unavailable")


def main() -> int:
    args = parse_args()
    patch_maniskill_compute_angle_between_device_mismatch()
    env = gym.make(
        args.env_id,
        robot_uids=args.robot_uids,
        obs_mode="none",
        control_mode=args.control_mode,
        render_mode="human",
        render_backend=args.render_backend,
        max_episode_steps=args.max_episode_steps,
    )
    try:
        env.reset(seed=args.seed)
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        dt = 1.0 / max(float(args.hz), 1.0)
        step_idx = 0
        print(
            f"[rm75-human] opened {args.env_id} robot={args.robot_uids} "
            f"render_backend={args.render_backend} seed={args.seed}"
        )
        print("[rm75-human] stepping continuously; close the window or press Ctrl+C in this console to stop")
        viewer = env.render()
        disable_pinocchio_dependent_viewer_plugins(viewer)
        stdout_sink = open(os.devnull, "w", encoding="utf-8") if args.quiet_step_stdout else None
        while True:
            if stdout_sink is None:
                env.step(action)
                env.render()
            else:
                with contextlib.redirect_stdout(stdout_sink):
                    env.step(action)
                    env.render()
            step_idx += 1
            if step_idx % 300 == 0:
                print(f"[rm75-human] stepped {step_idx} frames")
            time.sleep(dt)
    except KeyboardInterrupt:
        print("[rm75-human] stopped by KeyboardInterrupt")
        return 0
    finally:
        try:
            env.close()
        except Exception:
            pass
        try:
            if "stdout_sink" in locals() and stdout_sink is not None:
                stdout_sink.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
