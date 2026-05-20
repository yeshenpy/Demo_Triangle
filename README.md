# Beta Demo Fast v0.1

This repository captures the `v0.1` Jimu wall-building snapshot that was validated locally on May 20, 2026 for the stable one-layer `2-floor` and `3-floor` room layouts.

The published code is based on the runtime snapshot used by the clean `r04-r06` validation runs, not the later `4-floor/5-floor` experimental working directory.

## Included in v0.1

- Stable runtime snapshot for:
  - `layer1_two_room_row`
  - `layer1_three_room_row`
- Core CuRobo / ManiSkill task code
- Runtime config files:
  - `RM75-B.curobo_with_tcp.urdf`
  - `rm75.yml`
  - `camera_extrinsic_opencv.npy`
  - `jimu_9objects_default_sam6d.json`
- Jimu tile asset:
  - `red_jimu_tile_74x74x6p5.glb`
  - `red_jimu_tile_74x74x6p5.glb.coacd.ply`

## External dependencies

This repo still expects your local CuRobo snapshot and portable ManiSkill asset tree.

Defaults:

- `CUROBO_ROOT`
  - `C:/Users/Administrator/Documents/New project/Beta_demo_v1_1/repro/curobo_snapshot`
- `JIMU_PORTABLE_REPRO_DIR`
  - `D:/Lite/jimu_four_wall_portable_full_bundle_20260517_232909/Beta_demo-codex-v0.9/jimu_portable_repro`

Optional overrides:

```powershell
$env:CUROBO_ROOT="C:\\path\\to\\curobo_snapshot"
$env:JIMU_PORTABLE_REPRO_DIR="D:\\path\\to\\jimu_portable_repro"
$env:JIMU_PYTHON="D:\\MiniConda\\envs\\sim2real-curobo\\python.exe"
```

## Main entrypoints

- `run_four_wall.py`
  - Main launcher for a single structure run
- `run_jimu_timing_experiments.py`
  - Repeat timing runs and store logs under `runs/logs/`
- `analyze_jimu_timing.py`
  - Summarize timing logs

## Example commands

Two-floor no-render timing run:

```powershell
python .\run_jimu_timing_experiments.py --variant success_priority_cache --structures two_floor --repeats 3 --start-repeat 4
```

Three-floor no-render timing run:

```powershell
python .\run_jimu_timing_experiments.py --variant success_priority_cache --structures three_floor --repeats 3 --start-repeat 4
```

Single interactive playback:

```powershell
python .\run_four_wall.py --run-name layer1_two_room_row_human --structure-preset layer1_two_room_row --render-mode human --sim-motion-mode playback --show-goal-preview --goal-preview-alpha 0.2
```

Validation summary for the published snapshot is in `docs/v0.1_validation.md`.
