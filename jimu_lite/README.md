# Jimu Lite

`jimu_lite` is the minimal maintenance entrypoint for the validated Jimu fast-standard workflow. It keeps the large stable runtime files unchanged and wraps them with a small CLI for the two validated first-layer structures plus the triangle second-layer demo preset.

Current tag: `v0.3_lite`.

Supported presets:

- `layer1_two_room_row`: 2 floor cells, 1 shared wall, 6 exterior walls, 7 picked wall pieces.
- `layer1_three_room_row`: 3 floor cells, 2 shared walls, 8 exterior walls, 10 picked wall pieces.
- `single_room_triangle_roof`: 1 floor cell, 4 first-layer square walls, 4 second-layer red triangle panels, 8 picked pieces.

The lite entrypoint preserves the validated behavior:

- Pick each real wall piece from the rear refill/source slot.
- Pre-place room floors and build walls only.
- Place shared walls top-down.
- Place exterior walls with horizontal side-push final contact.
- Keep the transparent white goal preview visible and hide each completed goal after success.
- Snap a released piece only after it is already within `5mm / 5deg`.
- Keep CuRobo collision planning and final penetration checks enabled.
- Disable scripted simulation fallback and direct set-pose success.
- Do not add settle or hold steps.

For `single_room_triangle_roof`, square-wall behavior remains unchanged for the first layer. The second layer uses the bundled `red_triangle_74x135x6p5.glb` asset, exposes four far inventory triangle visuals, and keeps one active graspable triangle at the normal rear source slot.

## Environment

Default Python:

```powershell
D:\MiniConda\envs\sim2real-curobo\python.exe
```

You can override it with either:

```powershell
$env:JIMU_PYTHON="D:\MiniConda\envs\sim2real-curobo\python.exe"
```

or:

```powershell
--python D:\MiniConda\envs\sim2real-curobo\python.exe
```

## Run 2-Floor

```powershell
D:\MiniConda\envs\sim2real-curobo\python.exe .\jimu_lite\run.py `
  --preset layer1_two_room_row `
  --render-mode none
```

The default profile is `stable`. For the current fast path, use `grid32_batch` for normal offsets and `grid64_batch` for wider `+/-5cm` robustness:

```powershell
D:\MiniConda\envs\sim2real-curobo\python.exe .\jimu_lite\run.py `
  --preset layer1_two_room_row `
  --profile grid32_batch `
  --render-mode none
```

```powershell
D:\MiniConda\envs\sim2real-curobo\python.exe .\jimu_lite\run.py `
  --preset layer1_two_room_row `
  --profile grid64_batch `
  --y-offset 0.05 `
  --render-mode none
```

## Run 3-Floor

```powershell
D:\MiniConda\envs\sim2real-curobo\python.exe .\jimu_lite\run.py `
  --preset layer1_three_room_row `
  --render-mode none
```

Fast Grid32/CuRobo batch profile:

```powershell
D:\MiniConda\envs\sim2real-curobo\python.exe .\jimu_lite\run.py `
  --preset layer1_three_room_row `
  --profile grid32_batch `
  --render-mode none
```

Robust Grid64/CuRobo batch profile for wider offsets:

```powershell
D:\MiniConda\envs\sim2real-curobo\python.exe .\jimu_lite\run.py `
  --preset layer1_three_room_row `
  --profile grid64_batch `
  --y-offset 0.05 `
  --render-mode none
```

## Run Triangle Roof

```powershell
D:\MiniConda\envs\sim2real-curobo\python.exe .\jimu_lite\run.py `
  --preset single_room_triangle_roof `
  --profile grid64_batch `
  --render-mode none
```

Dry-run the wrapper expansion without launching the runtime:

```powershell
D:\MiniConda\envs\sim2real-curobo\python.exe .\jimu_lite\run.py `
  --preset single_room_triangle_roof `
  --profile grid64_batch `
  --render-mode none `
  --dry-run
```

The dry-run command should include `--structure-preset four_wall`, `--jimu-build-layers two`, `--jimu-second-layer-triangle-profile`, and `--jimu-refill-inventory-count 4`.

## Y Offset Tests

Only the target floor Y coordinate is changed. The rear refill/source slot remains fixed.

```powershell
D:\MiniConda\envs\sim2real-curobo\python.exe .\jimu_lite\run.py `
  --preset layer1_three_room_row `
  --y-offset 0.03 `
  --render-mode none
```

## Video

This records video from simulation step frames via `env.render()` / RGB frames, not desktop screen recording.

```powershell
D:\MiniConda\envs\sim2real-curobo\python.exe .\jimu_lite\run.py `
  --preset layer1_two_room_row `
  --record-video `
  --video-path C:\codex_media\jimu\lite_two_floor.mp4
```

If `--video-path` is omitted, the video is written to `C:\codex_media\jimu\<run_name>.mp4`.

## Current Validation Baseline

The stable v0.1 baseline remains available:

| Structure | y offset | Success | Release checks | Final penetration | No-video elapsed |
| --- | ---: | ---: | ---: | ---: | ---: |
| `layer1_two_room_row` | `-0.030` | `7/7` | `7 OK / 0 FAIL` | `0` | `129.95s` |
| `layer1_two_room_row` | `0.000` | `7/7` | `7 OK / 0 FAIL` | `0` | `117.85s` |
| `layer1_two_room_row` | `0.030` | `7/7` | `7 OK / 0 FAIL` | `0` | `124.18s` |
| `layer1_three_room_row` | `-0.030` | `10/10` | `10 OK / 0 FAIL` | `0` | `190.7s` |
| `layer1_three_room_row` | `0.000` | `10/10` | `10 OK / 0 FAIL` | `0` | `183.31s` |
| `layer1_three_room_row` | `0.030` | `10/10` | `10 OK / 0 FAIL` | `0` | `180.96s` |

`jimu_lite` is intentionally a stable wrapper first. It does not claim support for 4-floor, 5-floor, multi-layer, or a fully standalone portable package yet.

## Profiles

| Profile | Purpose | Core flags |
| --- | --- | --- |
| `stable` | Conservative v0.1 default path | `--jimu-fast-standard-profile` |
| `grid16_batch` | Faster experimental path using Grid16 relation screening and CuRobo batch-fast planning | `--jimu-curobo-batch-fast-profile` |
| `grid32_batch` | Current fast profile for normal `+/-3cm` offsets | `--jimu-curobo-batch-fast-profile --jimu-grid-relation-count 32` |
| `grid64_batch` | Robust profile for wider Y offsets with Grid64 candidate screening, short side-push pre-place distances, and sequential first complete-chain validation | `--jimu-curobo-batch-fast-profile --jimu-grid-relation-count 64` |

Latest `v0.3_lite` no-video Y-offset validation on May 22, 2026:

| Profile | Structure | Tested y offsets | Success | Final penetration | No-video elapsed range |
| --- | --- | --- | ---: | ---: | ---: |
| `grid64_batch` | `layer1_two_room_row` | `-5,-4,-3,-2,-1,+1,+2,+3,+4,+5cm` | `10/10` | `0` | `85.29-168.48s` |
| `grid64_batch` | `layer1_three_room_row` | `-5,-4,-3,-2,-1,+1,+2,+3,+4,+5cm` | `10/10` | `0` | `111.62-224.03s` |

The `3-floor y=+4cm` hard case was rechecked with the published Grid64 multi-distance side-push path and completed `10/10` with penetration `0` in `128.26s`. The same Grid64 route keeps release checks at `5mm / 5deg`, disables scripted fallback and direct set-pose success, samples exterior side-push pre-place offsets at `15/20/25/30/40/50mm`, and validates IK-ranked transport/final-contact candidates in order until the first complete chain succeeds.
