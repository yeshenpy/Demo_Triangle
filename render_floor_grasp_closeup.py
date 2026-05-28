from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


@dataclass(frozen=True)
class GraspView:
    name: str
    pad_gap_mm: float
    pad_mid_x_mm: float
    pad_mid_y_mm: float
    pad_mid_z_mm: float
    close_fraction: float
    linkage_depth_mm: float
    status: str


TILE_X_MM = 74.0
TILE_Y_MM = 6.5
TILE_Z_MM = 74.0
PAD_WIDTH_MM = 8.0
PAD_DEPTH_MM = 6.0
PAD_HEIGHT_MM = 22.0
FINGER_DEPTH_MM = 36.0
PALM_DEPTH_MM = 8.0
ROD_Z_OFFSET_MM = 12.0


def _box_faces(center: np.ndarray, size: np.ndarray) -> list[list[tuple[float, float, float]]]:
    cx, cy, cz = center
    sx, sy, sz = size * 0.5
    vertices = np.array(
        [
            [cx - sx, cy - sy, cz - sz],
            [cx + sx, cy - sy, cz - sz],
            [cx + sx, cy + sy, cz - sz],
            [cx - sx, cy + sy, cz - sz],
            [cx - sx, cy - sy, cz + sz],
            [cx + sx, cy - sy, cz + sz],
            [cx + sx, cy + sy, cz + sz],
            [cx - sx, cy + sy, cz + sz],
        ],
        dtype=float,
    )
    return [
        [tuple(vertices[i]) for i in face]
        for face in (
            (0, 1, 2, 3),
            (4, 5, 6, 7),
            (0, 1, 5, 4),
            (1, 2, 6, 5),
            (2, 3, 7, 6),
            (3, 0, 4, 7),
        )
    ]


def _draw_box(
    ax,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    *,
    color: str,
    alpha: float,
    edge: str = "#1f2937",
    linewidth: float = 0.6,
) -> None:
    faces = _box_faces(np.asarray(center, dtype=float), np.asarray(size, dtype=float))
    collection = Poly3DCollection(
        faces,
        facecolors=color,
        edgecolors=edge,
        linewidths=linewidth,
        alpha=alpha,
    )
    ax.add_collection3d(collection)


def _draw_line(ax, p0, p1, *, color: str = "#111827", linewidth: float = 1.4) -> None:
    xs = [p0[0], p1[0]]
    ys = [p0[1], p1[1]]
    zs = [p0[2], p1[2]]
    ax.plot(xs, ys, zs, color=color, linewidth=linewidth)


def _draw_grasp(ax, view: GraspView) -> None:
    table_z = -TILE_Z_MM * 0.5
    _draw_box(
        ax,
        (0.0, 0.0, 0.0),
        (TILE_X_MM, TILE_Y_MM, TILE_Z_MM),
        color="#dc2626",
        alpha=0.52,
        edge="#7f1d1d",
        linewidth=0.9,
    )
    _draw_box(
        ax,
        (0.0, 0.0, 0.0),
        (TILE_X_MM, TILE_Y_MM, TILE_Z_MM),
        color="#ef4444",
        alpha=0.09,
        edge="#991b1b",
        linewidth=0.6,
    )
    _draw_box(
        ax,
        (0.0, 0.0, table_z - 1.0),
        (120.0, 95.0, 2.0),
        color="#d1d5db",
        alpha=0.38,
        edge="#9ca3af",
        linewidth=0.3,
    )
    _draw_box(
        ax,
        (0.0, 0.0, view.pad_mid_z_mm),
        (TILE_X_MM, TILE_Y_MM, PAD_HEIGHT_MM),
        color="#fde68a",
        alpha=0.16,
        edge="#f59e0b",
        linewidth=0.5,
    )

    for sign in (-1.0, 1.0):
        pad_inner_x = view.pad_mid_x_mm + sign * view.pad_gap_mm * 0.5
        pad_center_x = pad_inner_x + sign * PAD_WIDTH_MM * 0.5
        pad_center_y = view.pad_mid_y_mm
        pad_center_z = view.pad_mid_z_mm
        open_pad_center_y = pad_center_y - view.linkage_depth_mm
        base_x = view.pad_mid_x_mm + sign * (view.pad_gap_mm * 0.5 + 34.0)
        base_y = -62.0
        base_z = pad_center_z + ROD_Z_OFFSET_MM
        aux_base_x = view.pad_mid_x_mm + sign * (view.pad_gap_mm * 0.5 + 19.0)
        aux_base_y = -55.0
        aux_base_z = pad_center_z + ROD_Z_OFFSET_MM * 0.35
        elbow_x = pad_center_x + sign * (14.0 + 4.0 * view.close_fraction)
        elbow_y = pad_center_y - 31.0 + 9.0 * view.close_fraction
        elbow_z = pad_center_z + ROD_Z_OFFSET_MM * 0.65
        support_x = pad_center_x + sign * 2.0
        support_y = pad_center_y - 11.0
        support_z = pad_center_z + ROD_Z_OFFSET_MM * 0.18
        _draw_box(
            ax,
            (pad_center_x, pad_center_y, pad_center_z),
            (PAD_WIDTH_MM, PAD_DEPTH_MM, PAD_HEIGHT_MM),
            color="#2563eb",
            alpha=0.82,
            edge="#1e3a8a",
            linewidth=0.8,
        )
        _draw_line(ax, (base_x, base_y, base_z), (elbow_x, elbow_y, elbow_z), color="#1f2937", linewidth=5.5)
        _draw_line(ax, (elbow_x, elbow_y, elbow_z), (support_x, support_y, support_z), color="#334155", linewidth=5.0)
        _draw_line(ax, (aux_base_x, aux_base_y, aux_base_z), (support_x, support_y, support_z), color="#64748b", linewidth=4.0)
        ax.scatter(
            [base_x, aux_base_x, elbow_x, support_x],
            [base_y, aux_base_y, elbow_y, support_y],
            [base_z, aux_base_z, elbow_z, support_z],
            color="#0f172a",
            s=12,
            depthshade=True,
        )
        _draw_line(
            ax,
            (pad_center_x, open_pad_center_y, pad_center_z),
            (pad_center_x, pad_center_y, pad_center_z),
            color="#f97316",
            linewidth=2.1,
        )
        ax.quiver(
            pad_center_x,
            open_pad_center_y,
            pad_center_z,
            0.0,
            view.linkage_depth_mm,
            0.0,
            color="#f97316",
            linewidth=1.4,
            arrow_length_ratio=0.25,
        )
        _draw_line(
            ax,
            (pad_inner_x, -TILE_Y_MM * 0.5, pad_center_z - PAD_HEIGHT_MM * 0.5),
            (pad_inner_x, -TILE_Y_MM * 0.5, pad_center_z + PAD_HEIGHT_MM * 0.5),
            color="#0f172a",
            linewidth=1.2,
        )
        if sign > 0:
            palm_x = view.pad_mid_x_mm
            palm_width = view.pad_gap_mm + PAD_WIDTH_MM * 2.0
            _draw_box(
                ax,
                (palm_x, base_y - PALM_DEPTH_MM * 0.5, pad_center_z + ROD_Z_OFFSET_MM * 0.5),
                (palm_width, PALM_DEPTH_MM, PAD_HEIGHT_MM * 0.72),
                color="#334155",
                alpha=0.68,
                edge="#111827",
                linewidth=0.5,
            )

    _draw_line(ax, (-TILE_X_MM * 0.5, 0.0, 0.0), (TILE_X_MM * 0.5, 0.0, 0.0), color="#991b1b")
    _draw_line(ax, (0.0, 0.0, -TILE_Z_MM * 0.5), (0.0, 0.0, TILE_Z_MM * 0.5), color="#991b1b")
    ax.quiver(
        view.pad_mid_x_mm,
        -80.0,
        view.pad_mid_z_mm,
        0.0,
        45.0,
        0.0,
        color="#16a34a",
        linewidth=2.0,
        arrow_length_ratio=0.18,
    )
    ax.text(
        -58.0,
        42.0,
        54.0,
        f"{view.name}\n{view.status}\ngap={view.pad_gap_mm:.1f}mm  mid=({view.pad_mid_x_mm:+.1f},{view.pad_mid_y_mm:+.1f},{view.pad_mid_z_mm:+.1f})mm\nclose={view.close_fraction:.3f}  depth+={view.linkage_depth_mm:.1f}mm",
        fontsize=9,
        color="#111827",
        bbox={"facecolor": "white", "edgecolor": "#d1d5db", "alpha": 0.82, "pad": 5},
    )
    ax.text(
        -54.0,
        -10.0,
        table_z - 8.0,
        "table",
        fontsize=8,
        color="#4b5563",
    )
    ax.text(
        -22.0,
        12.0,
        -51.0,
        "tile thickness 6.5mm",
        fontsize=8,
        color="#92400e",
    )


def _setup_axis(ax, view: GraspView, azim: float) -> None:
    _draw_grasp(ax, view)
    ax.set_xlim(-70.0, 70.0)
    ax.set_ylim(-90.0, 55.0)
    ax.set_zlim(-52.0, 58.0)
    ax.set_box_aspect((140.0, 145.0, 110.0))
    ax.view_init(elev=20.0, azim=azim)
    ax.set_xlabel("left/right span mm", labelpad=5)
    ax.set_ylabel("approach/thickness mm", labelpad=5)
    ax.set_zlabel("height mm", labelpad=5)
    ax.grid(True, alpha=0.18)
    ax.set_title(view.name, fontsize=11, pad=10)


def _views_for_mode(mode: str) -> list[GraspView]:
    close_fraction = 0.354
    linkage_depth_mm = 6.4
    bad = GraspView(
        name="selected v5 linkage",
        pad_gap_mm=73.0,
        pad_mid_x_mm=-4.0,
        pad_mid_y_mm=9.0,
        pad_mid_z_mm=0.0,
        close_fraction=close_fraction,
        linkage_depth_mm=linkage_depth_mm,
        status="bad: closing drives tip too deep",
    )
    target = GraspView(
        name="linkage-corrected target",
        pad_gap_mm=73.5,
        pad_mid_x_mm=0.0,
        pad_mid_y_mm=1.5,
        pad_mid_z_mm=4.0,
        close_fraction=close_fraction,
        linkage_depth_mm=linkage_depth_mm,
        status="goal: pre-offset outward before close",
    )
    if mode == "bad":
        return [bad]
    if mode == "target":
        return [target]
    return [bad, target]


def render_video(output: Path, *, mode: str, frames: int, fps: float) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    views = _views_for_mode(mode)
    width = 12 if len(views) > 1 else 6.5
    height = 6.4
    with imageio.get_writer(str(output), fps=fps, macro_block_size=16) as writer:
        for i in range(frames):
            azim = 28.0 + 360.0 * (i / max(frames - 1, 1))
            fig = plt.figure(figsize=(width, height), dpi=140)
            fig.patch.set_facecolor("white")
            for idx, view in enumerate(views, start=1):
                ax = fig.add_subplot(1, len(views), idx, projection="3d")
                _setup_axis(ax, view, azim)
            fig.tight_layout(pad=0.5)
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())
            rgb = rgba[:, :, :3].copy()
            writer.append_data(rgb)
            plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(r"D:\codex_media\jimu\floor_grasp_closeup_orbit_v1.mp4"))
    parser.add_argument("--mode", choices=["compare", "bad", "target"], default="compare")
    parser.add_argument("--frames", type=int, default=96)
    parser.add_argument("--fps", type=float, default=24.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    render_video(args.output, mode=args.mode, frames=max(args.frames, 2), fps=max(args.fps, 1.0))
    print(args.output)


if __name__ == "__main__":
    main()
