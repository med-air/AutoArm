"""Plot Figure 5c: R10 simultaneous 3D trajectories of endoscope and autonomous third arm (t0 -> t1)."""

import csv
import inspect
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "outputs"
HERE.mkdir(exist_ok=True)
DATA_CSV = ROOT / "source_data" / "R10_CDF_Pose_Per_Frame.csv"

T0_S, T1_S = 3.62, 5.82
# Local non-negative workspace origin (shifted from robot world frame, +Z upward)
ORIGIN_MM = np.array([842.0, 16.0, -99.0])

INK = "#22343C"
MUTED = "#53656D"
C_ENDO = "#D97706"
C_AI = "#147653"
C_SURG = "#276E9E"

FIG_W, FIG_H = 2.840, 2.430
FS_BODY, FS_TICK = 6.5, 6.0


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def load_poses(csv_path: Path) -> dict[str, list[tuple[float, np.ndarray, np.ndarray]]]:
    by_arm: dict[str, list[tuple[float, np.ndarray, np.ndarray]]] = {}
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            t = float(row["elapsed_s"])
            if T0_S <= t <= T1_S:
                pos = np.array([float(row["world_x_mm"]), float(row["world_y_mm"]), float(row["world_z_mm"])])
                quat = np.array([float(row["world_qx"]), float(row["world_qy"]), float(row["world_qz"]), float(row["world_qw"])])
                by_arm.setdefault(row["arm"], []).append((t, pos, quat))
    return by_arm


def plot_compact_ellipsoid(ax, pts: np.ndarray, color: str, alpha: float = 0.22, edge_alpha: float = 0.24) -> None:
    center = pts.mean(axis=0)
    centered = pts - center
    cov = np.cov(centered.T)
    _, eigvecs = np.linalg.eigh(cov)
    proj = centered @ eigvecs
    radii = np.clip(np.std(proj, axis=0) * 1.45, 2.0, 5.2)

    u = np.linspace(0, 2 * np.pi, 36)
    v = np.linspace(0, np.pi, 22)
    xs = radii[0] * np.outer(np.cos(u), np.sin(v))
    ys = radii[1] * np.outer(np.sin(u), np.sin(v))
    zs = radii[2] * np.outer(np.ones_like(u), np.cos(v))
    grid = np.stack([xs, ys, zs], axis=-1) @ eigvecs.T + center

    ax.plot_surface(grid[:, :, 0], grid[:, :, 1], grid[:, :, 2],
                    color=color, alpha=alpha, linewidth=0, antialiased=True, shade=False, zorder=3)
    ax.plot_wireframe(grid[:, :, 0], grid[:, :, 1], grid[:, :, 2],
                      rstride=9, cstride=7, color=color, alpha=edge_alpha, linewidth=0.32, zorder=3)


def draw_frustum(ax, pos: np.ndarray, quat: np.ndarray, color: str,
                 alpha_face: float = 0.14, lw: float = 0.80, ls: str = "-",
                 depth: float = 6.8, hw: float = 3.2, hh: float = 2.1) -> None:
    rot = quat_to_rot(quat)
    corners_local = np.array([
        [-hw, -hh, depth],
        [hw, -hh, depth],
        [hw, hh, depth],
        [-hw, hh, depth],
    ])
    corners = pos + (corners_local @ rot.T)
    faces = [[pos, corners[i], corners[(i + 1) % 4]] for i in range(4)]
    poly = Poly3DCollection(faces, facecolors=color, edgecolors="none", alpha=alpha_face, zorder=4)
    ax.add_collection3d(poly)
    for i in range(4):
        c1, c2 = corners[i], corners[(i + 1) % 4]
        ax.plot([pos[0], c1[0]], [pos[1], c1[1]], [pos[2], c1[2]], color=color, lw=lw, ls=ls, alpha=0.85, zorder=5)
        ax.plot([c1[0], c2[0]], [c1[1], c2[1]], [c1[2], c2[2]], color=color, lw=lw, ls=ls, alpha=0.85, zorder=5)


def main() -> None:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]
    from matplotlib.font_manager import FontProperties, findfont
    font = FontProperties(fname=findfont(FontProperties(family=["sans-serif"]))).get_name()
    plt.rcParams["font.cursive"] = [font]
    plt.rcParams["mathtext.fontset"] = "custom"
    plt.rcParams["mathtext.rm"] = font
    plt.rcParams["mathtext.it"] = font + ":italic"
    plt.rcParams["mathtext.bf"] = font + ":bold"
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42

    by_arm = load_poses(DATA_CSV)
    traj = {arm: np.array([p[1] - ORIGIN_MM for p in by_arm[arm]]) for arm in ("PSA2", "PSA4", "PSA1", "PSA3")}

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=600)
    ax = fig.add_axes([-0.046, 0.055, 1.20, 0.865], projection="3d")
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = True
        axis.pane.set_facecolor((0.985, 0.990, 0.992, 1.0))
        axis.pane.set_edgecolor((0.86, 0.89, 0.91, 1.0))
        axis._axinfo["grid"]["color"] = (0.89, 0.92, 0.93, 0.75)
        axis._axinfo["grid"]["linewidth"] = 0.45

    # Surgeon-controlled arms shown as compact static blue operating regions
    plot_compact_ellipsoid(ax, traj["PSA1"], C_SURG)
    plot_compact_ellipsoid(ax, traj["PSA3"], C_SURG)

    # Endoscope camera frustums at t0 (dashed) and t1 (solid)
    draw_frustum(ax, traj["PSA2"][0], by_arm["PSA2"][0][2], C_ENDO, alpha_face=0.06, lw=0.65, ls="--")
    draw_frustum(ax, traj["PSA2"][-1], by_arm["PSA2"][-1][2], C_ENDO, alpha_face=0.18, lw=0.90, ls="-")

    # Moving trajectories for Endoscope (PSA2) and Autonomously controlled third arm (PSA4)
    for arm, color in (("PSA2", C_ENDO), ("PSA4", C_AI)):
        arr = traj[arm]
        ax.plot(arr[:, 0], arr[:, 1], arr[:, 2], color=color, lw=2.25, solid_capstyle="round", zorder=6)
        ax.scatter([arr[0, 0]], [arr[0, 1]], [arr[0, 2]], s=30, facecolors="white",
                   edgecolors=color, linewidths=1.35, depthshade=False, zorder=8)
        ax.scatter([arr[-1, 0]], [arr[-1, 1]], [arr[-1, 2]], s=32, marker="s", facecolors=color,
                   edgecolors="white", linewidths=0.45, depthshade=False, zorder=9)

    p4_0, p4_1 = traj["PSA4"][0], traj["PSA4"][-1]
    p4_mid = 0.5 * (p4_0 + p4_1)
    ax.text(p4_0[0] + 2.5, p4_0[1] - 1.0, p4_0[2] - 2.0, r"$t_0$", color=C_AI,
            fontsize=FS_BODY, ha="left", va="top", zorder=11)
    ax.text(p4_1[0] - 2.5, p4_1[1] - 1.0, p4_1[2] + 0.5, r"$t_1$", color=C_AI,
            fontsize=FS_BODY, ha="right", va="center", zorder=11)
    ax.text(p4_mid[0] + 3.5, p4_mid[1] + 1.5, p4_mid[2] + 1.0, "Retraction adjustment", color=C_AI,
            fontsize=FS_BODY, weight="bold", ha="left", va="center", zorder=10)

    p2_0, p2_1 = traj["PSA2"][0], traj["PSA2"][-1]
    p2_mid = 0.5 * (p2_0 + p2_1)
    ax.text(p2_0[0] + 2.8, p2_0[1] - 1.0, p2_0[2] - 1.5, r"$t_0$", color=C_ENDO,
            fontsize=FS_BODY, ha="left", va="top", zorder=11)
    ax.text(p2_1[0] - 1.0, p2_1[1] + 2.0, p2_1[2] + 2.0, r"$t_1$", color=C_ENDO,
            fontsize=FS_BODY, ha="center", va="bottom", zorder=11)
    ax.text(p2_mid[0] + 1.5, p2_mid[1] - 2.0, p2_mid[2] - 10.0, "Endoscope\nadjustment", color=C_ENDO,
            fontsize=FS_BODY, weight="bold", ha="center", va="top", linespacing=1.08, zorder=10)

    # Matplotlib 3.8 has fixed axis padding and lacks view_margin.
    limits = {"view_margin": 0} if "view_margin" in inspect.signature(ax.set_xlim).parameters else {}
    ax.set_xlim(0, 72, **limits)
    ax.set_ylim(0, 44, **limits)
    ax.set_zlim(0, 70, **limits)
    ax.set_box_aspect((100, 70, 66), zoom=1.25)
    ax.view_init(elev=21, azim=-56)

    # Unify all three axes (X, Y, Z) at the single shared left origin (0, 0, 0)
    ax.zaxis.set_ticks_position("lower")
    ax.zaxis.set_label_position("lower")
    ax.set_xticks([0, 20, 40, 60])
    ax.set_zticks([0, 20, 40, 60])
    ax.set_zticklabels(["", "20", "40", "60"])
    ax.tick_params(axis="x", labelsize=FS_TICK, colors=INK, pad=-5.8)
    ax.tick_params(axis="z", labelsize=FS_TICK, colors=INK, pad=-5.0)
    ax.set_xlabel("X (mm)", fontsize=FS_BODY, color=INK, labelpad=-12.2)
    ax.zaxis.set_rotate_label(False)
    ax.set_zlabel("Z (mm)", fontsize=FS_BODY, color=INK, labelpad=-10.5, rotation=92)

    # Hide default right-side Y spine/ticks; draw Y-axis radiating from exact (0, 0, 0)
    ax.set_yticks([0, 20, 40])
    ax.set_yticklabels([])
    ax.yaxis._axinfo["tick"]["inward_factor"] = 0.0
    ax.yaxis._axinfo["tick"]["outward_factor"] = 0.0
    ax.yaxis._axinfo["tick"]["linewidth"] = {True: 0.0, False: 0.0}
    ax.yaxis.line.set_color((0.86, 0.89, 0.91, 1.0))
    ax.yaxis.line.set_linewidth(0.55)

    ax.plot([0.0, 0.0], [0.0, 44.0], [0.0, 0.0], color="black", lw=0.80, clip_on=False, zorder=2)
    for yv in (20, 40):
        ax.plot([0.0, 2.0], [yv, yv], [0.0, 0.0], color="black", lw=0.70, clip_on=False, zorder=2)
        ax.text(2.4, yv, -1.2, str(yv), color=INK, fontsize=FS_TICK, ha="left", va="top", clip_on=False, zorder=2)
    ax.text(0.0, 21.0, 4.2, "Y (mm)", zdir="y", color=INK, fontsize=FS_BODY,
            ha="center", va="bottom", clip_on=False, zorder=2)

    handles = [
        Line2D([], [], color=C_ENDO, lw=1.8, label="Endoscope"),
        Patch(facecolor=C_SURG, edgecolor=C_SURG, alpha=0.30, lw=0.6, label="Surgeon-controlled arms"),
        Line2D([], [], color=C_AI, lw=1.8, label="AI-controlled assistive arm"),
    ]
    fig.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(-0.015, 1.005),
        ncol=2, fontsize=FS_BODY, frameon=False, handlelength=0.90, handletextpad=0.30,
        columnspacing=0.40, labelspacing=0.26, labelcolor=INK,
    )

    for ext in ("png", "pdf", "svg"):
        out_path = HERE / f"fig5c_3d.{ext}"
        fig.savefig(out_path, dpi=600, facecolor="white")
        print(f"Saved: {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
