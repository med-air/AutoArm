"""Plot Figure 5b: R13 three-arm tip speed traces from raw nominal-5 Hz MDH interval speeds (no interpolation)."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "outputs"
HERE.mkdir(exist_ok=True)
DATA_CSV = ROOT / "source_data" / "R13_MDH_Tip_Speed.csv"

COLORS = {"PSA1": "#276E9E", "PSA3": "#276E9E", "PSA4": "#147653"}
INK = "#000000"
MUTED = "#53656D"
SHADE = "#F5FAF7"
ZERO_LINE = "#000000"
SPINE = "#000000"
TICK = "#000000"

T_ORIGIN_RAW = -1.643375  # Start of display timeline (PSA3 baseline point before first peak)
WINDOW_RAW = (T_ORIGIN_RAW, 6.600)
WINDOW = (0.0, WINDOW_RAW[1] - WINDOW_RAW[0])  # (0.0, 8.243375)
ZERO_THRESH_MM_S = 0.15
KEY_TIMESTAMPS = [
    (-1.439395 - T_ORIGIN_RAW, "#475569"),
    (1.000000 - T_ORIGIN_RAW, "#147653"),
    (5.407391 - T_ORIGIN_RAW, "#475569"),
]

FIG_W, FIG_H = 4.290, 2.260
FS_BODY, FS_TICK = 6.5, 6.0


def load_raw_speeds(csv_path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    grouped: dict[str, list[tuple[float, float]]] = {"PSA1": [], "PSA3": [], "PSA4": []}
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            arm = row["arm"]
            if arm not in grouped:
                continue
            t_raw = float(row["display_midpoint_s_from_command"])
            speed = float(row["tip_speed_mm_s"])
            # Exclude PSA3's pre-origin clipped edge spike before T_ORIGIN_RAW
            if arm == "PSA3" and t_raw < T_ORIGIN_RAW - 1e-6:
                continue
            grouped[arm].append((t_raw - T_ORIGIN_RAW, speed))
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for arm, rows in grouped.items():
        rows.sort(key=lambda r: r[0])
        arr = np.array(rows)
        out[arm] = (arr[:, 0], arr[:, 1])
    return out


def main() -> None:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42

    data = load_raw_speeds(DATA_CSV)

    # Full active span of the assistive arm (including zero-anchored rise and fall endpoints)
    p4_t, p4_s = data["PSA4"]
    active_idx = np.where(p4_s > ZERO_THRESH_MM_S)[0]
    t_ai_start = float(p4_t[max(0, active_idx[0] - 1)])
    t_ai_end = float(p4_t[min(len(p4_t) - 1, active_idx[-1] + 1)])

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(FIG_W, FIG_H), dpi=600)
    fig.subplots_adjust(left=0.218, right=0.994, top=0.960, bottom=0.145, hspace=0.26)

    arms_cfg = [
        ("PSA1", [("Surgeon-", True), ("controlled", True), ("left arm", False)], 30.0, [0, 15, 30], ["0", "15", "30"]),
        ("PSA3", [("Surgeon-", True), ("controlled", True), ("right arm", False)], 30.0, [0, 15, 30], ["0", "15", "30"]),
        ("PSA4", [("AI-controlled", True), ("assistive arm", False)], 15.0, [0.0, 7.5, 15.0], ["0.0", "7.5", "15.0"]),
    ]

    for ax, (arm, lines, limit, yticks, yticklabels) in zip(axes, arms_cfg):
        ts, sp = data[arm]
        color = COLORS[arm]

        ax.axvspan(t_ai_start, t_ai_end, color=SHADE, lw=0, zorder=0)

        # Plot only active non-zero segments anchored to adjacent zero-baseline timestamps
        active = sp > ZERO_THRESH_MM_S
        i, n = 0, len(sp)
        while i < n:
            if not active[i]:
                i += 1
                continue
            j = i
            while j < n and active[j]:
                j += 1
            seg_t = list(ts[i:j])
            seg_s = list(sp[i:j])
            line_t = ([float(ts[i - 1])] if i > 0 else []) + seg_t + ([float(ts[j])] if j < n else [])
            line_s = ([0.0] if i > 0 else []) + seg_s + ([0.0] if j < n else [])
            ax.plot(line_t, line_s, color=color, lw=1.25, clip_on=True, zorder=3)
            # Keep markers strictly inside the visible positive time axis
            vis = [(t_v, s_v) for t_v, s_v in zip(seg_t, seg_s) if t_v > 1e-6 and t_v <= WINDOW[1]]
            if vis:
                vt, vs = zip(*vis)
                ax.plot(vt, vs, color=color, lw=0, marker="o", ms=2.3,
                        markeredgewidth=0, clip_on=False, zorder=4)
            i = j

        ax.set_ylim(0, 1.08 * limit)
        ax.set_yticks(yticks)
        ax.set_yticklabels(yticklabels)
        ax.tick_params(axis="y", labelsize=FS_TICK, labelcolor=INK, color=TICK, length=2.2, width=0.6, pad=2.0)
        ax.tick_params(axis="x", bottom=(ax is axes[-1]), labelsize=FS_TICK, labelcolor=INK, color=TICK, length=2.2, width=0.6, pad=2.0)
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines["left"].set_color(SPINE)
        ax.spines["left"].set_linewidth(0.6)
        ax.spines["bottom"].set_color(SPINE)
        ax.spines["bottom"].set_linewidth(0.6)

        bbox = ax.get_position()
        y_mid = 0.5 * (bbox.y0 + bbox.y1)
        step = 0.049
        for li, (txt, is_bold) in enumerate(lines):
            dy = ((len(lines) - 1) / 2.0 - li) * step
            fig.text(
                0.068, y_mid + dy, txt, ha="center", va="center",
                color=color if is_bold else MUTED,
                weight="bold" if is_bold else "normal",
                fontsize=FS_BODY,
            )

    axes[-1].spines["bottom"].set_visible(True)
    axes[-1].spines["bottom"].set_color(SPINE)
    axes[-1].spines["bottom"].set_linewidth(0.6)
    axes[-1].set_xlim(*WINDOW)
    axes[-1].set_xticks([0, 1, 2, 3, 4, 5, 6, 7, 8])
    axes[-1].set_xlabel("Time (s)", fontsize=FS_BODY, color=INK, labelpad=3)

    y_axes_mid = 0.5 * (axes[0].get_position().y1 + axes[-1].get_position().y0)
    fig.text(0.156, y_axes_mid, "Instrument speed (mm/s)", ha="center", va="center",
             rotation=90, fontsize=FS_BODY, color=INK)

    # Continuous unbroken vertical dashed lines across subplot gaps
    x0_fig = axes[0].get_position().x0
    x1_fig = axes[0].get_position().x1
    y_top_fig = axes[0].get_position().y1
    y_mid_bot_fig = axes[1].get_position().y0
    y_all_bot_fig = axes[2].get_position().y0
    for t_mark, line_color in KEY_TIMESTAMPS:
        x_fig = x0_fig + ((t_mark - WINDOW[0]) / (WINDOW[1] - WINDOW[0])) * (x1_fig - x0_fig)
        y_end = y_all_bot_fig if line_color == COLORS["PSA4"] else y_mid_bot_fig
        fig.add_artist(
            Line2D(
                [x_fig, x_fig], [y_end, y_top_fig],
                transform=fig.transFigure, color=line_color, lw=0.9, ls="--", zorder=10,
            )
        )

    for ext in ("png", "pdf", "svg"):
        out_path = HERE / f"fig5b_speed.{ext}"
        fig.savefig(out_path, dpi=600, facecolor="white")
        print(f"Saved: {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
