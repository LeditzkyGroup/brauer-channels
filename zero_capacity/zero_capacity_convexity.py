#!/usr/bin/env python3
"""Zero-capacity region of qutrit Brauer channels (Section 8 figure of the paper).

Draws, in the (f, b) coordinates,

- the CPTP triangle of qutrit Brauer channels,
- the antidegradable region,
- the Zhu-Wang point (f, b) = (0, 1/2),
- the convex hull of the antidegradable region and the Zhu-Wang point, on which
  the quantum and private capacities vanish, and
- the segment 1/2 <= x <= 4/7 of the noisy Werner-Holevo family.

Run from the repository root:

    python zero_capacity/zero_capacity_convexity.py

The figure is written to figures/zero_capacity/zero_capacity_convexity_d3.png
(use --output for another file).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon


REPO_ROOT = Path(__file__).resolve().parents[1]
PLOT_FIGURE_SIZE = (8.0, 5.0)
DEFAULT_OUTPUT = REPO_ROOT / "figures" / "zero_capacity" / "zero_capacity_convexity_d3.png"

plt.style.use("ggplot")
plt.style.use("tableau-colorblind10")
plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "mathtext.fontset": "dejavuserif",
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "legend.fontsize": 15,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "figure.figsize": PLOT_FIGURE_SIZE,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "axes.edgecolor": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "axes.titlecolor": "black",
    "text.color": "black",
    "axes.grid": False,
})


def convex_hull(points: np.ndarray) -> np.ndarray:
    """Return counterclockwise hull vertices using Andrew's monotone chain."""
    pts = np.unique(np.asarray(points, dtype=float), axis=0)
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]
    if len(pts) <= 1:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for point in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(tuple(point))

    upper = []
    for point in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(tuple(point))

    return np.asarray(lower[:-1] + upper[:-1], dtype=float)


def adg_boundary_qutrit(num: int = 4000) -> np.ndarray:
    """Curved part of the boundary of the antidegradable region for d = 3."""
    delta = np.linspace(0.0, 2.0 * np.pi, num, endpoint=False)
    f = 1.0 - 1.5 * np.sin(delta) ** 2
    b = (
        np.sqrt(10.0) * np.cos(delta) + np.sqrt(2.0) * np.sin(delta)
    ) ** 2 / 18.0
    return np.column_stack([f, b])


def region_geometry():
    triangle = np.array([
        [-1.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ])
    curve_points = adg_boundary_qutrit()
    adg_hull = convex_hull(np.vstack([
        curve_points,
        np.array([[-1.0, 0.0], [1.0, 0.0]]),
    ]))
    # Zhu-Wang point on the hypotenuse, and its convex hull with the ADG region.
    zw_point = np.array([0.0, 0.5])
    covered_hull = convex_hull(np.vstack([adg_hull, zw_point[None, :]]))

    # Noisy Werner-Holevo channel Lambda_x sits at (f, b) = (1 - 2x, 1 - x);
    # it is antidegradable for x >= 4/7.
    x_adg = 4.0 / 7.0
    wh_adg_point = np.array([1.0 - 2.0 * x_adg, 1.0 - x_adg])
    return triangle, curve_points, adg_hull, covered_hull, zw_point, wh_adg_point


def plot_zero_capacity_convexity(output: str | Path = DEFAULT_OUTPUT) -> Path:
    (
        triangle,
        curve_points,
        adg_hull,
        covered_hull,
        zw_point,
        wh_adg_point,
    ) = region_geometry()

    fig, ax = plt.subplots(figsize=PLOT_FIGURE_SIZE)
    ax.set_facecolor("white")

    # Light gray context for the portion of the full Brauer CPTP triangle.
    ax.add_patch(Polygon(
        triangle,
        closed=True,
        facecolor="0.94",
        edgecolor="none",
        zorder=0,
    ))

    # Draw the enlarged zero-capacity hull first so the ADG subset remains visible.
    ax.add_patch(Polygon(
        covered_hull,
        closed=True,
        facecolor="#f4a3a8",
        edgecolor="black",
        alpha=0.38,
        linewidth=2.0,
        hatch="///",
        zorder=2,
    ))
    ax.add_patch(Polygon(
        adg_hull,
        closed=True,
        facecolor="#6baed6",
        edgecolor="black",
        alpha=0.58,
        linewidth=2.0,
        hatch="\\\\\\",
        zorder=3,
    ))

    triangle_closed = np.vstack([triangle, triangle[0]])
    ax.plot(
        triangle_closed[:, 0],
        triangle_closed[:, 1],
        color="black",
        linewidth=2.0,
        zorder=5,
    )
    ax.plot(
        curve_points[:, 0],
        curve_points[:, 1],
        color="black",
        linewidth=1.5,
        zorder=5,
    )

    ax.plot(
        [zw_point[0], wh_adg_point[0]],
        [zw_point[1], wh_adg_point[1]],
        color="firebrick",
        linestyle="--",
        linewidth=2.0,
        zorder=6,
    )
    ax.scatter(
        [zw_point[0]],
        [zw_point[1]],
        s=72,
        marker="o",
        facecolors="white",
        edgecolors="black",
        linewidths=1.6,
        zorder=7,
    )

    ax.set_xlim(-0.15, 0.15)
    ax.set_ylim(0.42, 0.55)
    ax.set_xlabel(r"$f$")
    ax.set_ylabel(r"$b$")

    handles = [
        Patch(facecolor="0.94", edgecolor="black", label="Full CPTP region"),
        Patch(
            facecolor="#f4a3a8",
            edgecolor="black",
            alpha=0.38,
            hatch="///",
            label=r"Convexity region: $Q=P=0$",
        ),
        Patch(
            facecolor="#6baed6",
            edgecolor="black",
            alpha=0.58,
            hatch="\\\\\\",
            label="Antidegradable region",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=1.6,
            markersize=8,
            label="Zhu–Wang point",
        ),
        Line2D(
            [0],
            [0],
            color="firebrick",
            linestyle="--",
            linewidth=2.0,
            label=r"Noisy WH: $1/2 \leq x \leq 4/7$",
        ),
    ]
    legend = ax.legend(
        handles=handles,
        loc="upper left",
        frameon=True,
        fontsize=13,
        labelspacing=0.55,
    )
    legend.get_frame().set_alpha(0.95)

    try:
        fig.tight_layout()
    except Exception:
        fig.subplots_adjust(left=0.11, right=0.98, top=0.98, bottom=0.12)

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, facecolor="white")
    plt.close(fig)
    return output_path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=DEFAULT_OUTPUT,
                        help="output image file (default: %(default)s)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print("Saved to", plot_zero_capacity_convexity(args.output))
