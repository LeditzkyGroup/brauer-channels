import sys
from pathlib import Path

# Repository root: shared modules (adg.py, capacity_bounds_plotter.py) and figures/ live there.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
FIGURES = REPO_ROOT / "figures" / "parametrization"
FIGURES.mkdir(parents=True, exist_ok=True)

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

from adg import antidegradable_hull_polygon


plt.style.use("ggplot")
plt.style.use("tableau-colorblind10")
plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "mathtext.fontset": "dejavuserif",

    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "legend.fontsize": 16,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,

    "figure.figsize": (10, 6),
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
    "grid.color": "black",
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
})


def full_region_vertices_fb_paper():
    return np.array([
        [-1.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ])


def rk_region_vertices_fb_paper(d):
    return np.array([
        [-1.0, 0.0],
        [1.0, 2.0 / (d * (d + 1.0))],
        [1.0, 1.0],
    ])


def eb_region_vertices_fb_paper(d):
    # Entanglement-breaking Brauer channels: f >= 0 and b <= 1/d.
    return np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0 / d],
        [0.0, 1.0 / d],
    ])


def plot_rk_inside_full_fb_adg(d=3, filename=None):
    full_poly = full_region_vertices_fb_paper()
    rk_poly = rk_region_vertices_fb_paper(d)
    eb_poly = eb_region_vertices_fb_paper(d)
    antidegradable_poly, _ = antidegradable_hull_polygon(d)

    fig, ax = plt.subplots(figsize=(7.8, 5.4))
    ax.set_facecolor("white")

    ax.add_patch(
        Polygon(full_poly, closed=True, facecolor="0.92", edgecolor="none", zorder=0)
    )
    ax.add_patch(
        Polygon(
            full_poly,
            closed=True,
            fill=False,
            linewidth=2.0,
            edgecolor="black",
            label="Full CPTP region",
            zorder=3,
        )
    )
    ax.add_patch(
        Polygon(
            antidegradable_poly,
            closed=True,
            facecolor="#6baed6",
            alpha=0.55,
            edgecolor="black",
            linewidth=2.0,
            hatch="\\\\\\",
            label="Antidegradable region",
            zorder=3.5,
        )
    )
    ax.add_patch(
        Polygon(
            rk_poly,
            closed=True,
            facecolor="#f4a3a8",
            alpha=0.35,
            edgecolor="black",
            linewidth=2,
            hatch="///",
            label="Two-parameter WH channels",
            zorder=4,
        )
    )
    ax.add_patch(
        Polygon(
            eb_poly,
            closed=True,
            facecolor="#fdb863",
            alpha=0.6,
            edgecolor="black",
            linewidth=2.0,
            hatch="..",
            label="Entanglement-breaking region",
            zorder=4.5,
        )
    )

    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("$f$")
    ax.set_ylabel("$b$")
    ax.legend(loc="upper left")

    try:
        plt.tight_layout()
    except Exception:
        plt.subplots_adjust(left=0.10, right=0.98, top=0.98, bottom=0.10)

    if filename is None:
        filename = FIGURES / "rk_inside_full_fb_d{}.png".format(d)
    fig.savefig(filename, dpi=300)
    return fig, ax


if __name__ == "__main__":
    plot_rk_inside_full_fb_adg(d=3)
