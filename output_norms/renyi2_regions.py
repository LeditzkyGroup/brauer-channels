"""Regions of multiplicativity of the maximum output 2-norm (Section 4 figure of the paper).

Draws, in the (f, b) coordinates for qutrit Brauer channels,

- the CPTP triangle,
- the Fukuda-Gour region p'q' >= 0,
- the region covered by the criterion of Dierckx et al.,
  1 + (d-1)((p'+q')^2 + 2 d p'q') >= 0, and
- the remaining region, where neither criterion applies.

Run from the repository root:

    python -m output_norms.renyi2_regions

The figure is written to figures/output_norms/renyi2_regions_d3.png (use --output
for another file).
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Polygon

D = 3
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "figures" / "output_norms" / "renyi2_regions_d3.png"


def pq_from_fb(f, b):
    """(p', q') of the qutrit Brauer channel with Choi parameters (f, b)."""
    return (12 * b - f - 1) / 10, (4 * f - 3 * b - 1) / 10


def main(output=DEFAULT_OUTPUT):
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "mathtext.fontset": "dejavuserif",
        "font.size": 15,
        "hatch.linewidth": 0.8,
    })
    f, b = np.meshgrid(np.linspace(-1, 1, 1601), np.linspace(0, 1, 801))
    inside = (b >= 0) & (f <= 1) & (b <= (f + 1) / 2)
    p, q = pq_from_fb(f, b)
    fg = inside & (p * q >= 0)
    dfv = inside & (1 + (D - 1) * ((p + q) ** 2 + 2 * D * p * q) >= 0)
    neither = inside & ~fg & ~dfv

    grey, pink, blue = "#efefef", "#f0c2c2", "#c9d3f2"
    fig, ax = plt.subplots(figsize=(7.8, 5.4))
    extent = (-1, 1, 0, 1)
    for mask, color in ((neither, grey), (dfv, pink)):
        img = np.zeros(mask.shape + (4,))
        img[mask] = matplotlib.colors.to_rgba(color)
        ax.imshow(img, origin="lower", extent=extent, aspect="auto",
                  interpolation="nearest", zorder=1)
    ax.contourf(f, b, fg.astype(float), levels=[0.5, 1.5], colors="none",
                hatches=["//"], zorder=2)
    ax.contourf(f, b, fg.astype(float), levels=[0.5, 1.5], colors=[blue],
                alpha=0.35, zorder=2)

    fs = np.linspace(-1, 1, 200)
    ax.plot(fs, (fs + 1) / 12, "k--", lw=1.1, zorder=3)          # p' = 0
    fq = np.linspace(0.25, 1, 200)
    ax.plot(fq, (4 * fq - 1) / 3, "k:", lw=1.3, zorder=3)        # q' = 0
    ax.add_patch(Polygon([(-1, 0), (1, 0), (1, 1)], closed=True, fill=False,
                         edgecolor="black", lw=2.2, zorder=4))

    handles = [
        Patch(facecolor="none", edgecolor="black", lw=2.0,
              label="Full Brauer CPTP region"),
        Patch(facecolor=pink, edgecolor="none", label="Dierckx et al. region"),
        Patch(facecolor=blue, edgecolor="black", hatch="//", alpha=0.6,
              label="Fukuda–Gour region"),
        Patch(facecolor=grey, edgecolor="none", label="Neither criterion applies"),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=13, framealpha=0.95)
    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(r"$f$")
    ax.set_ylabel(r"$b$")
    fig.tight_layout()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=DEFAULT_OUTPUT,
                        help="output image file (default: %(default)s)")
    print("Saved to", main(parser.parse_args().output))
