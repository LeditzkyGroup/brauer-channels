"""Region of strong additivity of the minimum output entropy (Section 4.4 figure of the paper).

Draws, in the (f, b) coordinates for qutrit Brauer channels
Phi = p' id + q' T + (1 - p' - q') Delta,

- the CPTP triangle,
- the entanglement-breaking region f >= 0, b <= 1/d, where the minimum output
  entropy is strongly additive by Shor's theorem,
- the additional region p', q' >= 0, p' + q' <= 2/(d+2), where the channel is a
  mixture of a depolarizing channel and an entanglement-breaking channel with
  the same minimum output entropy, and
- the depolarizing channels (q' = 0), which are strongly additive by King's
  theorem, and the generalized Werner-Holevo channels (p' = 0).

Run from the repository root:

    python -m output_norms.moe_regions

The figure is written to figures/output_norms/moe_additivity_regions_d3.png
(use --output for another file, --check for a numerical check of the
decomposition used in the proof).
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon

D = 3
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "figures" / "output_norms" / "moe_additivity_regions_d3.png"

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "mathtext.fontset": "dejavuserif",
    "font.size": 15,
    "hatch.linewidth": 0.8,
})


def fb_from_pq(p, q, d=D):
    """Choi parameters (f, b) of the Brauer channel p id + q T + (1-p-q) Delta."""
    t = (1 - p - q) / d
    return p + d * q + t, (d * p + q + t) / d


def eb_region_vertices(d=D):
    return np.array([(0, 0), (1, 0), (1, 1 / d), (0, 1 / d)])


def new_region_vertices(d=D):
    """Non-entanglement-breaking channels with p', q' >= 0 and p' + q' <= 2/(d+2)."""
    return np.array([
        (2 / (d + 1), 1 / d),                         # depolarizing channel on the EB boundary
        (1, 1 / d),                                   # p' = q' = 1/(d+2)
        (3 / (d + 2), (2 * d + 1) / (d * (d + 2))),   # depolarizing channel with p' = 2/(d+2)
    ])


def extended_region_vertices(d=D):
    """Non-entanglement-breaking channels with p', q' >= 0 and p' + q' <= 2/d."""
    t = (d - 2) / d**2                                # t = (1-s)/d at s = 2/d
    return np.array([
        (2 / (d + 1), 1 / d),                         # depolarizing channel on the EB boundary
        (1, 1 / d),                                   # p' = q' = 1/(d+2)
        fb_from_pq(2 / d - t, t, d),                  # q' = t on the line p' + q' = 2/d
        fb_from_pq(2 / d, 0, d),                      # depolarizing channel with p' = 2/d
    ])


def check(d=D, samples=2000, seed=0):
    """Check the mixture used in the proof at random points of the new region.

    For a channel that is not entanglement breaking (p' > t) the proof writes
    Phi_{p',q'} = ((p'-q')/s) D_s + (2q'/s) Phi_{s/2,s/2} with s = p' + q' and
    t = (1-s)/d. Here we check that the weights are in [0, 1], that the two sides
    agree, and that Phi_{s/2,s/2} lies in the entanglement-breaking region
    f >= 0, b <= 1/d.
    """
    rng = np.random.default_rng(seed)
    count = 0
    while count < samples:
        s = rng.uniform(0, 2 / (d + 2))
        p = rng.uniform(0, s)
        q = s - p
        t = (1 - s) / d
        if q > t or p <= t:      # not CPTP, or already entanglement breaking
            continue
        w_dep, w_eb = (p - q) / s, 2 * q / s
        assert 0 <= w_dep <= 1 and 0 <= w_eb <= 1 and abs(w_dep + w_eb - 1) < 1e-12
        assert abs(w_dep * s + w_eb * s / 2 - p) < 1e-12             # coefficient of id
        assert abs(w_eb * s / 2 - q) < 1e-12                         # coefficient of T
        assert s / 2 <= t + 1e-12                                    # Phi_{s/2,s/2} is CP
        f_eb, b_eb = fb_from_pq(s / 2, s / 2, d)
        assert f_eb >= -1e-12 and b_eb <= 1 / d + 1e-12
        f, b = fb_from_pq(p, q, d)
        assert b > 1 / d and f + d * b <= 2 + 1e-12
        count += 1
    print(f"decomposition verified at {samples} random points of the new region (d = {d})")


def main(output=DEFAULT_OUTPUT, d=D, extended=False):
    """With extended=True, also draw the larger region p' + q' <= 2/d."""
    blue, teal, purple = "#c9d3f2", "#9fd3c7", "#dcc6ee"
    fig, ax = plt.subplots(figsize=(7.8, 5.4))

    ax.add_patch(Polygon(eb_region_vertices(d), closed=True, facecolor=blue,
                         edgecolor="none", zorder=1))
    if extended:
        ax.add_patch(Polygon(extended_region_vertices(d), closed=True, facecolor=purple,
                             edgecolor="black", lw=1.0, hatch="\\\\", zorder=2))
    ax.add_patch(Polygon(new_region_vertices(d), closed=True, facecolor=teal,
                         edgecolor="black", lw=1.0, hatch="//", zorder=2))

    fs = np.linspace(-1, 1, 200)
    ax.plot(fs, (fs + 1) / (d * (d + 1)), "k--", lw=1.3, zorder=3)        # p' = 0
    fq = np.linspace(1 / (d + 1), 1, 200)
    ax.plot(fq, ((d + 1) * fq - 1) / d, color="#d55e00", lw=2.0, zorder=3)  # q' = 0
    ax.add_patch(Polygon([(-1, 0), (1, 0), (1, 1)], closed=True, fill=False,
                         edgecolor="black", lw=2.2, zorder=4))

    handles = [
        Patch(facecolor="none", edgecolor="black", lw=2.0,
              label="Full Brauer CPTP region"),
        Patch(facecolor=blue, edgecolor="none",
              label="Entanglement-breaking region"),
        Patch(facecolor=teal, edgecolor="black", hatch="//",
              label=(r"Strong additivity, $p'+q'\leq 2/(d+2)$" if extended
                     else "New region of strong additivity")),
    ]
    if extended:
        handles.append(Patch(facecolor=purple, edgecolor="black", hatch="\\\\",
                             label=r"Strong additivity, $p'+q'\leq 2/d$"))
    handles += [
        Line2D([0], [0], color="#d55e00", lw=2.0, label="Depolarizing channels"),
        Line2D([0], [0], color="black", lw=1.3, ls="--",
               label="Generalized Werner-Holevo channels"),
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
    parser.add_argument("--extended", action="store_true",
                        help="also draw the larger region p' + q' <= 2/d")
    parser.add_argument("--check", action="store_true",
                        help="verify the mixture used in the proof at random points")
    args = parser.parse_args()
    if args.check:
        check()
    print("Saved to", main(args.output, extended=args.extended))
