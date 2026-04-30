import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Patch


plt.style.use("ggplot")
plt.style.use("tableau-colorblind10")
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "palatino",

    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "legend.fontsize": 15,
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
        [ 1.0, 0.0],
        [ 1.0, 1.0],
    ])


def brauer_triangle_mask(F, B):
    return (F >= -1.0) & (F <= 1.0) & (B >= 0.0) & (B <= (1.0 + F)/2.0)


def pq_from_fb(F, B, d):
    den = (d - 1.0) * (d + 2.0)
    p = (d * (d + 1.0) * B - (F + 1.0)) / den
    q = (((d + 1.0) * F) - d * B - 1.0) / den
    return p, q


def fg_mask(F, B, d):
    p, q = pq_from_fb(F, B, d)
    return (p * q) >= 0.0


def dierckx_mask(F, B, d):
    p, q = pq_from_fb(F, B, d)
    return 1.0 + (d - 1.0) * ((p + q)**2 + 2.0 * d * p * q) >= 0.0


def p_zero_line(f, d):
    return (1.0 + f) / (d * (d + 1.0))


def q_zero_line(f, d):
    return ((d + 1.0) * f - 1.0) / d


def plot_fg_and_dierckx_inside_brauer_fb(d=3, ngrid=900, show_aux_boundaries=True):
    full_poly = full_region_vertices_fb_paper()

    # Grid over the ambient rectangle
    f = np.linspace(-1.0, 1.0, ngrid)
    b = np.linspace(0.0, 1.0, ngrid)
    F, B = np.meshgrid(f, b)

    triangle = brauer_triangle_mask(F, B)
    fg_region = triangle & fg_mask(F, B, d)
    dierckx_region = triangle & dierckx_mask(F, B, d)

    fig, ax = plt.subplots(figsize=(7.8, 5.4))
    ax.set_facecolor("white")


    ax.add_patch(Polygon(
        full_poly, closed=True,
        facecolor="0.94", edgecolor="none", zorder=0
    ))

    # Dierckx region first
    ax.contourf(
        F, B, np.where(dierckx_region, 1.0, np.nan),
        levels=[0.5, 1.5],
        colors=["lightcoral"],
        alpha=0.40,
        zorder=1
    )
    ax.contour(
        F, B, np.where(dierckx_region, 1.0, np.nan),
        levels=[0.5],
        colors="black",
        linewidths=1.6,
        zorder=2
    )

    # Fukuda-Gour region on top
    ax.contourf(
        F, B, np.where(fg_region, 1.0, np.nan),
        levels=[0.5, 1.5],
        colors=["cornflowerblue"],
        alpha=0.28,
        hatches=["///"],
        zorder=3
    )
    ax.contour(
        F, B, np.where(fg_region, 1.0, np.nan),
        levels=[0.5],
        colors="black",
        linewidths=1.6,
        zorder=4
    )

  
    ax.add_patch(Polygon(
        full_poly, closed=True,
        fill=False, linewidth=2.0, edgecolor="black",
        label="Full Brauer CPTP region", zorder=5
    ))

   
    if show_aux_boundaries:
        ff = np.linspace(-1.0, 1.0, 2000)

        bp = p_zero_line(ff, d)
        bq = q_zero_line(ff, d)

        mask_p = (bp >= 0.0) & (bp <= (1.0 + ff)/2.0)
        mask_q = (bq >= 0.0) & (bq <= (1.0 + ff)/2.0)

        ax.plot(
            ff[mask_p], bp[mask_p],
            linestyle="--", linewidth=1.2, color="black",
            zorder=6
        )
        ax.plot(
            ff[mask_q], bq[mask_q],
            linestyle=":", linewidth=1.5, color="black",
            zorder=6
        )

    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(r"$f$")
    ax.set_ylabel(r"$b$")

    handles = [
        Patch(facecolor="0.94", edgecolor="black", label="Full Brauer CPTP region"),
        Patch(facecolor="lightcoral", edgecolor="black", alpha=0.22,
              label="Dierckx et al. region"),
        Patch(facecolor="cornflowerblue", edgecolor="black", hatch="///", alpha=0.18,
              label="Fukuda--Gour region"),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=True)

    try:
        plt.tight_layout()
    except Exception:
        plt.subplots_adjust(left=0.10, right=0.98, top=0.98, bottom=0.10)

    plt.savefig(f"fg_dierckx_inside_brauer_fb_d{d}.png", dpi=300)
    plt.show()


plot_fg_and_dierckx_inside_brauer_fb(d=3)