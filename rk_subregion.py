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
    return np.array([[-1.0, 0.0],
                     [ 1.0, 0.0],
                     [ 1.0, 1.0]])

def rk_region_vertices_fb_paper(d):
    return np.array([[-1.0, 0.0],
                     [ 1.0, 2.0/(d*(d+1.0))],
                     [ 1.0, 1.0]])

def plot_rk_inside_full_fb_paper(d=3, show_boundaries=True):
    full_poly = full_region_vertices_fb_paper()
    rk_poly = rk_region_vertices_fb_paper(d)

    fig, ax = plt.subplots(figsize=(7.8, 5.4))
    ax.set_facecolor("white")

    # Light fill for full region
    ax.add_patch(Polygon(full_poly, closed=True, facecolor="0.92", edgecolor="none", zorder=0))

    # full region outline
    ax.add_patch(Polygon(full_poly, closed=True, fill=False, linewidth=2.0,
                         edgecolor="black", label="Full CPTP region", zorder=3))

    # RK region shaded + hatched
    ax.add_patch(Polygon(rk_poly, closed=True,
                         facecolor="0.7", alpha=0.35,
                         edgecolor="black", linewidth=2,
                         hatch="///",
                         label="Two-parameter WH channels", zorder=4))


    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("$f$")
    ax.set_ylabel("$b$")

    ax.legend(loc="upper left")

    try:
        plt.tight_layout()
    except Exception:
        plt.subplots_adjust(left=0.10, right=0.98, top=0.98, bottom=0.10)

    plt.savefig('rk_inside_full_fb_paper_d{}.png'.format(d), dpi=300)


plot_rk_inside_full_fb_paper(d=3)
