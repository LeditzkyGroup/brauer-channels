"""Plot style of the capacity plots, kept beside the figure generator."""
import matplotlib.pyplot as plt


def apply_bounds_plot_style():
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
        "figure.figsize": (7.8, 5.4),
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
        "grid.linewidth": .5,
    })
