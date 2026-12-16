from functools import lru_cache
from pathlib import Path

import numpy as np

from adg import antidegradable_ceiling, antidegradable_hull_polygon
from capacity_bounds_plotter import BoundsPlotter, polygon_region_mask


# All quantum-capacity upper-bound figures are written to <repo>/figures/qcap/.
FIGURES = Path(__file__).resolve().parents[1] / "figures" / "qcap"
FIGURES.mkdir(parents=True, exist_ok=True)


def fb_to_choi_eigs(f, b, d):
    lam1 = d**2 * b
    lam2 = d * f
    a = lam1 / d
    b_ch = (d + lam2 - (2 / d) * lam1) / ((d - 1) * (d + 2))
    c = (d - lam2) / (d * (d - 1))
    return a, b_ch, c


def multiplicities(d):
    return d * (d + 1) // 2 - 1, d * (d - 1) // 2


def default_grid():
    f_inputs = np.linspace(-1, 1, 2000)
    b_inputs = np.linspace(0, 1, 1000)
    d = 3
    return f_inputs, b_inputs, d


@lru_cache(maxsize=None)
def antidegradable_region_vertices(d):
    polygon, _ = antidegradable_hull_polygon(d)
    return polygon


def antidegradable_region_mask(f_grid, b_grid, d):
    if d >= 3:
        f, b = np.broadcast_arrays(f_grid, b_grid)
        return ((f >= -1) & (f <= 1) & (b >= 0)
                & (b <= antidegradable_ceiling(d, f) + 1e-10))
    return polygon_region_mask(f_grid, b_grid, antidegradable_region_vertices(d))


def run_single_bound(register, filename):
    plotter = BoundsPlotter(
        "Quantum Capacity",
        excluded_region_mask=antidegradable_region_mask,
    )
    register(plotter)
    f_inputs, b_inputs, d = default_grid()
    plotter.plot_all_bounds(f_inputs, b_inputs, d, filename=FIGURES / filename)
