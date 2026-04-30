from functools import lru_cache

import numpy as np

from adg import antidegradable_hull_polygon
from capacity_bounds_plotter import BoundsPlotter, polygon_region_mask


def fb_to_choi_eigs(f, b, d):
    lam1 = d**2 * b
    lam2 = d * f
    a = lam1 / d
    b_ch = (d + lam2 - (2 / d) * lam1) / ((d - 1) * (d + 2))
    c = (d - lam2) / (d * (d - 1))
    return a, b_ch, c


def multiplicities(d):
    return d * (d + 1) // 2 - 1, d * (d - 1) // 2


def coeffs_JTB_from_fb(f, b, d):
    a_term = d * b
    b_term = d * (1 + f - 2 * b) / ((d - 1) * (d + 2))
    c_term = (1 - f) / (d - 1)
    a0 = 0.5 * (b_term + c_term)
    b0 = 0.5 * (b_term - c_term)
    c0 = (a_term - b_term) / d
    a = a0
    b_f = c0
    c = b0
    return a, b_f, c


def zlog2(t):
    return float(t * np.log2(t)) if t > 0 else 0.0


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
    return polygon_region_mask(f_grid, b_grid, antidegradable_region_vertices(d))


def run_single_bound(register, filename):
    plotter = BoundsPlotter(
        "Quantum Capacity",
        excluded_region_mask=antidegradable_region_mask,
    )
    register(plotter)
    f_inputs, b_inputs, d = default_grid()
    plotter.plot_all_bounds(f_inputs, b_inputs, d, filename=filename)


def run_all_bounds(registers):
    plotter = BoundsPlotter(
        "Quantum Capacity",
        excluded_region_mask=antidegradable_region_mask,
    )
    for register in registers:
        register(plotter)

    f_inputs, b_inputs, d = default_grid()
    antidegradable_region = antidegradable_region_vertices(d)

    plotter.plot_winner_heatmap(
        f_inputs,
        b_inputs,
        d,
        bound_type="upper",
        tolerance=1e-3,
        filename=f"qcap_upper_winners_d{d}.png",
        overlay_polygon=antidegradable_region,
        overlay_facecolor="white",
        overlay_edgecolor="black",
        legend_label_map={
            "Max-Rains Information": "Max-Rains",
            "Rains Information": "Rains",
        },
        legend_color_map={
            "Max-Rains Information": "#0072B2",
            "Rains Information": "#E69F00",
            "Tie": "#B3B3B3",
        },
        legend_title=None,
        legend_loc="upper left",
        legend_bbox_to_anchor=None,
        title="",
        xlabel=r"$f$",
        ylabel=r"$b$",
    )
    plotter.plot_value_heatmap(
        f_inputs,
        b_inputs,
        d,
        bound_type="upper",
        filename=f"qcap_upper_values_d{d}.png",
        overlay_polygon=antidegradable_region,
        overlay_facecolor="white",
        overlay_edgecolor="black",
        overlay_label="ADG region",
    )
    plotter.plot_difference_heatmap(
        f_inputs,
        b_inputs,
        d,
        filename=f"qcap_upper_lower_gap_d{d}.png",
    )
    plotter.plot_all_bounds(f_inputs, b_inputs, d)
    plotter.plot_pairwise_differences(f_inputs, b_inputs, d)
