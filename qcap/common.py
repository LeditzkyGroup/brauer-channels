import numpy as np

from bounds_plotter import BoundsPlotter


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
    f_inputs = np.linspace(-1, 1, 700)
    b_inputs = np.linspace(0, 1, 500)
    d = 3
    return f_inputs, b_inputs, d


def run_single_bound(register, filename):
    plotter = BoundsPlotter("Quantum Capacity")
    register(plotter)
    f_inputs, b_inputs, d = default_grid()
    plotter.plot_all_bounds(f_inputs, b_inputs, d, filename=filename)


def run_all_bounds(registers):
    plotter = BoundsPlotter("Quantum Capacity")
    for register in registers:
        register(plotter)

    f_inputs, b_inputs, d = default_grid()

    plotter.plot_winner_heatmap(
        f_inputs,
        b_inputs,
        d,
        bound_type="upper",
        tolerance=1e-3,
        filename="winner_heatmap.png",
    )
    plotter.plot_value_heatmap(
        f_inputs,
        b_inputs,
        d,
        bound_type="upper",
        filename="value_heatmap.png",
    )
    plotter.plot_difference_heatmap(
        f_inputs,
        b_inputs,
        d,
        filename="difference_heatmap.png",
    )
    plotter.plot_all_bounds(f_inputs, b_inputs, d)
    plotter.plot_pairwise_differences(f_inputs, b_inputs, d)
