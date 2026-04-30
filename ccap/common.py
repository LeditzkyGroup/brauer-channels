import numpy as np

from capacity_bounds_plotter import BoundsPlotter


def fb_to_choi_eigs(f, b, d):
    lam1 = d**2 * b
    lam2 = d * f
    a = lam1 / d
    b_ch = (d + lam2 - (2 / d) * lam1) / ((d - 1) * (d + 2))
    c = (d - lam2) / (d * (d - 1))
    return a, b_ch, c


def fb_to_channel_parameters(f, b, d):
    lambda1 = d**2 * b
    lambda2 = d * f
    pprime = ((d + 1) * lambda1 - lambda2 - d) / (d * (d + 2) * (d - 1))
    qprime = ((d + 1) * lambda2 - lambda1 - d) / (d * (d + 2) * (d - 1))
    return pprime, qprime


def entropy(eigenvalues):
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    eigenvalues = np.clip(eigenvalues, 0.0, 1.0)
    nonzero = eigenvalues[eigenvalues > 0.0]
    return -np.sum(nonzero * np.log2(nonzero))


def g(epsilon):
    if epsilon <= 0.0:
        return 0.0
    return (1.0 + epsilon) * np.log2(1.0 + epsilon) - epsilon * np.log2(epsilon)


def holevo_information_fb(f, b, d):
    pprime, qprime = fb_to_channel_parameters(f, b, d)
    t = (1.0 - pprime - qprime) / d

    if pprime * qprime >= 0.0:
        alpha1 = t + pprime + qprime
        alpha2 = t
        eigenvalues = np.concatenate(([alpha1], np.full(d - 1, alpha2)))
    else:
        gamma1 = t + qprime
        gamma2 = t + pprime
        gamma3 = t
        eigenvalues = np.concatenate(([gamma1, gamma2], np.full(d - 2, gamma3)))

    return np.log2(d) - entropy(eigenvalues)


def default_grid():
    f_inputs = np.linspace(-1, 1, 1001)
    b_inputs = np.linspace(0, 1, 651)
    d = 3
    return f_inputs, b_inputs, d


def entanglement_breaking_region_mask(f_grid, b_grid, d):
    return (f_grid >= 0.0) & (b_grid <= 1.0 / float(d))


def entanglement_breaking_region_vertices(d):
    eb_height = 1.0 / float(d)
    return np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, eb_height],
        [0.0, eb_height],
    ])


def run_single_bound(register, filename):
    plotter = BoundsPlotter("Classical Capacity")
    register(plotter)
    f_inputs, b_inputs, d = default_grid()
    plotter.plot_all_bounds(f_inputs, b_inputs, d, filename=filename)


def run_all_bounds(registers):
    plotter = BoundsPlotter(
        "Classical Capacity",
        excluded_region_mask=entanglement_breaking_region_mask,
    )
    for register in registers:
        register(plotter)

    f_inputs, b_inputs, d = default_grid()
    eb_region = entanglement_breaking_region_vertices(d)

    plotter.plot_winner_heatmap(
        f_inputs,
        b_inputs,
        d,
        bound_type="upper",
        tolerance=1e-3,
        filename=f"ccap_upper_winners_d{d}.png",
        overlay_polygon=eb_region,
        overlay_facecolor="white",
        overlay_edgecolor="black",
        legend_label_map={
            "Fukuda-Gour": "FG",
            "Approx. EB": "EB",
            "Approx. Cov.": "Cov.",
        },
        legend_color_map={
            "Fukuda-Gour": "#0072B2",
            "Approx. EB": "#E69F00",
            "Approx. Cov.": "#7F3C8D",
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
        filename="value_heatmap.png",
        overlay_polygon=eb_region,
        overlay_facecolor="white",
        overlay_edgecolor="black",
        overlay_label="EB region",
    )
    plotter.plot_all_bounds(f_inputs, b_inputs, d)
    plotter.plot_pairwise_differences(f_inputs, b_inputs, d)
