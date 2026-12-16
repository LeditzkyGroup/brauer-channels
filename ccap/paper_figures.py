"""The two classical-capacity figures of the paper (qutrit Brauer channels).

Evaluates every upper bound of Section 5 once on the CPTP triangle, in parallel:
log2(beta), log2(zeta), Fukuda-Gour, approximate EB, approximate covariance and
the entanglement-assisted capacity, together with the Holevo information.

Writes (default folder: <repo>/figures/ccap/):
  ccap_upper_winners_d3_eacc.png     which upper bound is strongest (region with C = chi excluded)
  ccap_upper_holevo_gap_d3_eacc.png  strongest upper bound minus Holevo information

In the gap plot the difference is set to zero on the region where the minimum
output entropy is strongly additive (ccap/additivity.py), because there the
classical capacity equals the Holevo information. The outline of this region is
drawn in black. The winner plot compares the upper bounds outside this region.

The winner plot has no in-plot legend because the paper typesets it in LaTeX.
The part of the region with C = chi that is not entanglement breaking is hatched.

Usage (from the repository root):
    python -m ccap.paper_figures              # about 3 minutes on 8 cores
    python -m ccap.paper_figures --no-lp      # skip the two LP bounds (they never win)
    python -m ccap.paper_figures --out DIR
"""
import argparse
import multiprocessing as mp
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

from capacity_bounds_plotter import BoundsPlotter
import ccap.additivity
import ccap.approx_covariance
import ccap.approx_entanglement_breaking
import ccap.entanglement_assisted
import ccap.fukuda_gour
import ccap.log2_beta
import ccap.log2_zeta
from ccap.common import (
    FIGURES,
    default_grid,
    entanglement_breaking_region_mask,
    holevo_information_fb,
)

ADDITIVITY_NAME = ccap.additivity.NAME
EA_NAME = ccap.entanglement_assisted.NAME
EA_COLOR = "#009E73"
HOLEVO_NAME = r"$\chi$"


def register_holevo(plotter):
    @plotter.register_lower(name=HOLEVO_NAME)
    @np.vectorize
    def solve_holevo_information(f, b, d):
        return holevo_information_fb(f, b, d)


def build_plotter(use_lp, excluded_region_mask=None, use_additivity=False):
    plotter = BoundsPlotter("Classical Capacity", excluded_region_mask=excluded_region_mask)
    registers = []
    if use_lp:
        registers += [ccap.log2_beta.register, ccap.log2_zeta.register]
    registers += [
        ccap.fukuda_gour.register,
        ccap.approx_entanglement_breaking.register,
        ccap.approx_covariance.register,
        ccap.entanglement_assisted.register,
    ]
    if use_additivity:
        registers.append(ccap.additivity.register)
    for register in registers:
        register(plotter)
    register_holevo(plotter)
    return plotter


# Filled before the worker pool forks, so workers inherit it.
_FUNCS = []


def _evaluate_chunk(task):
    index, f_chunk, b_chunk, d = task
    return np.asarray(_FUNCS[index](f_chunk, b_chunk, d), dtype=float)


def evaluate_all(plotter, f_inputs, b_inputs, d):
    """Evaluate every registered bound once on the CPTP triangle, in parallel."""
    F, B = np.meshgrid(f_inputs, b_inputs)
    valid = (F >= -1.0) & (F <= 1.0) & (B >= 0.0) & (B <= 0.5 * F + 0.5)
    vf, vb = F[valid], B[valid]

    funcs = plotter.upper_bounds + plotter.lower_bounds
    _FUNCS[:] = funcs
    n_chunks = 64
    f_chunks = np.array_split(vf, n_chunks)
    b_chunks = np.array_split(vb, n_chunks)
    tasks = [
        (index, f_chunks[k], b_chunks[k], d)
        for index in range(len(funcs))
        for k in range(n_chunks)
    ]
    with mp.get_context("fork").Pool() as pool:
        pieces = pool.map(_evaluate_chunk, tasks, chunksize=1)

    results = {}
    for index, func in enumerate(funcs):
        Z = np.full(F.shape, np.nan)
        Z[valid] = np.concatenate(pieces[index * n_chunks:(index + 1) * n_chunks])
        results[func.display_name] = Z
        print(f"evaluated {func.display_name}")
    return F, B, valid, results


def inject(plotter, f_inputs, b_inputs, d, F, B, valid, results):
    """Hand precomputed values to a BoundsPlotter so it does not recompute them."""
    plotter.F, plotter.B = F, B
    plotter.valid_mask = valid & ~plotter._excluded_mask(d)
    mask = plotter.valid_mask
    plotter.upper_results = {
        func: np.where(mask, results[func.display_name], np.nan) for func in plotter.upper_bounds
    }
    plotter.lower_results = {
        func: np.where(mask, results[func.display_name], np.nan) for func in plotter.lower_bounds
    }
    plotter._cached_params = {
        "f": f_inputs,
        "b": b_inputs,
        "d": d,
        "excluded_region_mask": id(plotter.excluded_region_mask),
    }


def report(F, B, valid, results, d):
    """Print where the entanglement-assisted capacity is the strongest bound."""
    non_eb = valid & ~entanglement_breaking_region_mask(F, B, d)
    ea = results[EA_NAME]
    chi = results[HOLEVO_NAME]
    others = [name for name in results if name not in (EA_NAME, HOLEVO_NAME, ADDITIVITY_NAME)]
    stacked = np.array([results[name] for name in others])
    best_old = np.where(valid, np.nanmin(np.where(valid, stacked, np.inf), axis=0), np.nan)
    best_new = np.fmin(best_old, ea)
    gain = best_old - ea

    print(f"\n=== d = {d}, non-EB grid points: {int(non_eb.sum())} ===")
    for tol in (0.0, 1e-3):
        wins = non_eb & (gain > tol)
        print(f"C_EA beats all other bounds by more than {tol:g}: "
              f"{int(wins.sum())} points = {100.0 * wins.sum() / non_eb.sum():.2f}% of the non-EB region")
    wins = non_eb & (gain > 0.0)
    if wins.any():
        k = np.nanargmax(np.where(wins, gain, -np.inf))
        print(f"largest improvement {np.nanmax(gain[wins]):.5f} bits at f = {F.flat[k]:.4f}, b = {B.flat[k]:.4f}")
        print(f"winning region: f in [{F[wins].min():.3f}, {F[wins].max():.3f}], "
              f"b in [{B[wins].min():.3f}, {B[wins].max():.3f}]")
    for name in others:
        w = non_eb & (ea < results[name])
        print(f"C_EA < {name}: {100.0 * w.sum() / non_eb.sum():.2f}% of non-EB points")
    print(f"min of C_EA - chi over the CPTP triangle: {np.nanmin((ea - chi)[valid]):.3e}")
    gap_old = (best_old - chi)[valid]
    gap_new = (best_new - chi)[valid]
    print(f"gap to Holevo, without C_EA: max {np.nanmax(gap_old):.5f}, mean {np.nanmean(gap_old):.5f}")
    print(f"gap to Holevo, with C_EA:    max {np.nanmax(gap_new):.5f}, mean {np.nanmean(gap_new):.5f}")
    if ADDITIVITY_NAME in results:
        known = valid & np.isfinite(results[ADDITIVITY_NAME])
        new = known & ~entanglement_breaking_region_mask(F, B, d)
        print(f"C = chi on {100.0 * known.sum() / valid.sum():.2f}% of the CPTP triangle "
              f"({100.0 * new.sum() / valid.sum():.2f}% outside the EB region); "
              f"largest gap removed there: {np.nanmax(np.where(new, best_new - chi, 0.0)):.5f} bits")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-lp", action="store_true", help="skip the log2(beta) and log2(zeta) LP bounds")
    parser.add_argument("--out", type=Path, default=FIGURES, help="output folder (default: figures/ccap)")
    args = parser.parse_args()
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    use_lp = not args.no_lp

    f_inputs, b_inputs, d = default_grid()
    known_region = ccap.additivity.additivity_region_vertices(d)

    gap_plotter = build_plotter(use_lp, use_additivity=True)
    F, B, valid, results = evaluate_all(gap_plotter, f_inputs, b_inputs, d)
    report(F, B, valid, results, d)

    # Figure 5 excludes the region with C = chi. The paper supplies the legend.
    winner_plotter = build_plotter(use_lp, excluded_region_mask=ccap.additivity.additivity_region_mask)
    inject(winner_plotter, f_inputs, b_inputs, d, F, B, valid, results)

    original_savefig = plt.savefig

    def savefig_for_paper(*a, **kw):
        legend = plt.gca().get_legend()
        if legend is not None:
            legend.remove()
        # Hatch the channels with C = chi that are not entanglement breaking.
        plt.gca().add_patch(Polygon(
            ccap.additivity.new_additivity_region_vertices(d), closed=True, facecolor="white",
            edgecolor="black", lw=1.0, hatch="//", zorder=3.5))
        return original_savefig(*a, **kw)

    plt.savefig = savefig_for_paper
    try:
        winner_plotter.plot_winner_heatmap(
            f_inputs, b_inputs, d,
            bound_type="upper",
            tolerance=1e-3,
            filename=out / f"ccap_upper_winners_d{d}_eacc.png",
            overlay_polygon=known_region,
            overlay_facecolor="white",
            overlay_edgecolor="black",
            legend_label_map={"Fukuda-Gour": "FG"},
            legend_color_map={
                "Fukuda-Gour": "#1F77B4",
                "Approx. EB": "#E69F00",
                "Approx. Cov.": "#C0679D",
                EA_NAME: EA_COLOR,
                "Tie": "#B3B3B3",
            },
            legend_title=None,
            legend_loc="upper left",
            legend_bbox_to_anchor=None,
            show_tie_in_legend=False,
            title="",
            xlabel=r"$f$",
            ylabel=r"$b$",
        )
    finally:
        plt.savefig = original_savefig
    plt.close("all")

    # Figure 4 outlines the region where C = chi and the gap is zero.
    inject(gap_plotter, f_inputs, b_inputs, d, F, B, valid, results)
    gap = gap_plotter.plot_difference_heatmap(
        f_inputs, b_inputs, d,
        filename=out / f"ccap_upper_holevo_gap_d{d}_eacc.png",
        overlay_polygon=known_region,
        overlay_facecolor="none",
        overlay_edgecolor="black",
        colorbar_label=r"$C_{\mathrm{UB}}(\Phi_{f,b}) - \chi(\Phi_{f,b})$",
        colorbar_labelpad=14,
        title="",
        xlabel=r"$f$",
        ylabel=r"$b$",
        output_size_px=(2309, 1589),
    )
    finite_gap = gap[np.isfinite(gap)]
    print(f"Gap range: [{finite_gap.min():.12g}, {finite_gap.max():.12g}] bits")


if __name__ == "__main__":
    main()
