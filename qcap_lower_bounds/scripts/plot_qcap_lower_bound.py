"""Paper figures from the supplied Brauer scan; run from any directory.

Saved numerical data are reused by default. See qcap_lower_bounds/README.md for
installation, output selection, and commands to rerun the calculations.
"""
from pathlib import Path
import os
import sys
import json
import argparse
import tempfile
from concurrent.futures import ProcessPoolExecutor

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
_cache = Path(tempfile.gettempdir()) / "brauer-paper-cache"
os.environ.setdefault("MPLCONFIGDIR", str(_cache / "matplotlib"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(_cache / "numba"))
os.environ.setdefault("XDG_CACHE_HOME", str(_cache))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch, Rectangle
from scipy.optimize import brentq
from matplotlib.ticker import FormatStrFormatter

SUPPORT = Path(__file__).resolve().parents[1]
BUNDLE = SUPPORT / "numerics"
DATA = SUPPORT / "data"
# Default output folder: <repo>/figures/qcap_lower_bounds/ (PDF and PNG side by side).
OUT = PREVIEWS = SUPPORT.parent / "figures" / "qcap_lower_bounds"
sys.path.insert(0, str(BUNDLE / "python"))
from brauer_core import one_copy_families, optimize_one_copy, ray_point, parameters, repetition_ci
from dicke_brauer import DickeBrauer
from paper_plot_style import apply_bounds_plot_style

REP, SYM, INK = "#006BA4", "#FF800E", "black"
COLORS = ["0.72", "#1f77b4", "#E69F00", "#CC79A7", "#009E73"]
LABELS = [r"Pure state input", r"$\rho_{\mathrm{M}}=I_3/3$",
          r"$\rho_{\mathrm{R}}=\mathrm{diag}(1,1,0)/2$",
          r"$\rho_{\mathrm{C}}(u)$: circular + real",
          r"$\rho_{\pm}(u)$: conjugate pair"]
# Reuse the style of the other capacity figures.
# The multi-panel figures use smaller panel titles and legends for fit.
apply_bounds_plot_style()
plt.rcParams.update({"font.size": 14, "axes.titlesize": 14,
                     "legend.fontsize": 13, "pdf.fonttype": 42,
                     "axes.spines.top": True, "axes.spines.right": True,
                     "legend.frameon": True, "legend.facecolor": "white",
                     "legend.edgecolor": "0.8", "legend.framealpha": .95,
                     "lines.linewidth": 2})


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"), bbox_inches="tight")
    fig.savefig(PREVIEWS / (name + ".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def triangle(ax, full=True):
    ax.plot([-1, 1, 1, -1], [0, 0, 1, 0], c=INK, lw=2, zorder=5)
    ax.set(xlabel=r"$f$", ylabel=r"$b$")
    if full:
        ax.set(xlim=(-1.04, 1.08), ylim=(-.035, 1.07))
        ax.set_aspect("auto")
        ax.set_xticks(np.linspace(-1, 1, 9))
        ax.set_yticks(np.linspace(0, 1, 6))


def rays():
    fig, ax = plt.subplots(figsize=(7, 4.5))
    triangle(ax)
    xs = np.unique(np.r_[np.linspace(-1, 1, 9), .25])
    ns = np.r_[.1, .2, .26, .28, .29, .30, .32, .4, .55, .7, .85, 1.]
    for x in xs:
        color = SYM if x == .25 else "#9EA5AA"
        width = 2 if x == .25 else 1
        f, b = ray_point(x, ns)
        ax.plot([1, x], [1, 0], c=color, lw=width)
        ax.scatter(f, b, c=color, s=7, zorder=4)
        ax.annotate("", xy=ray_point(x, .67), xytext=ray_point(x, .48),
                    arrowprops={"arrowstyle": "->", "color": color, "lw": width})
    ax.scatter([1], [1], c=INK, s=22, zorder=6)
    ax.text(.91, 1.01, r"Identity: $(1,1)$", fontsize=12, ha="right")
    ax.text(-.92, .73, "Fixed ray $x_0$;\nincrease $\\nu$ downward", fontsize=12)
    ax.text(-.96, .08, r"Base endpoints: $(x_0,0)$", fontsize=12, zorder=6,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9, "pad": 2})
    ax.set_xticks([-1, -.5, 0, .5, 1])
    ax.set_title("Rays from the top vertex", pad=12)
    fig.tight_layout()
    save(fig, "triangle_rasterization")


def refine_phase_ray(job):
    """Evaluate one ray and bisect each detected change of maximizing family."""
    panel, x0 = job
    cache = {}

    def evaluate(nu):
        nu = float(nu)
        if nu not in cache:
            f, b = ray_point(x0, nu)
            p, q, _ = parameters(f, b)
            result = one_copy_families(p, q)
            label = result["family"] if result["value"] > 1e-9 else 0
            cache[nu] = dict(panel=panel, x0=x0, nu=nu, f=f, b=b,
                             one_copy=result["value"], one_family=label,
                             **{f"branch_{i}": v for i, v in enumerate(result["branch_values"])})
        return cache[nu]["one_family"]

    if panel == "main":
        def mixed_ci(nu):
            p, q, _ = parameters(*ray_point(x0, nu))
            return repetition_ci(1, np.ones(3)/3, p, q)
        mixed_zero = brentq(mixed_ci, .1, .5, xtol=1e-13)
        depths = np.unique(np.r_[np.linspace(0., 1., 35),
                                  mixed_zero + np.linspace(-.025, .015, 161)])
        tolerance = 1e-8
    else:
        depths = np.linspace(.3911997, .3912001, 81)
        tolerance = 1e-12
    for nu in depths:
        evaluate(nu)

    def bisect_change(lo, hi):
        if evaluate(lo) == evaluate(hi) or hi-lo <= tolerance:
            return
        mid = (lo+hi)/2
        evaluate(mid)
        bisect_change(lo, mid)
        bisect_change(mid, hi)

    for lo, hi in zip(depths[:-1], depths[1:]):
        bisect_change(lo, hi)
    ordered = sorted(cache)
    transitions = [(lo+hi)/2 for lo, hi in zip(ordered[:-1], ordered[1:])
                   if evaluate(lo) != evaluate(hi)]
    ends = [float(depths[0]), *transitions, float(depths[-1])]
    segments = [dict(panel=panel, x0=x0, nu_start=lo, nu_end=hi,
                     one_family=evaluate((lo+hi)/2))
                for lo, hi in zip(ends[:-1], ends[1:])]
    return segments, list(cache.values())


def ray_phase_data(recompute=False):
    """Cache evaluations and line segments; never fill between different rays."""
    segment_path = DATA / "one_copy_ray_segments.csv"
    sample_path = DATA / "one_copy_ray_samples.csv"
    if not recompute and segment_path.exists() and sample_path.exists():
        return pd.read_csv(segment_path)
    jobs = [("main", float(x)) for x in np.linspace(-1., 1., 81)]
    jobs += [("edge", float(-1+delta)) for delta in np.linspace(0., 2e-6, 41)]
    segments, samples = [], []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, (lines, points) in enumerate(pool.map(refine_phase_ray, jobs)):
            segments.extend(lines)
            samples.extend(points)
            if (i+1) % 10 == 0:
                print(f"Refined colored rays: {i+1}/{len(jobs)}", flush=True)
    data = pd.DataFrame(segments)
    pd.DataFrame(samples).to_csv(sample_path, index=False)
    data.to_csv(segment_path, index=False)
    print(f"Saved {len(samples)} CI evaluations and {len(data)} ray segments", flush=True)
    return data


def draw_colored_rays(ax, data, width):
    x = data.x0.to_numpy()
    f0, b0 = ray_point(x, data.nu_start.to_numpy())
    f1, b1 = ray_point(x, data.nu_end.to_numpy())
    segments = np.stack([np.c_[f0, b0], np.c_[f1, b1]], axis=1)
    colors = [COLORS[i] for i in data.one_family.astype(int)]
    ax.add_collection(LineCollection(segments, colors=colors, linewidths=width,
                                     capstyle="butt", zorder=2))


def phase_map(data=None):
    if data is None:
        data = ray_phase_data()
    fig, (zoom, edge) = plt.subplots(1, 2, figsize=(10, 5.1))
    draw_colored_rays(zoom, data[data.panel == "main"], width=.65)
    triangle(zoom, full=False)
    zoom.plot([.25, 1], [0, 1], "--", c=INK, lw=1.5)
    zoom.set(xlim=(.17, 1.005), ylim=(.59, .81))
    zoom.set_title("(a) Transition region")
    # The true window is microscopic; this box marks its location only.
    zoom.add_patch(Rectangle((.2001, .6028), .035, .012, fill=False,
                             ec=INK, lw=1.2, zorder=7))
    zoom.text(.2176, .6005, "(b)", ha="center", va="top", fontsize=10,
              bbox={"facecolor": "white", "edgecolor": "none", "pad": .5}, zorder=8)
    draw_colored_rays(edge, data[data.panel == "edge"], width=.8)
    edge.plot([.2175998, .2176006], [.6087999, .6088003], c=INK, lw=2)
    edge.set(xlim=(.2175998, .2176007), ylim=(.6087999, .6088003),
             xlabel=r"$f$", ylabel=r"$b$")
    edge.set_xticks([.2176000, .2176003, .2176006])
    edge.set_yticks([.6088000, .6088001, .6088002, .6088003])
    edge.xaxis.set_major_formatter(FormatStrFormatter("%.7f"))
    edge.yaxis.set_major_formatter(FormatStrFormatter("%.7f"))
    edge.tick_params(labelsize=12)
    edge.set_title("(b) Close to the hypotenuse")
    handles = [plt.Line2D([], [], color=c, lw=2, label=s) for c, s in zip(COLORS, LABELS)] + [
        plt.Line2D([], [], color=INK, ls="--", lw=1.5, label="Depolarizing channel"),
        plt.Line2D([], [], color=INK, lw=2, label="CPTP boundary")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .005),
               ncol=2, fontsize=13, columnspacing=1.8)
    fig.subplots_adjust(left=.09, right=.98, bottom=.38, top=.90, wspace=.57)
    save(fig, "one_copy_maximizers")


def components(bands, code):
    d = bands[bands.code == code].sort_values("x0")
    return [g for _, g in d.groupby((d.x0.diff().fillna(0) > .045).cumsum())]


def fill(ax, d, color, lw=.6):
    ax.fill(np.r_[d.f_start, d.f_end.iloc[::-1]],
            np.r_[d.b_start, d.b_end.iloc[::-1]],
            facecolor=color, edgecolor=color, alpha=.8, lw=lw, zorder=3)


def draw_gain_rays(ax, data, color):
    """Draw only the positive-gain interval on each fixed parameter ray."""
    d = data[data.nu_end > data.nu_start]
    f0, b0 = ray_point(d.x0.to_numpy(), d.nu_start.to_numpy())
    f1, b1 = ray_point(d.x0.to_numpy(), d.nu_end.to_numpy())
    segments = np.stack([np.c_[f0, b0], np.c_[f1, b1]], axis=1)
    ax.add_collection(LineCollection(segments, colors=color, linewidths=.45,
                                     capstyle="butt", zorder=3))


def regions(bands):
    left, right = components(bands, "rep")
    sym, = components(bands, "rho14")
    fig, ax = plt.subplots(figsize=(10, 5.8))
    triangle(ax, full=False)
    ax.set(xlim=(.39, 1.01), ylim=(.688, .747))
    ax.set_xticks(np.arange(.4, 1.01, .1))
    ax.set_yticks(np.arange(.69, .746, .01))
    draw_gain_rays(ax, left, REP)
    draw_gain_rays(ax, right, REP)
    draw_gain_rays(ax, sym, SYM)
    ax.plot([.25, 1], [0, 1], "--", c=INK, lw=1.5)
    ax.set_title("Positive gain over the numerical one-copy optimum")
    ax.legend(handles=[plt.Line2D([], [], color=REP, lw=2, label=r"Weighted repetition, $2\leq n\leq15$"),
                       plt.Line2D([], [], color=SYM, lw=2, label=r"Fixed symmetric input $\rho_{14}$"),
                       plt.Line2D([], [], color=INK, ls="--", lw=1.5, label="Depolarizing channel"),
                       plt.Line2D([], [], color=INK, lw=2, label="CPTP boundary")],
              loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2, fontsize=13)
    fig.subplots_adjust(left=.10, right=.98, bottom=.24, top=.92)
    save(fig, "superadditivity_regions")


def compute_depolarizing_curve():
    calc = DickeBrauer()
    qs = np.unique(np.r_[np.linspace(.291025, .29144, 91), .29106, .2911])
    # At q'=0, covariance reduces the comparison to input eigenvalues;
    # unrestricted factor searches are also retained for the plotted samples.
    rows = []
    for i, qd in enumerate(qs):
        one = optimize_one_copy(1-qd, 0., starts=4, seed=7163+i)
        rows.append((qd, calc.evaluate(1-qd, 0.), one["value"]))
    curve = pd.DataFrame(rows, columns=["q_dep", "rho14_rate", "one_copy"])
    curve.to_csv(DATA / "rho14_depolarizing_curve.csv", index=False)
    def gap(qd):
        return calc.evaluate(1-qd, 0.) - one_copy_families(1-qd, 0.)["value"]
    onset = brentq(gap, .29102, .29108, xtol=1e-12)
    end = brentq(lambda qd: calc.evaluate(1-qd, 0.), .2913, .2915, xtol=1e-12)
    one_zero = brentq(lambda qd: max(one_copy_families(1-qd, 0.)["branch_values"][1:4]),
                     .29105, .29110, xtol=1e-12)
    report = {"onset_numerical_gain": onset, "one_copy_numerical_zero": one_zero,
              "rho14_rate_zero": end, "benchmarks": curve[curve.q_dep.isin([.29106, .2911])].to_dict("records")}
    (DATA / "rho14_checks.json").write_text(json.dumps(report, indent=2)+"\n")
    return curve, report


def rho14_detail(bands, recompute=False):
    curve_path, check_path = DATA / "rho14_depolarizing_curve.csv", DATA / "rho14_checks.json"
    if recompute or not (curve_path.exists() and check_path.exists()):
        curve, report = compute_depolarizing_curve()
    else:
        curve = pd.read_csv(curve_path)
        report = json.loads(check_path.read_text())
    qs = curve.q_dep.to_numpy()
    fig, (ax, rate) = plt.subplots(1, 2, figsize=(10, 4.7), gridspec_kw={"width_ratios": [1, 1.1]})
    d, = components(bands, "rho14")
    fill(ax, d, SYM)
    ax.set(xlim=(.80565, .80615), ylim=(.74090, .74140),
           xlabel=r"$f$", ylabel=r"$b$")
    # Equal units on both axes preserve the depolarizing line's slope 4/3.
    ax.set_aspect("equal", adjustable="box")
    bs = np.array(ax.get_ylim())
    ax.plot((1+3*bs)/4, bs, "--", c=INK, lw=1.5, zorder=4,
             label=r"Depolarizing: $b=(4f-1)/3$")
    ax.set_title("(a) Depolarizing-line close-up")
    ax.set_xticks([.8057, .8059, .8061])
    ax.set_yticks([.7410, .7412, .7414])
    ax.ticklabel_format(useOffset=False)
    ax.legend(loc="lower right", fontsize=10)
    point = (1-2*.2911/3, 1-8*.2911/9)
    ax.scatter(*point, marker="o", color=INK, s=18, zorder=6)
    ax.text(.80568, .74132, "Example:\n"+r"$q_{\rm dep}=0.2911$",
            fontsize=11, zorder=6)
    rate.plot(qs, curve.rho14_rate*1e5, color=SYM, label=r"$I_c(\mathcal{D}_{q_{\rm dep}}^{\otimes14},\rho_{14})/14$")
    rate.plot(qs, curve.one_copy*1e5, color=INK, label=r"Numerical $\widehat Q^{(1)}$")
    rate.fill_between(qs, curve.one_copy*1e5, curve.rho14_rate*1e5,
                      where=curve.rho14_rate>curve.one_copy, interpolate=True, color=SYM, alpha=.2)
    rate.axhline(0, color=INK, lw=.6)
    for qd in (.29106, .2911):
        y = curve.loc[curve.q_dep == qd, "rho14_rate"].iloc[0]*1e5
        rate.scatter([qd], [y], color=INK if qd == .2911 else SYM, s=18, zorder=5)
    rate.text(.29112, 2.7, "Example: "+r"$q_{\rm dep}=0.2911$", fontsize=10)
    rate.plot([report["one_copy_numerical_zero"]], [0], marker="s", color=INK,
               markersize=4, zorder=6)
    rate.text(.29108, .25, "Numerical one-copy zero\n"+r"$q_{\rm dep}\simeq0.291067236$",
              fontsize=10)
    rate.set(xlabel=r"Depolarizing noise $q_{\rm dep}$", ylabel=r"CI rate ($10^{-5}$ bits per use)",
             xlim=(qs.min(), qs.max()), ylim=(-.5, 4.5))
    rate.set_title("(b) Rates on the depolarizing ray")
    rate.ticklabel_format(useOffset=False)
    rate.set_xticks([.29105, .2912, .2914])
    rate.legend(loc="upper right", fontsize=11)
    rate.grid(False)
    fig.tight_layout(w_pad=2)
    save(fig, "rho14_region_and_rates")
    print(json.dumps(report, indent=2))


def rho14_wide(bands):
    """Inspection-only wider view of Figure 7(a), with both band endpoints."""
    d, = components(bands, "rho14")
    tips = json.loads((BUNDLE / "results/band_endpoints.json").read_text())
    fig, ax = plt.subplots(figsize=(10, 5.9))
    fill(ax, d, SYM)
    ax.set(xlim=(.772, .831), ylim=(.74047, .74140), xlabel=r"$f$", ylabel=r"$b$")
    ax.set_xticks([.775, .785, .795, .805, .815, .825])
    ax.set_yticks([.7405, .7407, .7409, .7411, .7413])
    ax.ticklabel_format(useOffset=False)
    bs = np.array(ax.get_ylim())
    ax.plot((1+3*bs)/4, bs, "--", c=INK, lw=1.5, zorder=4)
    ax.scatter(1-2*.2911/3, 1-8*.2911/9, c=INK, s=24, zorder=6)
    for name, offset, align in [("start", .0002, "left"), ("end", -.0002, "right")]:
        tip = tips["rho14_" + name]
        ax.scatter(tip["f"], tip["b"], facecolors="white", edgecolors=SYM,
                   s=28, linewidths=1.3, zorder=6)
        label = "Left endpoint" if name == "start" else "Right endpoint"
        ax.text(tip["f"]+offset, tip["b"]-.000035,
                label + "\n" + rf'$({tip["f"]:.6f},\,{tip["b"]:.6f})$',
                fontsize=12, ha=align, va="top")
    ax.set_title(r"Full gain region for $\rho_{14}$", pad=26)
    ax.text(.5, 1.018, "Vertical scale expanded to show the thin band",
            transform=ax.transAxes, fontsize=11, color="0.35", ha="center")
    ax.legend(handles=[
        Patch(facecolor=SYM, alpha=.8, label=r"$R_{14}>\widehat Q^{(1)}$"),
        plt.Line2D([], [], color=INK, ls="--", lw=1.5,
                   label=r"Depolarizing: $b=(4f-1)/3$"),
        plt.Line2D([], [], color=INK, marker="o", linestyle="none", markersize=4,
                   label=r"Example: $q_{\rm dep}=0.2911$")],
        loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2, fontsize=12)
    fig.subplots_adjust(left=.12, right=.98, bottom=.26, top=.86)
    save(fig, "rho14_zoomed_out")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        help="Write both PDFs and PNGs here, leaving draft figures untouched")
    parser.add_argument("--recompute-curve", action="store_true",
                        help="Reevaluate and cache Figure 7's depolarizing rates")
    parser.add_argument("--recompute-rays", action="store_true",
                        help="Reevaluate and cache Figure 6's one-copy ray samples")
    parser.add_argument("--figures", nargs="+", choices=["rays", "phase", "regions", "rho14", "rho14-wide"],
                        default=["rays", "phase", "regions", "rho14"])
    args = parser.parse_args()
    if args.output is not None:
        OUT = PREVIEWS = args.output.expanduser().resolve()
    for directory in (OUT, DATA, PREVIEWS):
        directory.mkdir(parents=True, exist_ok=True)
    bands = pd.read_csv(BUNDLE / "results/superadditivity_bands.csv")
    if "rays" in args.figures:
        rays()
    if "phase" in args.figures:
        phase_map(ray_phase_data(recompute=args.recompute_rays))
    if "regions" in args.figures:
        regions(bands)
    if "rho14" in args.figures:
        rho14_detail(bands, args.recompute_curve)
    if "rho14-wide" in args.figures:
        rho14_wide(bands)
    print(f"Wrote {len(args.figures)} PDF/PNG figure pairs to {OUT}")
