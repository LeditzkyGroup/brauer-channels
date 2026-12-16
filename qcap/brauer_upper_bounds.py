#!/usr/bin/env python3
"""Compute and plot upper bounds for qutrit Brauer channels.

Coordinates: -1 <= f <= 1 and 0 <= b <= (1 + f)/2.

The script evaluates Rains and a FINITE-SAMPLE upper
approximation to the MAD/dephasing/ADG partial convex roof. It does not compute the
unrestricted E_DA. Antidegradability is checked using the exact boundary,
not the ellipse alone. Figures use the existing capacity-plot style:
green MAD + dephasing, orange Rains, gray ties, and a viridis upper-value heatmap.

Default: 2001 x 2001 actual evaluations in (f, u), b=u*(1+f)/2.


Usage:
    python brauer_upper_bounds.py --check --out results
    python brauer_upper_bounds.py --grid 401 --mad-grid 101 --out quick_test

"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import time
import warnings

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import linprog, minimize
from scipy.spatial import ConvexHull
from scipy.special import xlogy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as patheffects
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
import matplotlib.tri as mtri

# Also support direct execution from qcap/, as shown in the usage examples.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capacity_bounds_plotter import apply_bounds_plot_style, plot_figure_size

FloatArray = NDArray[np.float64]
LN2 = float(np.log(2.0))
LOG3 = float(np.log2(3.0))
TANGENT_F = -1.0 / 7.0
TANGENT_B = 3.0 / 7.0
# Keep the earlier color palette, with the requested near-tie tolerance.
WINNER_TOLERANCE = 1e-6
MAD_COLOR = "#009E73"
RAINS_COLOR = "#E69F00"
TIE_COLOR = "#B3B3B3"

# If q=(q0,q+,q-) are the masses of a positive Brauer operator, then
# ||sigma^{T_B}||_1 = max(A @ q). These are all four sign choices for
# the two potentially negative partial-transpose eigenvalues.
A = np.array([
    [1.0, 1.0, 1.0],
    [3.0, 0.0, 0.0],
    [1.0 / 3, 1.0 / 3, 5.0 / 3],
    [7.0 / 3, -2.0 / 3, 2.0 / 3],
])


def choi_masses(f: ArrayLike, b: ArrayLike) -> FloatArray:
    """Normalized Choi masses in the order (trivial, symmetric, antisymmetric)."""
    f, b = np.broadcast_arrays(np.asarray(f, float), np.asarray(b, float))
    p = np.stack((b, (1.0 + f) / 2.0 - b, (1.0 - f) / 2.0), axis=-1)
    if not np.all(np.isfinite(p)) or np.any(p < -1e-12):
        raise ValueError("Coordinates must lie in the qutrit CPTP triangle.")
    return np.maximum(p, 0.0)


def adg_upper_boundary(f: ArrayLike) -> FloatArray:
    """Exact upper boundary of conv{ellipse, (-1,0), (1,0)}.

    For f <= -1/7 it is the CPTP hypotenuse. For f >= -1/7 it is
    the upper ellipse branch. The entire base is antidegradable.
    """
    f = np.asarray(f, float)
    if np.any(~np.isfinite(f)) or np.any((f < -1.0 - 1e-12) | (f > 1.0 + 1e-12)):
        raise ValueError("f must be in [-1,1].")
    radicand = np.maximum(10.0 * (1.0 - f) * (1.0 + 2.0 * f), 0.0)
    arc = (7.0 + 8.0 * f + 2.0 * np.sqrt(radicand)) / 27.0
    return np.where(f <= TANGENT_F, (1.0 + f) / 2.0, arc)


def is_antidegradable(f: ArrayLike, b: ArrayLike) -> NDArray[np.bool_]:
    f, b = np.broadcast_arrays(np.asarray(f, float), np.asarray(b, float))
    return ((f >= -1.0 - 1e-13) & (f <= 1.0 + 1e-13)
            & (b >= -1e-13) & (b <= adg_upper_boundary(f) + 1e-13))


def relative_entropy_masses(p: FloatArray, q: FloatArray) -> FloatArray:
    """D(p||q), allowing subnormalized q and using 0 log(0/q)=0."""
    q = np.maximum(np.asarray(q, float), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sum(xlogy(p, p) - xlogy(p, q), axis=-1) / LN2


def rains_bound(f: ArrayLike, b: ArrayLike) -> FloatArray:
    """Exact qutrit Rains reduction, evaluated without pointwise optimization.

    The feasible set is q >= 0, A q <= 1. For full-support p a maximum
    of sum p_i log(q_i) is on one of three nondominated edges or on
    one of two relevant facets. The five candidates below enumerate
    these possibilities. Boundary p are obtained by continuity.
    """
    p = choi_masses(f, b)
    p0, p1, p2 = p[..., 0], p[..., 1], p[..., 2]

    # Edge q0=1/3, q1+q2=2/3, with 0 <= q2 <= 1/2.
    ratio = np.divide(p2, p1 + p2, out=np.zeros_like(p0), where=(p1 + p2) > 0)
    q2 = np.minimum((2.0 / 3.0) * ratio, 0.5)
    q = np.stack((np.full_like(p0, 1.0 / 3), 2.0 / 3 - q2, q2), axis=-1)
    best = relative_entropy_masses(p, q)

    # Edge q2=1/2, q0+q1=1/2, with 0 <= q0 <= 1/3.
    ratio = np.divide(p0, p0 + p1, out=np.zeros_like(p0), where=(p0 + p1) > 0)
    q0 = np.minimum(0.5 * ratio, 1.0 / 3)
    q = np.stack((q0, 0.5 - q0, np.full_like(p0, 0.5)), axis=-1)
    best = np.minimum(best, relative_entropy_masses(p, q))

    # Edge q1=(11q0-3)/4, q2=3(1-q0)/4, 3/11 <= q0 <= 1/3.
    # The stationary equation is 11q0^2 - L*q0 + 3p0 = 0.
    L = 14.0 * p0 + 11.0 * p1 + 3.0 * p2
    disc = np.maximum(L * L - 132.0 * p0, 0.0)
    q0 = np.clip((L + np.sqrt(disc)) / 22.0, 3.0 / 11, 1.0 / 3)
    q = np.stack((q0, (11.0 * q0 - 3.0) / 4.0, 3.0 * (1.0 - q0) / 4.0), axis=-1)
    best = np.minimum(best, relative_entropy_masses(p, q))

    # Interior of facet (q0+q1+5q2)/3=1.
    q = p * np.array([3.0, 3.0, 3.0 / 5.0])
    feasible = np.all(q @ A.T <= 1.0 + 2e-13, axis=-1)
    candidate = relative_entropy_masses(p, q)
    best = np.where(feasible, np.minimum(best, candidate), best)

    # Interior of the trace-one facet: q=p, precisely when p is PPT.
    ppt = np.all(p @ A.T <= 1.0 + 2e-13, axis=-1)
    best = np.where(ppt, 0.0, best)
    if np.any(~np.isfinite(best)):
        raise ArithmeticError("A nonfinite Rains value was encountered.")
    return np.maximum(best, 0.0)


def mad_samples(n: int) -> FloatArray:
    """All r1<=r2 from an n x n grid in [1/2,1]^2, with coherent information."""
    r = np.linspace(0.5, 1.0, n)
    i, j = np.triu_indices(n)
    r1, r2 = r[i], r[j]
    f = (1.0 + r1 + r2) / 3.0
    b = (1.0 + np.sqrt(r1) + np.sqrt(r2)) ** 2 / 9.0
    out = np.stack(((3.0 - r1 - r2) / 3, r1 / 3, r2 / 3), axis=-1)
    env = np.stack(((1.0 + r1 + r2) / 3, (1.0 - r1) / 3, (1.0 - r2) / 3), axis=-1)
    cost = np.sum(xlogy(env, env) - xlogy(out, out), axis=-1) / LN2
    return np.column_stack((f, b, np.maximum(cost, 0.0)))


def dephasing_samples(n: int) -> FloatArray:
    """Exactly degradable dephasing Choi states at (f,b)=(1,b).

    The three orthogonal phase-error Choi vectors have probabilities
    (b,(1-b)/2,(1-b)/2), with maximally mixed receiver marginal. Their
    coherent information is log2(3)-h2(b)-(1-b). The complement depends
    only on the input diagonal, which the channel preserves, giving an
    explicit measure-and-prepare degrading map for the entire interval.
    """
    if n == 0:
        return np.empty((0, 3))
    b = np.unique(np.r_[np.linspace(0.0, 1.0, n), 1.0 / 3.0])
    probabilities = np.column_stack((b, (1.0 - b) / 2.0, (1.0 - b) / 2.0))
    cost = LOG3 + np.sum(xlogy(probabilities, probabilities), axis=-1) / LN2
    return np.column_stack((np.ones_like(b), b, np.maximum(cost, 0.0)))


def adg_arc(n: int) -> tuple[FloatArray, FloatArray]:
    """Sample the curved boundary densely at the vertical tangent f=1."""
    s = np.linspace(0.0, 1.0, n)
    f = 1.0 - (8.0 / 7.0) * s * s
    b = adg_upper_boundary(f)
    # Include the exact hypotenuse contact point. Omitting it changes the
    # convex roof on that edge, even when ellipse sampling is very dense.
    f[-1], b[-1] = TANGENT_F, TANGENT_B
    f[0], b[0] = 1.0, 5.0 / 9.0
    return f, b


@dataclass
class SampledConvexRoof:
    """Lower convex hull of MAD/dephasing points and zero-cost ADG points.

    Interpolation uses the actual lower-hull triangles, not a new Delaunay
    triangulation. Thus this evaluates the finite convex-roof LP.
    """
    points: FloatArray
    triangles: NDArray[np.int64]
    planes: FloatArray
    triangulation: mtri.Triangulation
    finder: object
    mad_grid: int
    adg_grid: int
    dephasing_grid: int = 0

    @classmethod
    def build(cls, mad_grid: int, adg_grid: int,
              dephasing_grid: int = 2001) -> "SampledConvexRoof":
        fm, bm = adg_arc(adg_grid)
        cloud = np.vstack((mad_samples(mad_grid),
                           dephasing_samples(dephasing_grid),
                           np.column_stack((fm, bm, np.zeros_like(fm))),
                           [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
        hull = ConvexHull(cloud)
        lower = hull.equations[:, 2] < -1e-10
        faces = hull.simplices[lower].copy()
        equations = hull.equations[lower]
        used = np.unique(faces)
        remap = np.full(len(cloud), -1, dtype=np.int64)
        remap[used] = np.arange(len(used))
        points = cloud[used]
        faces = remap[faces]
        # Put every projected triangle into counterclockwise order.
        p0, p1, p2 = points[faces[:, 0], :2], points[faces[:, 1], :2], points[faces[:, 2], :2]
        area2 = ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
                 - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))
        flip = area2 < 0
        faces[flip] = faces[flip][:, [0, 2, 1]]
        tri = mtri.Triangulation(points[:, 0], points[:, 1], triangles=faces)
        # Each supporting plane is z = c0*f + c1*b + c2.
        planes = -equations[:, [0, 1, 3]] / equations[:, 2, None]
        return cls(points, faces, planes, tri, tri.get_trifinder(), mad_grid, adg_grid,
                   dephasing_grid)

    def __call__(self, f: ArrayLike, b: ArrayLike) -> FloatArray:
        f, b = np.broadcast_arrays(np.asarray(f, float), np.asarray(b, float))
        shape = f.shape
        fv, bv = f.ravel(), b.ravel()
        indices = self.finder(fv, bv)
        result = np.empty_like(fv)
        found = indices >= 0
        coeff = self.planes[indices[found]]
        result[found] = coeff[:, 0] * fv[found] + coeff[:, 1] * bv[found] + coeff[:, 2]
        # The finder can miss points on the outer edges because of roundoff.
        # Evaluate the exact supporting-plane maximum only for these points.
        missing = np.flatnonzero(~found)
        for start in range(0, len(missing), 128):
            ids = missing[start:start + 128]
            vals = (self.planes[:, 0, None] * fv[ids]
                    + self.planes[:, 1, None] * bv[ids]
                    + self.planes[:, 2, None])
            result[ids] = np.max(vals, axis=0)
        return np.maximum(result.reshape(shape), 0.0)


def reference_rains(f: float, b: float) -> float:
    """Independent SLSQP solution, used for numerical validation only."""
    p = choi_masses(f, b)
    if np.all(A @ p <= 1.0 + 1e-13):
        return 0.0
    active = p > 0

    def objective(q: FloatArray) -> float:
        return float(relative_entropy_masses(p, q))

    def gradient(q: FloatArray) -> FloatArray:
        ans = np.zeros(3)
        ans[active] = -p[active] / (LN2 * q[active])
        return ans

    candidates = []
    initial = np.maximum(p / max(float(np.max(A @ p)), 1.0), 1e-10)
    initial /= max(1.0, float(np.max(A @ initial)))
    for q0 in (initial, np.full(3, 1.0 / 6), np.full(3, 0.15), np.array([0.2, 0.2, 0.4])):
        res = minimize(objective, q0, jac=gradient, method="SLSQP",
                       bounds=[(1e-10 if x > 0 else 0.0, 1.0) for x in p],
                       constraints=[{"type": "ineq", "fun": lambda q: 1.0 - A @ q,
                                     "jac": lambda q: -A}],
                       options={"ftol": 1e-14, "maxiter": 1200})
        # Check feasibility and the first-order global optimality gap.
        if np.max(A @ res.x - 1.0) > 2e-8 or not np.isfinite(res.fun):
            continue
        g = gradient(res.x)
        support = linprog(g, A_ub=A, b_ub=np.ones(4), bounds=(0.0, None), method="highs")
        if support.success and float(g @ res.x - support.fun) < 2e-7:
            candidates.append(float(res.fun))
            break
    if not candidates:
        raise RuntimeError("Reference Rains solver did not pass its optimality check.")
    return min(candidates)


def validate_legacy_rains(points: FloatArray) -> dict:
    """Compare with the previous eigenvalue-based CVXPY implementation.

    Legacy (x,y,z) are eigenvalues with multiplicities (1,5,3), whereas
    the analytic reduction uses masses q=(x,5y,3z). Use the original
    problem builder and default CLARABEL settings, including its small
    numerical errors at zero eigenvalues, without changing that code.
    """
    from qcap.common import fb_to_choi_eigs
    from qcap.rains_information import build_rains_problem

    problem, *parameters = build_rains_problem(3)
    errors = []
    for f, b in points:
        eigenvalues = np.maximum(np.asarray(fb_to_choi_eigs(f, b, 3)) / 3.0, 0.0)
        np.testing.assert_allclose(eigenvalues * [1.0, 5.0, 3.0], choi_masses(f, b), atol=2e-14)
        for parameter, value in zip(parameters, eigenvalues):
            parameter.value = float(value)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            problem.solve(solver="CLARABEL")
        if (problem.status not in {"optimal", "optimal_inaccurate"}
                or problem.value is None or not np.isfinite(problem.value)):
            raise ArithmeticError("Previous Rains implementation did not return a finite optimum.")
        errors.append(abs(float(rains_bound(f, b)) - problem.value / LN2))
    maximum_error = float(max(errors))
    if maximum_error > 5e-7:
        raise ArithmeticError("Rains disagreed with the previous CVXPY implementation.")
    return {"legacy_rains_reference_points": len(points),
            "legacy_rains_max_absolute_error": maximum_error,
            "legacy_rains_comparison_tolerance": 5e-7,
            "legacy_rains_implementation": "qcap.rains_information.build_rains_problem, default CLARABEL"}


def validate(roof: SampledConvexRoof, trials: int = 120) -> dict:
    """Independent checks of the analytic formulas and hull implementation."""
    expected = np.array([0.0, 3.0 / 7, 2.0 / 3, 5.0 / 9])
    observed = adg_upper_boundary([-1.0, TANGENT_F, 0.75, 1.0])
    np.testing.assert_allclose(observed, expected, atol=3e-15)
    assert np.all(is_antidegradable(np.linspace(-1, 1, 101), 0.0))
    assert bool(is_antidegradable(-0.5, 0.25))
    assert not bool(is_antidegradable(0.0, 0.5))
    np.testing.assert_allclose(rains_bound(1, 1), LOG3, atol=2e-14)
    np.testing.assert_allclose(roof(1, 1), LOG3, atol=1e-9)
    np.testing.assert_allclose(roof(TANGENT_F, TANGENT_B), 0.0, atol=1e-9)
    np.testing.assert_allclose(roof(0, 0.5), LOG3 / 8.0, atol=1e-9)
    # Include b=1/3 exactly, where the dephasing Choi state is separable.
    dephasing = dephasing_samples(roof.dephasing_grid)
    if len(dephasing):
        np.testing.assert_allclose(dephasing[[0, -1], 2], [LOG3 - 1.0, LOG3], atol=2e-14)
        np.testing.assert_allclose(dephasing[dephasing[:, 1] == 1.0 / 3.0, 2], 0.0, atol=2e-14)
        if np.max(roof(dephasing[:, 0], dephasing[:, 1]) - dephasing[:, 2]) > 2e-8:
            raise ArithmeticError("Convex roof exceeded a dephasing anchor cost.")

    rng = np.random.default_rng(20260919)
    points = [(-1.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 0.5),
              (-0.8, 0.08), (-0.2, 0.36), (0.8, 0.86)]
    for _ in range(trials):
        f = float(rng.uniform(-1, 1))
        b = float(rng.uniform(0, (1 + f) / 2))
        points.append((f, b))
    r_errors = []
    for f, b in points:
        r_errors.append(abs(float(rains_bound(f, b)) - reference_rains(f, b)))
    if max(r_errors) > 2e-7:
        raise ArithmeticError("Independent bound validation failed.")

    # For each test point, compare interpolation against every lower plane.
    probe = np.asarray(points)
    direct = np.max(roof.planes @ np.c_[probe, np.ones(len(probe))].T, axis=0)
    interp = roof(probe[:, 0], probe[:, 1])
    hull_error = float(np.max(np.abs(np.maximum(direct, 0) - interp)))
    if hull_error > 2e-8:
        raise ArithmeticError("Convex-hull triangle evaluation failed validation.")

    # Independent finite convex-roof LP for a few channels. Only lower-hull
    # vertices are needed, since all discarded cloud points lie above it.
    roof_lp_errors = []
    eq = np.vstack((np.ones(len(roof.points)), roof.points[:, 0], roof.points[:, 1]))
    for f, b in [(0.0, 0.5), (0.8, 0.8), (1.0, 0.8), (0.4, 0.62)]:
        lp = linprog(roof.points[:, 2], A_eq=eq, b_eq=[1.0, f, b],
                     bounds=(0.0, None), method="highs")
        if not lp.success:
            raise RuntimeError(f"Reference convex-roof LP failed: {lp.message}")
        roof_lp_errors.append(abs(float(roof(f, b)) - lp.fun))
    if max(roof_lp_errors) > 2e-7:
        raise ArithmeticError("Independent convex-roof LP validation failed.")
    return {
        **validate_legacy_rains(probe),
        "rains_reference_points": len(points),
        "rains_max_absolute_error": max(r_errors),
        "max_hull_interpolation_error": hull_error,
        "max_convex_roof_lp_error": max(roof_lp_errors),
        "antidegradable_boundary_checks": "passed",
        "dephasing_anchor_checks": "passed" if len(dephasing) else "disabled",
        "hypotenuse_check_U_DA_0_0p5": float(roof(0, 0.5)),
    }


def compute_grid(roof: SampledConvexRoof, n: int, chunk_rows: int = 48,
                 tie_tolerance: float = WINNER_TOLERANCE) -> dict:
    """Actually evaluate both bounds at every grid entry."""
    fs, us = np.linspace(-1, 1, n), np.linspace(0, 1, n)
    R = np.empty((n, n))
    E = np.empty_like(R)
    ADG = np.empty((n, n), dtype=bool)
    for start in range(0, n, chunk_rows):
        stop = min(n, start + chunk_rows)
        f = np.broadcast_to(fs[None, :], (stop - start, n))
        b = us[start:stop, None] * (1 + f) / 2
        R[start:stop] = rains_bound(f, b)
        E[start:stop] = roof(f, b)
        ADG[start:stop] = is_antidegradable(f, b)
    # The analytic ADG region, not the sampled polygon, has exact zero bound.
    # This is an extra valid constraint, not a claim of an exact continuous roof.
    E[ADG] = 0.0
    best = np.minimum(R, E)
    best[ADG] = 0.0
    if not np.all(np.isfinite(best)):
        raise ArithmeticError("Nonfinite grid value.")
    runner_up = np.maximum(R, E)
    winner_margin = np.maximum(runner_up - best, 0.0)
    # Code: 0=ADG, 1=Rains, 2=restricted convex roof, 3=tie.
    category = np.where(R <= E, 1, 2).astype(np.uint8)
    category[winner_margin <= tie_tolerance] = 3
    category[ADG] = 0
    return {"f": fs, "u": us, "rains": R,
            "restricted_convex_roof": E, "best": best,
            "antidegradable": ADG, "category": category,
            "winner_margin": winner_margin, "tie_tolerance": tie_tolerance,
            "dephasing_grid": roof.dephasing_grid}


def decorate(ax: plt.Axes) -> Line2D:
    """Overlay the ADG region and return the depolarizing-line legend handle."""
    fa, ba = adg_arc(16001)
    vertices = np.vstack(([[-1.0, 0.0], [1.0, 0.0]], np.c_[fa, ba]))
    ax.add_patch(Polygon(vertices, closed=True, facecolor="white",
                         edgecolor="none", zorder=3))
    closed = np.vstack((vertices, vertices[0]))
    ax.plot(closed[:, 0], closed[:, 1], color="black", linewidth=2.0, zorder=4)
    # The full CPTP depolarizing family has b=(4f-1)/3, from (1/4,0)
    # to the identity (1,1). A white halo keeps the dashes visible on viridis.
    depolarizing, = ax.plot([0.25, 1.0], [0.0, 1.0], color="black",
                           linestyle="--", linewidth=1.5, zorder=5,
                           label="Depolarizing",
                           path_effects=[patheffects.Stroke(linewidth=2.5, foreground="white"),
                                         patheffects.Normal()])
    ax.set(xlim=(-1, 1), ylim=(0, 1), xlabel="$f$", ylabel="$b$")
    ax.set_yticks(np.linspace(0, 1, 6))
    # Rasterize the filled contours only. Labels and boundaries remain vector.
    ax.set_rasterization_zorder(1)
    return depolarizing


def save_figure(fig: plt.Figure, basename: Path, dpi: int) -> None:
    for suffix in ("png", "pdf"):
        fig.savefig(basename.with_suffix("." + suffix), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_results(data: dict, out: Path, dpi: int) -> None:
    apply_bounds_plot_style()
    fs, us = data["f"], data["u"]
    F = np.broadcast_to(fs[None, :], data["best"].shape)
    B = us[:, None] * (1 + F) / 2
    # Plot the continuous difference, with the zero contour as the boundary.
    # This avoids interpolation of categorical labels or nearest-neighbor blocks.
    diff = data["restricted_convex_roof"] - data["rains"]
    fig, ax = plt.subplots(figsize=plot_figure_size)
    bound = max(1.0, float(np.max(np.abs(diff)))) + 1.0
    ax.contourf(F, B, diff, levels=[-bound, 0.0, bound],
                colors=[MAD_COLOR, RAINS_COLOR], antialiased=False, zorder=0)
    # Contour the numerical margin rather than interpolating category codes.
    if np.any(data["category"] == 3):
        ax.contourf(F, B, data["winner_margin"],
                    levels=[-1.0, data["tie_tolerance"]], colors=[TIE_COLOR],
                    antialiased=False, zorder=0.5)
    depolarizing = decorate(ax)
    ax.set_xticks(np.linspace(-1, 1, 9))
    roof_label = "MAD + dephasing" if data.get("dephasing_grid", 0) else "MAD Add. Ext."
    handles = [Patch(facecolor=color, edgecolor="none", label=label)
               for code, color, label in [(2, MAD_COLOR, roof_label),
                                           (1, RAINS_COLOR, "Rains")]
               if np.any(data["category"] == code)]
    handles.append(depolarizing)
    ax.legend(handles=handles, loc="upper left", framealpha=0.95)
    fig.tight_layout()
    save_figure(fig, out / "brauer_bound_regions_corrected", dpi)

    fig, ax = plt.subplots(figsize=plot_figure_size)
    norm = Normalize(vmin=0.0, vmax=LOG3)
    ax.contourf(F, B, data["best"], levels=np.linspace(0.0, LOG3 + 1e-10, 257),
                cmap="viridis", norm=norm, antialiased=False, zorder=0)
    fig.colorbar(ScalarMappable(norm=norm, cmap="viridis"), ax=ax,
                 label="Best Upper Bound Value")
    depolarizing = decorate(ax)
    ax.set(xlabel=r"$f = \mathrm{tr}(\rho F)$", ylabel=r"$b = \mathrm{tr}(\rho B)$",
           title=r"Best Quantum Capacity Upper Value ($d = 3$)")
    handles = [Line2D([0], [0], color="black", linewidth=2.0, label="ADG region"),
               depolarizing]
    ax.legend(handles=handles, loc="upper left", framealpha=0.95)
    fig.tight_layout()
    save_figure(fig, out / "brauer_bound_values_corrected", dpi)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", type=int, default=2001, help="Evaluation grid size per coordinate (default 2001).")
    parser.add_argument("--mad-grid", type=int, default=401, help="MAD sampling size per damping parameter (default 401).")
    parser.add_argument("--adg-grid", type=int, default=16001, help="Samples on the ADG curved boundary (default 16001).")
    parser.add_argument("--dephasing-grid", type=int, default=2001,
                        help="Dephasing samples in b, plus b=1/3 (default 2001; 0 disables this family).")
    parser.add_argument("--dpi", type=int, default=360, help="PNG and raster-fill resolution (default 360).")
    parser.add_argument("--tie-tolerance", type=float, default=WINNER_TOLERANCE,
                        help="Absolute winner-plot tie tolerance in bits (default 1e-6).")
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parents[1] / "figures" / "qcap" / "brauer_upper_bounds")
    parser.add_argument("--check", action="store_true", help="Run independent optimization and geometry checks.")
    parser.add_argument("--no-data", action="store_true", help="Skip writing the compressed numerical arrays.")
    args = parser.parse_args()
    if min(args.grid, args.mad_grid, args.adg_grid) < 3 or args.dpi < 72:
        parser.error("All grid sizes must be at least 3 and dpi at least 72.")
    if args.dephasing_grid != 0 and args.dephasing_grid < 3:
        parser.error("Dephasing grid must be 0 (disabled) or at least 3.")
    if not np.isfinite(args.tie_tolerance) or args.tie_tolerance < 0:
        parser.error("Tie tolerance must be finite and nonnegative.")
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print("Building the sampled MAD/dephasing/ADG convex roof...", flush=True)
    roof = SampledConvexRoof.build(args.mad_grid, args.adg_grid, args.dephasing_grid)
    print(f"  {len(roof.points):,} lower-hull vertices, {len(roof.triangles):,} facets", flush=True)
    report = validate(roof) if args.check else {"independent_checks": "not requested"}
    if args.check:
        print("Independent checks passed.", flush=True)
    print(f"Evaluating {args.grid:,} x {args.grid:,} grid entries...", flush=True)
    data = compute_grid(roof, args.grid, tie_tolerance=args.tie_tolerance)
    print("Writing both figures...", flush=True)
    plot_results(data, args.out, args.dpi)
    if not args.no_data:
        np.savez_compressed(args.out / "brauer_upper_bounds_grid.npz", **data)
    np.savez_compressed(args.out / "convex_roof_support.npz", points=roof.points,
                        triangles=roof.triangles, planes=roof.planes,
                        mad_grid=args.mad_grid, adg_grid=args.adg_grid,
                        dephasing_grid=args.dephasing_grid)
    report.update({"grid": args.grid, "evaluated_entries": args.grid ** 2,
                   "distinct_channel_points": args.grid ** 2 - args.grid + 1,
                   "mad_grid": args.mad_grid, "adg_grid": args.adg_grid,
                   "dephasing_grid": args.dephasing_grid,
                   "dephasing_anchors": len(dephasing_samples(args.dephasing_grid)),
                   "anchor_families": ["MAD", "dephasing", "ADG"] if args.dephasing_grid else ["MAD", "ADG"],
                   "tie_tolerance_bits": args.tie_tolerance,
                   "category_codes": {"0": "ADG", "1": "Rains", "2": "sampled convex roof", "3": "Tie"},
                   "identity_bound": float(data["best"][-1, -1]),
                   "elapsed_seconds": time.perf_counter() - t0,
                   "scope": "minimum of Rains and sampled degradable/ADG convex roof, with exact ADG zero region",
                   "not_computed": ["unrestricted E_DA", "continuous convex-roof infimum"],
                   "section_8_zero_region_included": False})
    (args.out / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    print(f"Saved outputs to {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
