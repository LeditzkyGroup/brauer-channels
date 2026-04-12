import warnings

import cvxpy as cp
import numpy as np

from qcap.common import fb_to_choi_eigs, multiplicities, run_single_bound

cache = {}


def build_rains_problem(d):
    r_p, r_m = multiplicities(d)

    p0 = cp.Parameter(nonneg=True)
    p1 = cp.Parameter(nonneg=True)
    p2 = cp.Parameter(nonneg=True)

    x = cp.Variable(pos=True)
    y = cp.Variable(pos=True)
    z = cp.Variable(pos=True)

    obj = cp.rel_entr(p0, x) + r_p * cp.rel_entr(p1, y) + r_m * cp.rel_entr(p2, z)

    lam_plus = ((d - 2) * y + d * z + 2 * x) / (2 * d)
    lam_minus = ((d + 2) * y + d * z - 2 * x) / (2 * d)
    lam_0 = ((d**2 + d - 2) * y - d * (d - 1) * z + 2 * x) / (2 * d)

    constr = [r_p * lam_plus + r_m * cp.abs(lam_minus) + cp.abs(lam_0) <= 1]

    prob = cp.Problem(cp.Minimize(obj), constr)
    return prob, p0, p1, p2


def register(plotter):
    @plotter.register_upper(name="Rains Information")
    @np.vectorize
    def compute_rains(f, b, d):
        if d not in cache:
            cache[d] = build_rains_problem(d)

        prob, p0, p1, p2 = cache[d]

        a, b_ch, c = fb_to_choi_eigs(f, b, d)
        p0.value = a / d
        p1.value = b_ch / d
        p2.value = c / d

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                prob.solve(solver=cp.CLARABEL)
        except cp.error.SolverError:
            return np.nan

        if prob.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
            return np.nan

        if prob.value is None:
            return np.nan

        return prob.value / np.log(2)


def main():
    run_single_bound(register, "qcap_rains_information.png")


if __name__ == "__main__":
    main()
