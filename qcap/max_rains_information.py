import numpy as np
from scipy.optimize import linprog

from qcap.common import coeffs_JTB_from_fb, run_single_bound


def beta_reduced_lp_from_JTB_coeffs(a, b_f, c, d):
    lam_minus = a - c
    lam_plus = a + c
    lam_empty = a + c + d * b_f

    objective = np.array([0.0, 0.0, 0.0, float(d)], dtype=float)

    constraints = []
    rhs = []

    constraints.append([-1.0, +1.0, 0.0, 0.0])
    rhs.append(-abs(lam_minus))
    constraints.append([-1.0, -1.0, 0.0, 0.0])
    rhs.append(-abs(lam_plus))
    constraints.append([-1.0, -1.0, -float(d), 0.0])
    rhs.append(-abs(lam_empty))

    constraints.append([+1.0, 0.0, -1.0, -1.0])
    rhs.append(0.0)
    constraints.append([-1.0, 0.0, +1.0, -1.0])
    rhs.append(0.0)

    constraints.append([+1.0, 0.0, +1.0, -1.0])
    rhs.append(0.0)
    constraints.append([-1.0, 0.0, -1.0, -1.0])
    rhs.append(0.0)

    constraints.append([+1.0, +float(d), +1.0, -1.0])
    rhs.append(0.0)
    constraints.append([-1.0, -float(d), -1.0, -1.0])
    rhs.append(0.0)

    constraints = np.array(constraints, dtype=float)
    rhs = np.array(rhs, dtype=float)

    bounds = [
        (None, None),
        (None, None),
        (None, None),
        (0.0, None),
    ]

    res = linprog(c=objective, A_ub=constraints, b_ub=rhs, bounds=bounds, method="highs")

    if not res.success:
        return np.nan

    return max(res.fun, 1.0)


def register(plotter):
    @plotter.register_upper(name="Max-Rains Information")
    @np.vectorize
    def solve_log2_beta_reduced(f, b, d):
        a, b_f, c = coeffs_JTB_from_fb(f, b, d)
        beta = beta_reduced_lp_from_JTB_coeffs(a, b_f, c, d)
        return np.log2(beta) if np.isfinite(beta) else np.nan


def main():
    run_single_bound(register, "qcap_max_rains_information.png")


if __name__ == "__main__":
    main()
