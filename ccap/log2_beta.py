import numpy as np
from scipy.optimize import linprog

from ccap.common import fb_to_choi_eigs, run_single_bound


def register(plotter):
    @plotter.register_upper(name=r"$\log_2(\beta)$")
    @np.vectorize
    def solve_log2_beta(f, b, d):
        a, b_ch, c = fb_to_choi_eigs(f, b, d)
        rhs_minus = c
        rhs_plus = b_ch
        rhs_varnothing = a

        constraints = []
        rhs = []

        constraints += [[-1, +1, 0, 0]]
        rhs += [-rhs_minus]
        constraints += [[-1, +1, 0, 0]]
        rhs += [+rhs_minus]

        constraints += [[-1, -1, 0, 0]]
        rhs += [-rhs_plus]
        constraints += [[-1, -1, 0, 0]]
        rhs += [+rhs_plus]

        constraints += [[-1, -1, -d, 0]]
        rhs += [-rhs_varnothing]
        constraints += [[-1, -1, -d, 0]]
        rhs += [+rhs_varnothing]

        constraints += [[+1, 0, -1, -1]]
        rhs += [0]
        constraints += [[-1, 0, +1, -1]]
        rhs += [0]
        constraints += [[+1, 0, +1, -1]]
        rhs += [0]
        constraints += [[-1, 0, -1, -1]]
        rhs += [0]
        constraints += [[+1, +d, +1, -1]]
        rhs += [0]
        constraints += [[-1, -d, -1, -1]]
        rhs += [0]

        constraints = np.array(constraints, float)
        rhs = np.array(rhs, float)
        objective = np.array([0.0, 0.0, 0.0, float(d)])

        res = linprog(c=objective, A_ub=constraints, b_ub=rhs, bounds=[(None, None)] * 4, method="highs")
        return np.log2(res.fun) if res.success else np.nan


def main():
    run_single_bound(register, "ccap_log2_beta.png")


if __name__ == "__main__":
    main()
