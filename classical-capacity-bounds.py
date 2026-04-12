import numpy as np
from scipy.optimize import linprog
from bounds_plotter import BoundsPlotter

### HELPERS ###
def fb_to_choi_eigs(f, b, d):
    lam1 = d**2 * b
    lam2 = d * f
    a = lam1 / d
    b_ch = (d + lam2 - (2 / d) * lam1) / ((d - 1) * (d + 2))
    c = (d - lam2) / (d * (d - 1))
    return a, b_ch, c


def lambdas_from_fb(f_tri, b_tri, d):
    lambda1 = d**2 * b_tri
    lambda2 = d * f_tri
    return lambda1, lambda2


def channel_parameters_from_lambdas(lambda1, lambda2, d):
    pprime = ((d + 1) * lambda1 - lambda2 - d) / (d * (d+2) * (d-1))
    qprime = ((d + 1) * lambda2 - lambda1 - d) / (d * (d+2) * (d-1))
    return pprime, qprime


def fb_to_channel_parameters(f_tri, b_tri, d):
    lambda1, lambda2 = lambdas_from_fb(f_tri, b_tri, d)
    return channel_parameters_from_lambdas(lambda1, lambda2, d)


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


plotter = BoundsPlotter("Classical Capacity")


@plotter.register_upper(name=r"$\log_2(\beta)$")
@np.vectorize
def solve_log2_beta(f, b, d):
    a, b_ch, c = fb_to_choi_eigs(f, b, d)
    rhs_minus = c
    rhs_plus = b_ch
    rhs_varnothing = a

    A = []
    bvec = []

    A += [[-1, +1, 0, 0]]
    bvec += [-rhs_minus]
    A += [[-1, +1, 0, 0]]
    bvec += [+rhs_minus]
    A += [[-1, -1, 0, 0]]
    bvec += [-rhs_plus]
    A += [[-1, -1, 0, 0]]
    bvec += [+rhs_plus]
    A += [[-1, -1, -d, 0]]
    bvec += [-rhs_varnothing]
    A += [[-1, -1, -d, 0]]
    bvec += [+rhs_varnothing]

    A += [[+1, 0, -1, -1]]
    bvec += [0]
    A += [[-1, 0, +1, -1]]
    bvec += [0]
    A += [[+1, 0, +1, -1]]
    bvec += [0]
    A += [[-1, 0, -1, -1]]
    bvec += [0]
    A += [[+1, +d, +1, -1]]
    bvec += [0]
    A += [[-1, -d, -1, -1]]
    bvec += [0]

    A = np.array(A, float)
    bvec = np.array(bvec, float)
    c_obj = np.array([0.0, 0.0, 0.0, float(d)])

    res = linprog(c=c_obj, A_ub=A, b_ub=bvec, bounds=[(None, None)] * 4, method="highs")
    return np.log2(res.fun) if res.success else np.nan


@plotter.register_upper(name=r"$\log_2(\zeta)$")
@np.vectorize
def solve_log2_zeta(f, b, d):
    a, b_ch, c = fb_to_choi_eigs(f, b, d)
    rhs_minus = c
    rhs_plus = b_ch
    rhs_varnothing = a

    A = []
    bvec = []

    A += [[-1, +1, 0, 0]]
    bvec += [-rhs_minus]
    A += [[-1, -1, 0, 0]]
    bvec += [-rhs_plus]
    A += [[-1, -1, -d, 0]]
    bvec += [-rhs_varnothing]

    A += [[+1, 0, -1, -1]]
    bvec += [0]
    A += [[-1, 0, +1, -1]]
    bvec += [0]
    A += [[+1, 0, +1, -1]]
    bvec += [0]
    A += [[-1, 0, -1, -1]]
    bvec += [0]
    A += [[+1, +d, +1, -1]]
    bvec += [0]
    A += [[-1, -d, -1, -1]]
    bvec += [0]

    A = np.array(A, float)
    bvec = np.array(bvec, float)
    c_obj = np.array([0.0, 0.0, 0.0, float(d)])

    res = linprog(c=c_obj, A_ub=A, b_ub=bvec, bounds=[(None, None)] * 4, method="highs")
    return np.log2(res.fun) if res.success else np.nan


@plotter.register_upper(name="Fukuda-Gour")
@np.vectorize
def solve_unital_channel_capacity(f, b, d):
    pprime, qprime = fb_to_channel_parameters(f, b, d)
    return np.log2(1 + (d - 1) * max((pprime + qprime) ** 2, (pprime - qprime) ** 2))


@plotter.register_upper(name="Approx. EB")
@np.vectorize
def solve_approx_entanglement_breaking_bound(f, b, d):
    f_eb = max(f, 0.0)
    b_eb = min(b, 1.0 / d)
    epsilon_eb = max(-f, 0.0) / 2.0 + max(b - 1.0 / d, 0.0)
    return holevo_information_fb(f_eb, b_eb, d) + 2.0 * epsilon_eb * np.log2(d) + g(epsilon_eb)


@plotter.register_upper(name="Approx. Cov.")
@np.vectorize
def solve_approx_covariance_bound(f, b, d):
    f_dep = (d * b + 1.0) / (d + 1.0)
    epsilon_cov = abs(f - f_dep) / 2.0
    return holevo_information_fb(f_dep, b, d) + 2.0 * epsilon_cov * np.log2(d) + g(epsilon_cov)


f_inputs = np.linspace(-1, 1, 501)
b_inputs = np.linspace(0, 1, 251)
d = 3

plotter.plot_winner_heatmap(f_inputs, b_inputs, d, bound_type="upper", tolerance=1e-3, filename="winner_heatmap.png")
plotter.plot_value_heatmap(f_inputs, b_inputs, d, bound_type="upper", filename="value_heatmap.png")
plotter.plot_difference_heatmap(f_inputs, b_inputs, d, filename="difference_heatmap.png")
plotter.plot_all_bounds(f_inputs, b_inputs, d)
plotter.plot_pairwise_differences(f_inputs, b_inputs, d)
