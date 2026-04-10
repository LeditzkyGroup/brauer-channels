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

### BOUNDS ###
plotter = BoundsPlotter("Classical Capacity")

@plotter.register_upper(name=r"$\log_2(\beta)$")
@np.vectorize
def solve_log2_beta(f, b, d):
    a, b_ch, c = fb_to_choi_eigs(f, b, d)
    rhs_minus      = c
    rhs_plus       = b_ch
    rhs_varnothing = a
    
    A = []; bvec = []

    # rI - rF ≥ ±(a - c)
    A += [[-1, +1,  0,  0]]; bvec += [-rhs_minus]
    A += [[-1, +1,  0,  0]]; bvec += [+rhs_minus]
    # rI + rF ≥ ±(a + c)
    A += [[-1, -1,  0,  0]]; bvec += [-rhs_plus]
    A += [[-1, -1,  0,  0]]; bvec += [+rhs_plus]
    # rI + rF + d rG ≥ ±(a + c + d bF)
    A += [[-1, -1, -d,  0]]; bvec += [-rhs_varnothing]
    A += [[-1, -1, -d,  0]]; bvec += [+rhs_varnothing]

    A += [[+1,  0, -1, -1]]; bvec += [0]   # s ≥  rI - rG
    A += [[-1,  0, +1, -1]]; bvec += [0]   # s ≥ -rI + rG
    A += [[+1,  0, +1, -1]]; bvec += [0]   # s ≥  rI + rG
    A += [[-1,  0, -1, -1]]; bvec += [0]   # s ≥ -rI - rG
    A += [[+1, +d, +1, -1]]; bvec += [0]   # s ≥  rI + rG + d rF
    A += [[-1, -d, -1, -1]]; bvec += [0]   # s ≥ -rI - rG - d rFss

    A = np.array(A, float)
    bvec = np.array(bvec, float)
    c_obj = np.array([0.0, 0.0, 0.0, float(d)])  # min d*s

    res = linprog(c=c_obj, A_ub=A, b_ub=bvec, bounds=[(None,None)]*4, method="highs")
    return np.log2(res.fun) if res.success else np.nan

@plotter.register_upper(name=r"$\log_2(\zeta)$")
@np.vectorize
def solve_log2_zeta(f, b, d):
    a, b_ch, c = fb_to_choi_eigs(f, b, d)
    rhs_minus      = c
    rhs_plus       = b_ch
    rhs_varnothing = a
    
    A = []; bvec = []

    # vI - vF >= rhs_minus
    A += [[-1, +1,  0,  0]]; bvec += [-rhs_minus]
    
    # vI + vF >= rhs_plus
    A += [[-1, -1,  0,  0]]; bvec += [-rhs_plus]
    
    # vI + vF + d vG >= rhs_varnothing
    A += [[-1, -1, -d,  0]]; bvec += [-rhs_varnothing]

    A += [[+1,  0, -1, -1]]; bvec += [0]   # s >=  vI - vG
    A += [[-1,  0, +1, -1]]; bvec += [0]   # s >= -vI + vG
    A += [[+1,  0, +1, -1]]; bvec += [0]   # s >=  vI + vG
    A += [[-1,  0, -1, -1]]; bvec += [0]   # s >= -vI - vG
    A += [[+1, +d, +1, -1]]; bvec += [0]   # s >=  vI + vG + d vF
    A += [[-1, -d, -1, -1]]; bvec += [0]   # s >= -vI - vG - d vF

    A = np.array(A, float)
    bvec = np.array(bvec, float)
    c_obj = np.array([0.0, 0.0, 0.0, float(d)])  # min d*s

    res = linprog(c=c_obj, A_ub=A, b_ub=bvec, bounds=[(None,None)]*4, method="highs")
    return np.log2(res.fun) if res.success else np.nan

@plotter.register_upper(name="Fukuda-Gour")
@np.vectorize
def solve_unital_channel_capacity(f, b, d):
    pprime, qprime = fb_to_channel_parameters(f, b, d)
    return np.log2(1 + (d-1) * max((pprime + qprime)**2,(pprime - qprime)**2))

### MAKE PLOTS ###
f_inputs = np.linspace(-1, 1, 100)
b_inputs = np.linspace(0, 1, 50)
d=50

plotter.plot_winner_heatmap(f_inputs, b_inputs, d, bound_type='upper', tolerance=1e-3, filename="winner_heatmap.png")

plotter.plot_value_heatmap(f_inputs, b_inputs, d, bound_type='upper', filename="value_heatmap.png")

plotter.plot_difference_heatmap(f_inputs, b_inputs, d, filename="difference_heatmap.png")

plotter.plot_all_bounds(f_inputs, b_inputs, d)

plotter.plot_pairwise_differences(f_inputs, b_inputs, d)