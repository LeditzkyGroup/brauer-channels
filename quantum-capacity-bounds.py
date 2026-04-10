import numpy as np
from scipy.optimize import linprog
from bounds_plotter import BoundsPlotter
import cvxpy as cp

### HELPERS ###
def s_minus_fb(f, b, d):
    return ((d + 1)*d*b - d*f - 1) / ((d - 1)*(d + 2))

def s_plus_fb(f, b, d):
    return ((d - 1)*d*b + d*f + (d + 2)) / ((d - 1)*(d + 2))

def s_empty_fb(f, b, d):
    return ((d - 1)*d*b + d*(d + 1) - d*f) / ((d - 1)*(d + 2))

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
    A  = d * b
    B  = d*(1 + f - 2*b) / ((d-1)*(d+2))
    C  = (1 - f) / (d - 1)
    a0 = 0.5*(B + C)
    b0 = 0.5*(B - C)
    c0 = (A - B)/d
    a  = a0
    bF = c0
    c  = b0
    return a, bF, c

def zlog2(t):
    return float(t * np.log2(t)) if t > 0 else 0.0

### BOUNDS ###
plotter = BoundsPlotter("Quantum Capacity")

def beta_reduced_lp_from_JTB_coeffs(a, bF, c, d, tol=1e-10, return_optimizer=False):
    lam_minus = a - c
    lam_plus  = a + c
    lam_empty = a + c + d * bF

    # x = [r_I, r_F, r_gamma, s]
    c_obj = np.array([0.0, 0.0, 0.0, float(d)], dtype=float)

    A = []
    rhs = []

    # r_I - r_F >= |lam_minus|
    A.append([-1.0, +1.0,  0.0,  0.0]); rhs.append(-abs(lam_minus))

    # r_I + r_F >= |lam_plus|
    A.append([-1.0, -1.0,  0.0,  0.0]); rhs.append(-abs(lam_plus))

    # r_I + r_F + d r_gamma >= |lam_empty|
    A.append([-1.0, -1.0, -float(d), 0.0]); rhs.append(-abs(lam_empty))

    # s >= |r_I - r_gamma|
    A.append([+1.0,  0.0, -1.0, -1.0]); rhs.append(0.0)
    A.append([-1.0,  0.0, +1.0, -1.0]); rhs.append(0.0)

    # s >= |r_I + r_gamma|
    A.append([+1.0,  0.0, +1.0, -1.0]); rhs.append(0.0)
    A.append([-1.0,  0.0, -1.0, -1.0]); rhs.append(0.0)

    # s >= |r_I + r_gamma + d r_F|
    A.append([+1.0, +float(d), +1.0, -1.0]); rhs.append(0.0)
    A.append([-1.0, -float(d), -1.0, -1.0]); rhs.append(0.0)

    A = np.array(A, dtype=float)
    rhs = np.array(rhs, dtype=float)

    # r_I, r_F, r_gamma free; s >= 0
    bounds = [
        (None, None),   # r_I
        (None, None),   # r_F
        (None, None),   # r_gamma
        (0.0, None),    # s
    ]

    res = linprog(c=c_obj, A_ub=A, b_ub=rhs, bounds=bounds, method="highs")

    if not res.success:
        return (np.nan, None) if return_optimizer else np.nan

    beta = res.fun

    # Numerically, beta should not dip below 1 for a channel.
    beta = max(beta, 1.0)

    if return_optimizer:
        return beta, res.x
    return beta

@plotter.register_upper(name=r"Max-Rains Information")
@np.vectorize
def solve_log2_beta_reduced(f, b, d):
    a, bF, c = coeffs_JTB_from_fb(f, b, d)
    beta = beta_reduced_lp_from_JTB_coeffs(a, bF, c, d)
    return np.log2(beta) if np.isfinite(beta) else np.nan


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

_rains_cache = {}

@plotter.register_upper(name=r"Rains Information")
@np.vectorize
def compute_rains(f, b, d):
    
    if d not in _rains_cache:
        _rains_cache[d] = build_rains_problem(d)
        
    prob, p0, p1, p2 = _rains_cache[d]

    a, b_ch, c = fb_to_choi_eigs(f, b, d)
    p0.value = a / d
    p1.value = b_ch / d
    p2.value = c / d

    prob.solve(solver=cp.CLARABEL)
    
    if prob.value is None:
        return np.nan
        
    return prob.value / np.log(2)

@plotter.register_lower(name=r"Single Letter CI")
@np.vectorize
def compute_single_letter_ci(f, b, d):
    a, b_ch, c = fb_to_choi_eigs(f, b, d)

    r_plus = d * (d + 1) // 2 - 1
    r_minus = d * (d - 1) // 2

    Ic = (zlog2(a) + r_plus * zlog2(b_ch) + r_minus * zlog2(c)) / d
    
    return max(Ic, 0.0)

### MAKE PLOTS ###
f_inputs = np.linspace(-1, 1, 100)
b_inputs = np.linspace(0, 1, 50)
d=1000

plotter.plot_winner_heatmap(f_inputs, b_inputs, d, bound_type='upper', tolerance=1e-3, filename="winner_heatmap.png")

plotter.plot_value_heatmap(f_inputs, b_inputs, d, bound_type='upper', filename="value_heatmap.png")

plotter.plot_difference_heatmap(f_inputs, b_inputs, d, filename="difference_heatmap.png")

plotter.plot_all_bounds(f_inputs, b_inputs, d)

plotter.plot_pairwise_differences(f_inputs, b_inputs, d)
