import cvxpy as cp
import numpy as np
from scipy.optimize import linprog
from scipy.optimize import minimize
from bounds_plotter_old import BoundsPlotter


def s_minus_fb(f, b, d):
    return ((d + 1) * d * b - d * f - 1) / ((d - 1) * (d + 2))


def s_plus_fb(f, b, d):
    return ((d - 1) * d * b + d * f + (d + 2)) / ((d - 1) * (d + 2))


def s_empty_fb(f, b, d):
    return ((d - 1) * d * b + d * (d + 1) - d * f) / ((d - 1) * (d + 2))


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
    A = d * b
    B = d * (1 + f - 2 * b) / ((d - 1) * (d + 2))
    C = (1 - f) / (d - 1)
    a0 = 0.5 * (B + C)
    b0 = 0.5 * (B - C)
    c0 = (A - B) / d
    a = a0
    bF = c0
    c = b0
    return a, bF, c


def zlog2(t):
    return float(t * np.log2(t)) if t > 0 else 0.0


plotter = BoundsPlotter("Quantum Capacity")


def beta_reduced_lp_from_JTB_coeffs(a, bF, c, d, tol=1e-10, return_optimizer=False):
    lam_minus = a - c
    lam_plus = a + c
    lam_empty = a + c + d * bF

    c_obj = np.array([0.0, 0.0, 0.0, float(d)], dtype=float)

    A = []
    rhs = []

    A.append([-1.0, +1.0, 0.0, 0.0])
    rhs.append(-abs(lam_minus))

    A.append([-1.0, -1.0, 0.0, 0.0])
    rhs.append(-abs(lam_plus))

    A.append([-1.0, -1.0, -float(d), 0.0])
    rhs.append(-abs(lam_empty))

    A.append([+1.0, 0.0, -1.0, -1.0])
    rhs.append(0.0)
    A.append([-1.0, 0.0, +1.0, -1.0])
    rhs.append(0.0)

    A.append([+1.0, 0.0, +1.0, -1.0])
    rhs.append(0.0)
    A.append([-1.0, 0.0, -1.0, -1.0])
    rhs.append(0.0)

    A.append([+1.0, +float(d), +1.0, -1.0])
    rhs.append(0.0)
    A.append([-1.0, -float(d), -1.0, -1.0])
    rhs.append(0.0)

    A = np.array(A, dtype=float)
    rhs = np.array(rhs, dtype=float)

    bounds = [
        (None, None),
        (None, None),
        (None, None),
        (0.0, None),
    ]

    res = linprog(c=c_obj, A_ub=A, b_ub=rhs, bounds=bounds, method="highs")

    if not res.success:
        return (np.nan, None) if return_optimizer else np.nan

    beta = res.fun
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


def _map_f_b_to_mu_0(f, b, d):
    if not np.isclose(f, b*d, atol=1e-9): return np.nan
        
    mu_0_sq = f * d - 1.0
    
    if not (0.0 <= mu_0_sq <= 1.0): return np.nan
        
    return np.sqrt(mu_0_sq)

def _generate_platypus_kraus(mu_list, d):
    K_list = []
    # The sum runs from k = 0 to d-2 (which is d-1 total operators)
    for k in range(d - 1):
        O_k = np.zeros((d, d), dtype=complex)
        
        O_k[k, 0] = mu_list[k]            # mu_k |k>_b<0|_a
        O_k[d - 1, k + 1] = 1.0           # 1.0 |d-1>_b<k+1|_a
        
        K_list.append(O_k)
    return K_list

def mad_kraus_from_fb(f, b, d, tol=1e-12):
    n = d - 1
    q = d * f - 1.0
    r = d * np.sqrt(b) - 1.0

    if q < -tol or q > n + tol:
        return None

    q = float(np.clip(q, 0.0, n))
    m = int(np.floor(q))
    rmin = m + np.sqrt(max(q - m, 0.0))
    rmax = np.sqrt(n * q)

    if r < rmin - 1e-9 or r > rmax + 1e-9:
        return None

    if q <= tol:
        z = np.zeros(n)
    else:
        k = int(np.floor(r * r / q + tol))
        if k >= n:
            z = np.full(n, r / n)
        else:
            Delta = np.sqrt(max(k * ((k + 1) * q - r * r), 0.0))
            a = (k * r + Delta) / (k * (k + 1))
            c = (r - Delta) / (k + 1)
            z = np.array([a] * k + [c] + [0.0] * (n - k - 1), dtype=float)

    z = np.sort(z)[::-1]
    xi = 1.0 - z**2

    K0 = np.zeros((d, d), dtype=complex)
    K0[0, 0] = 1.0
    K0[1:, 1:] = np.diag(z)

    kraus = [K0]

    for j in range(1, d):
        if xi[j - 1] <= tol:
            continue
        amp = np.sqrt(xi[j - 1] / j)   # uniform branching over i=0,...,j-1
        for i in range(j):
            K = np.zeros((d, d), dtype=complex)
            K[i, j] = amp
            kraus.append(K)

    return kraus

def _coherent_info_at_rho(rho, K_list, tol=1e-12):
    def von_neumann_entropy(state):
        evals = np.linalg.eigvalsh(state)
        evals = evals[evals > tol]
        return -np.sum(evals * np.log2(evals))

    rho_out = sum(K @ rho @ K.conj().T for K in K_list)
    S_out = von_neumann_entropy(rho_out)

    dE = len(K_list)
    rho_env = np.zeros((dE, dE), dtype=complex)
    for i in range(dE):
        for j in range(dE):
            rho_env[i, j] = np.trace(K_list[i] @ rho @ K_list[j].conj().T)

    S_env = von_neumann_entropy(rho_env)
    return float((S_out - S_env).real)


def _theta_to_rho(theta, d):
    Xr = theta[:d*d].reshape(d, d)
    Xi = theta[d*d:].reshape(d, d)
    X = Xr + 1j * Xi
    rho = X @ X.conj().T
    tr = np.trace(rho).real
    if tr <= 1e-15:
        return np.eye(d, dtype=complex) / d
    return rho / tr


def _matrix_to_theta(X):
    return np.concatenate([X.real.ravel(), X.imag.ravel()])


def _maximize_coherent_info(K_list, n_starts=16, seed=0):
    d = K_list[0].shape[0]
    rng = np.random.default_rng(seed)

    starts = [np.eye(d, dtype=complex)]
    for i in range(d):
        X = np.zeros((d, d), dtype=complex)
        X[i, i] = 1.0
        starts.append(X)

    while len(starts) < n_starts:
        X = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        starts.append(X)

    best = -np.inf
    best_rho = None

    for X0 in starts:
        theta0 = _matrix_to_theta(X0)

        res = minimize(
            lambda th: -_coherent_info_at_rho(_theta_to_rho(th, d), K_list),
            theta0,
            method="L-BFGS-B",
        )

        val = -res.fun if np.isfinite(res.fun) else -np.inf
        if val > best:
            best = val
            best_rho = _theta_to_rho(res.x, d)

    return max(0.0, best)

# TODO: some bug in platypus, but doesn't matter too much because it's all in antideg region anyway
@plotter.register_upper(name=r"Additive Extensions Platypus")
@np.vectorize
def compute_additive_extensions_platypus(f, b, d):
    mu_0 = _map_f_b_to_mu_0(f, b, d)
    if np.isnan(mu_0): 
        return np.nan
        
    mu_0_sq = mu_0**2
    mu_list = np.zeros(d - 1)
    mu_list[0] = mu_0
    
    remaining_prob = (1.0 - mu_0_sq) / (d - 2)
    mu_list[1:] = np.sqrt(remaining_prob)
        
    K_list = _generate_platypus_kraus(mu_list, d)

    coherent_info = _maximize_coherent_info(K_list)

    return coherent_info


@plotter.register_upper(name=r"Additive Extensions MAD")
@np.vectorize
def compute_additive_extensions_mad(f, b, d):
        
    K_list = mad_kraus_from_fb(f, b, d)
    
    if K_list is None:
        return np.nan

    coherent_info = _maximize_coherent_info(K_list)

    return coherent_info

f_inputs = np.linspace(-1, 1, 199)
b_inputs = np.linspace(0, 1, 100)
d = 3

plotter.plot_winner_heatmap(f_inputs, b_inputs, d, bound_type="upper", tolerance=1e-3, filename="winner_heatmap.png")
plotter.plot_value_heatmap(f_inputs, b_inputs, d, bound_type="upper", filename="value_heatmap.png")
plotter.plot_difference_heatmap(f_inputs, b_inputs, d, filename="difference_heatmap.png")
plotter.plot_all_bounds(f_inputs, b_inputs, d)
plotter.plot_pairwise_differences(f_inputs, b_inputs, d)
