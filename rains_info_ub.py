
import numpy as np
import cvxpy as cp
import time
import matplotlib.pyplot as plt

def in_cptp(f, b):
    return f >= -1 and f <= 1 and b >= 0 and b <= (1 + f) / 2

def fb_to_choi_eigs(f, b, d):
    lam1 = d**2 * b
    lam2 = d * f
    a = lam1 / d
    b_ch = (d + lam2 - (2 / d) * lam1) / ((d - 1) * (d + 2))
    c = (d - lam2) / (d * (d - 1))
    return a, b_ch, c

def multiplicities(d):
    return d * (d + 1) // 2 - 1, d * (d - 1) // 2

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

def rains_info(f, b, d, prob=None, p0=None, p1=None, p2=None):
    if not in_cptp(f, b):
        return np.nan
    if prob is None:
        prob, p0, p1, p2 = build_rains_problem(d)

    a, b_ch, c = fb_to_choi_eigs(f, b, d)
    p0.value = a / d
    p1.value = b_ch / d
    p2.value = c / d

    prob.solve(solver=cp.CLARABEL)
    val = prob.value / np.log(2)

    return val

def rains_heatmap_data(d, res=101):

    f_vals = np.linspace(-1, 1, res)
    b_vals = np.linspace(0, 1, res)
    Z = np.full((res, res), np.nan)
    prob, p0, p1, p2 = build_rains_problem(d)
    t0 = time.time()
    n = 0
    for i, fv in enumerate(f_vals):
        for j, bv in enumerate(b_vals):
            if in_cptp(fv, bv):
                Z[j, i] = rains_info(fv, bv, d, prob, p0, p1, p2)
                n += 1
        if (i + 1) % 20 == 0:
            print(f"pts {i+1}/{res} ({time.time() - t0}s)")

    print(f"  {n} points in {time.time() - t0}s")
    return f_vals, b_vals, Z

def plot_rains_heatmap(f_vals, b_vals, Z, d, path=None):
    fig, ax = plt.subplots(figsize=(7, 6))
    vmax = np.nanmax(Z[np.isfinite(Z)]) if np.any(np.isfinite(Z)) else 1
    im = ax.pcolormesh(f_vals, b_vals, Z, cmap="viridis",vmin=0, vmax=vmax)
    fig.colorbar(im, ax=ax, label="R(N)")


    fl = np.linspace(-1, 1, 300)
    ax.plot(fl, (1 + fl) / 2, "w--", lw=0.8, alpha=0.6)

    ax.set_xlabel(r"$f = \mathrm{tr}(\rho F)$")
    ax.set_ylabel(r"$b = \mathrm{tr}(\rho B)$")
    ax.set_title(f"Rains information, $d = {d}$")
    ax.set_xlim(-1, 1)
    ax.set_ylim(0, 1)

    fig.tight_layout()

    fig.savefig(path, dpi=550, bbox_inches="tight")
    print(f"saved here: {path}")
    return fig, ax

if __name__ == "__main__":

    d = 100
    res = 101
    f_vals, b_vals, Z = rains_heatmap_data(d, res=res)
    path = f"outputs/rains_info_d{d}.png"
    plot_rains_heatmap(f_vals, b_vals, Z, d, path=path)
