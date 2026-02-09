import os
import numpy as np
from scipy.optimize import linprog
import matplotlib.pyplot as plt

plt.style.use("ggplot")
plt.style.use("tableau-colorblind10")
plt.rcParams.update({
    "text.usetex": False,
    "font.family": "palatino",

    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "legend.fontsize": 16,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,

    
    "figure.figsize": (10, 6),
    "figure.dpi": 150,
    "savefig.dpi": 300,
  
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "axes.edgecolor": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "axes.titlecolor": "black",
    "text.color": "black",

    "axes.grid": False,
    "grid.color": "black",
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
})


# LP bound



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

def solve_beta_fb(f, b, d):
    a, bF, c = coeffs_JTB_from_fb(f, b, d)
    rhs_minus      = a - c
    rhs_plus       = a + c
    rhs_varnothing = a + c + d*bF

    A = []; bvec = []

    # rI - rF \geq \pm(a - c)
    A += [[-1, +1,  0,  0]]; bvec += [-rhs_minus]
    A += [[-1, +1,  0,  0]]; bvec += [+rhs_minus]
    # rI + rF \geq \pm(a + c)
    A += [[-1, -1,  0,  0]]; bvec += [-rhs_plus]
    A += [[-1, -1,  0,  0]]; bvec += [+rhs_plus]
    # rI + rF + d rG \geq \pm(a + c + d bF)
    A += [[-1, -1, -d,  0]]; bvec += [-rhs_varnothing]
    A += [[-1, -1, -d,  0]]; bvec += [+rhs_varnothing]

    # s >= |...|
    A += [[+1,  0, -1, -1]]; bvec += [0]   # s \geq  rI - rG
    A += [[-1,  0, +1, -1]]; bvec += [0]   # s \geq -rI + rG
    A += [[+1,  0, +1, -1]]; bvec += [0]   # s \geq  rI + rG
    A += [[-1,  0, -1, -1]]; bvec += [0]   # s \geq -rI - rG
    A += [[+1, +d, +1, -1]]; bvec += [0]   # s \geq  rI + rG + d rF
    A += [[-1, -d, -1, -1]]; bvec += [0]   # s \geq -rI - rG - d rF

    A = np.array(A, float)
    bvec = np.array(bvec, float)
    c_obj = np.array([0.0, 0.0, 0.0, float(d)])  # min d*s

    res = linprog(c=c_obj, A_ub=A, b_ub=bvec, bounds=[(None, None)]*4, method="highs")
    return res.fun if res.success else np.nan

def in_brauer_fb(f, b):
    return (-1.0 <= f <= 1.0) and (0.0 <= b <= 1.0) and (b <= 0.5*(f + 1.0))

# (x,y) <-> (f,b) mapping

def fb_from_xy(x, y, d):
    lam1 = (d**2) * (1.0 - x) - (d*(d-1)*(d+2)/(d + 1.0)) * y
    lam2 = d * (1.0 - 2.0*x)
    f = lam2 / d
    b = lam1 / (d**2)
    return f, b

# holevo info

def entropy_base2(eigs):
    eigs = np.asarray(eigs, dtype=float)
    eigs = np.clip(eigs, 0.0, 1.0)
    nz = eigs[eigs > 0.0]
    return -np.sum(nz * np.log2(nz))

def holevo_info_xy(x, y, d):
    xd = x / (d - 1.0)
    yd = y / (d + 1.0)

    pprime = 1.0 - x - y      # p'
    qprime = yd - xd          # q'
    t = xd + yd               # t

    if pprime * qprime >= 0:
        alpha2 = t
        alpha1 = 1.0 - (d - 1.0) * t
        eigs = np.concatenate(([alpha1], np.full(d - 1, alpha2)))
        smin = entropy_base2(eigs)
    else:
        gamma1 = 2.0 * yd
        gamma2 = 1.0 - (d - 2.0) * xd - d * yd
        gamma3 = t
        eigs = np.concatenate(([gamma1, gamma2], np.full(d - 2, gamma3)))
        smin = entropy_base2(eigs)

    if not np.isfinite(smin):
        return np.nan
    return np.log2(d) - smin


# RK bound 

def rk_bound(x, y, d):
    xd = x / (d - 1.0)
    yd = y / (d + 1.0)

    if x <= 0.5:
        if xd > yd:
            val = np.log2(d) + np.log2(1.0 - x - y + yd + xd)
        else:
            val = np.log2(d) + np.log2(1.0 - 2.0*x)
    else:
        if 2.0 > d * yd + 3.0 * x - xd:
            val = np.log2(d) + np.log2(1.0 - x - y + yd + xd)
        else:
            val = np.log2(d) + np.log2(2.0*x - 1.0)

    if (x + y <= 1.0) and (val >= 0.0):
        return val
    return np.nan

# figs with lower bound + 2 upper bounds

def make_and_save_plots(
    ds=(3, 10, 100, 1000),
    y_vals=(0, 0.2, 0.4, 0.6, 0.8),
    n=1000,
    output_dir="plots",
    filetype="png",
    dpi=200,
    show=False,
):
    os.makedirs(output_dir, exist_ok=True)
    X = np.linspace(0.0, 1.0, n)

    for d in ds:
        for y in y_vals:
            lp_curve = np.full_like(X, np.nan, dtype=float)
            rk_curve = np.full_like(X, np.nan, dtype=float)
            ho_curve = np.full_like(X, np.nan, dtype=float)

            for k, x in enumerate(X):
                # RK is defined on its own region
                rk_curve[k] = rk_bound(x, y, d)

                # LP and Holevo: compute only when (f,b) is in Brauer region
                f, b = fb_from_xy(x, y, d)
                if in_brauer_fb(f, b):
                    beta = solve_beta_fb(f, b, d)
                    lp_curve[k] = np.log2(beta) if np.isfinite(beta) and beta > 0 else np.nan
                    ho_curve[k] = holevo_info_xy(x, y, d)

            plt.figure(figsize=(7.0, 4.6))
            plt.plot(X, lp_curve, linestyle='-',  linewidth=2.0, label="LP")
            plt.plot(X, rk_curve, linestyle='-', linewidth=2, label="RK")
            plt.plot(X, ho_curve, linestyle='-.',  linewidth=2, label="Holevo", color="black")

            plt.title(f"$d={d}$, $y={y:.1f}$")
            plt.xlabel("x")
            plt.ylabel("")
            plt.ylim(bottom=0)
            plt.grid(True, alpha=0.25)
            plt.legend(frameon=False)
            plt.tight_layout()

            fname = f"d{d}_y{y:.1f}".replace(".", "p")
            path = os.path.join(output_dir, f"{fname}.{filetype}")
            plt.savefig(path, dpi=dpi, bbox_inches="tight")
            if show:
                plt.show()
            plt.close()

    print(f"Saved plots to: {os.path.abspath(output_dir)}")

make_and_save_plots()
