import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
import os

for d in [3, 4, 5,6,7,10,30,50,100,500,1000,10000,20000,50000,100000,200000,500000,1000000]:
    N = 1001

    x = np.linspace(-1, 1, N)     # x = lambda2/d
    y = np.linspace(0, 1, N)      # y = lambda1/d^2
    X, Y = np.meshgrid(x, y)

    a = d * Y
    b = d * (1 + X - 2*Y) / ((d - 1) * (d + 2))
    c = (1 - X) / (d - 1)

    def zlog2(t):
        out = np.zeros_like(t)
        m = t > 0
        out[m] = np.log2(t[m])
        return out

    r_plus = d*(d+1)//2 - 1
    r_minus = d*(d-1)//2

    Ic = (a*zlog2(a) + r_plus*b*zlog2(b) + r_minus*c*zlog2(c)) / d
    mask = (X >= 2*Y - 1) & (X <= 1) & (X >= -1) & (Y >= 0) & (Y <= 1)
    Ic = np.where(mask, Ic, np.nan)
    Ic = np.maximum(Ic, 0)

    plt.figure(figsize=(7.2, 5.2))
    im = plt.imshow(
        Ic, origin='lower',
        extent=[x.min(), x.max(), y.min(), y.max()],
        aspect='auto',
        cmap='GnBu'
    )
    plt.colorbar(im, label=r'Coherent information')
    plt.xlabel(r'$x=\lambda_2/d$')
    plt.ylabel(r'$y=\lambda_1/d^2$')
    plt.title(f'CI at max. mixed state (d={d})')
    plt.tight_layout()

    def brauer12_boundary_xy(d, num=720):
        delta = np.linspace(0, 2*np.pi, num, endpoint=True)
        f = 1 - 1.5*np.sin(delta)**2
        b = ((np.sqrt(2*(d+2))*np.cos(delta) + np.sqrt(d-1)*np.sin(delta))**2) / (6*d)
        return f, b

    f_bdry, b_bdry = brauer12_boundary_xy(d)
    pts = np.column_stack([f_bdry, b_bdry])
    pts = np.vstack([pts, [1, 0], [-1, 0]])

    hull = ConvexHull(pts)
    idx = hull.vertices
    hx = np.r_[pts[idx, 0], pts[idx[0], 0]]
    hy = np.r_[pts[idx, 1], pts[idx[0], 1]]

    plt.plot(hx, hy, color="k", linewidth=2, label="Antidegradable region boundary")
    # legend on top left
    plt.legend(loc="upper left")

    os.makedirs("plots/single_copy_ci", exist_ok=True)
    plt.savefig(f"plots/single_copy_ci/single_letter_ci_brauer_{d}.png", dpi=300)

