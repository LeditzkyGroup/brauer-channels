import numpy as np
import matplotlib.pyplot as plt

def E(d,i,k):
    X = np.zeros((d,d))
    X[i,k] = 1
    return X

def S(X,d):
    return (np.trace(X) * np.eye(d) - X.T) / (d-1)

# apply 2 copies of a WH channel to maximally entangled state
def S_kron_S_phi(d):
    Y = np.zeros((d*d,d*d))
    for i in range(d):
        for k in range(d):
            A = S(E(d,i,k), d)
            B = S(E(d,i,k), d)
            Y += (1/d) * np.kron(A, B)
    return Y

def schatten_p_norm_psd(A,p):
    w = np.linalg.eigvalsh(A).real
    return float(np.sum(w**p)**(1/p))

def nu_p_S(d,p):
    return (d-1)**(-(1 - 1/p))

def delta_p(d,p):
    Y = S_kron_S_phi(d)
    return np.log(schatten_p_norm_psd(Y,p)) - 2*np.log(nu_p_S(d,p))

d=3
pmin=1.05
pmax=10
n=400
ps = np.linspace(pmin, pmax, n)
vals = np.array([delta_p(d, float(p)) for p in ps])
plt.figure(figsize=(6,4))
plt.plot(ps, vals, lw=2)
plt.axhline(0, linestyle='--', linewidth=1)
plt.xlabel("p")
plt.ylabel("Delta(phi,p)")
plt.title(f"Max output pnorm d={d}")
plt.tight_layout()
plt.savefig('wh_delta.png', dpi=300)

