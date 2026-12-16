"""Entanglement-assisted classical capacity of a Brauer channel.

For an O(d)-covariant channel with Choi matrix J = a Pi_0 + b Pi_+ + c Pi_-,

    C_EA = 2 log2(d) - S(J/d)
         = log2(d) + (a log2 a + r_+ b log2 b + r_- c log2 c) / d,

with r_+ = d(d+1)/2 - 1 and r_- = d(d-1)/2. Since C <= C_EA, this is an upper
bound on the unassisted classical capacity.
"""
import numpy as np

from ccap.common import fb_to_choi_eigs, run_single_bound

NAME = "Ent.-assisted"


def xlog2x(x):
    x = np.asarray(x, dtype=float)
    safe = np.where(x > 0.0, x, 1.0)
    return np.where(x > 0.0, x * np.log2(safe), 0.0)


def entanglement_assisted_capacity(f, b, d):
    a, b_ch, c = fb_to_choi_eigs(f, b, d)
    r_plus = d * (d + 1) / 2 - 1
    r_minus = d * (d - 1) / 2
    return np.log2(d) + (xlog2x(a) + r_plus * xlog2x(b_ch) + r_minus * xlog2x(c)) / d


def register(plotter):
    @plotter.register_upper(name=NAME)
    def solve_entanglement_assisted(f, b, d):
        return entanglement_assisted_capacity(f, b, d)


def main():
    run_single_bound(register, "ccap_entanglement_assisted.png")


if __name__ == "__main__":
    main()
