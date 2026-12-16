"""GHZ inputs through n copies of a generalized Werner-Holevo channel (Table 1 of the paper).

The generalized Werner-Holevo channel on C^d is

    W_alpha(X) = c_I tr(X) I + c_T X^T,
    c_I = (d - 1 + 2 alpha)/(d^2 - 1),   c_T = (d - 1 - 2 alpha d)/(d^2 - 1),

for 0 <= alpha <= 1. Its maximum output p-norm on one copy is

    nu_p(alpha) = ((c_I + c_T)^p + (d - 1) c_I^p)^(1/p).

For the n-partite GHZ input, the output Y_{alpha,n} of n copies has the explicit
spectrum derived in Section 4.2.1 of the paper, and the GHZ input witnesses a
violation of multiplicativity iff

    ||Y_{alpha,n}||_p > nu_p(alpha)^n.

This script evaluates that test and prints

- the smallest p with a violation at alpha = 1, and
- the threshold alpha* such that a violation occurs exactly for alpha in (alpha*, 1],

for d = 3 and n = 2, 3, 4, which is Table 1. It also prints the smallest p for
n = 2 and d = 4, 5, quoted in the text below the table.

Run from the repository root:

    python -m output_norms.ghz_table            # the table
    python -m output_norms.ghz_table --check    # also compare with dense diagonalization

Only NumPy and SciPy are needed.
"""

import argparse
import itertools
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

P_MAX = 200.0          # largest p searched for a violation at alpha = 1
P_VALUES = (5.0, 10.0, 20.0)
TOL = 1e-10            # a violation means log-ratio > TOL


def coefficients(alpha, d):
    """(c_I, c_T) of the generalized Werner-Holevo channel W_alpha on C^d."""
    c_i = (d - 1 + 2 * alpha) / (d * d - 1)
    c_t = (d - 1 - 2 * alpha * d) / (d * d - 1)
    return c_i, c_t


def log_nu(alpha, d, p):
    """log of the one-copy maximum output p-norm nu_p(alpha)."""
    c_i, c_t = coefficients(alpha, d)
    return _log_p_norm([c_i + c_t, c_i], [1, d - 1], p)


def types(n, d):
    """All (m_1, ..., m_d) with m_i >= 0 and sum m_i = n."""
    for cuts in itertools.combinations(range(n + d - 1), d - 1):
        prev, m = -1, []
        for c in cuts + (n + d - 1,):
            m.append(c - prev - 1)
            prev = c
        yield tuple(m)


def ghz_spectrum(alpha, d, n):
    """Eigenvalues and multiplicities of Y_{alpha,n} = W_alpha^{(x) n}(rho_GHZ).

    For a string of type m the diagonal entry is
        D_m = (1/d) sum_i (c_I + c_T)^{m_i} c_I^{n - m_i}.
    Outside the span of the constant strings Y is diagonal, so D_m is an
    eigenvalue with multiplicity n!/prod m_i!. On the constant strings the
    eigenvalues are D_const + (d-1) c_T^n/d (once) and D_const - c_T^n/d
    (d - 1 times).
    """
    c_i, c_t = coefficients(alpha, d)
    eta = c_i + c_t
    eigs, mults = [], []
    for m in types(n, d):
        if sum(1 for x in m if x > 0) < 2:
            continue                      # constant strings, handled below
        eigs.append(sum(eta ** x * c_i ** (n - x) for x in m) / d)
        mults.append(math.factorial(n) // math.prod(math.factorial(x) for x in m))
    d_const = (eta ** n + (d - 1) * c_i ** n) / d
    eigs += [d_const + (d - 1) * c_t ** n / d, d_const - c_t ** n / d]
    mults += [1, d - 1]
    return np.array(eigs), np.array(mults)


def _log_p_norm(eigs, mults, p):
    eigs = np.clip(np.asarray(eigs, dtype=float), 0.0, None)
    mults = np.asarray(mults, dtype=float)
    keep = eigs > 0
    return logsumexp(p * np.log(eigs[keep]), b=mults[keep]) / p


def log_ratio(alpha, d, n, p):
    """log ||Y_{alpha,n}||_p - n log nu_p(alpha). Positive means a violation."""
    eigs, mults = ghz_spectrum(alpha, d, n)
    return _log_p_norm(eigs, mults, p) - n * log_nu(alpha, d, p)


def smallest_p(d, n, alpha=1.0, p_max=P_MAX, step=0.05):
    """Smallest p in (1, p_max] with a violation at the given alpha, or None."""
    grid = np.arange(1.0 + step, p_max + step / 2, step)
    values = np.array([log_ratio(alpha, d, n, p) for p in grid])
    hits = np.flatnonzero(values > TOL)
    if len(hits) == 0:
        return None
    k = hits[0]
    if k == 0:
        return grid[0]
    return brentq(lambda p: log_ratio(alpha, d, n, p), grid[k - 1], grid[k], xtol=1e-12)


def alpha_star(d, n, p, num=20001):
    """alpha* such that a violation occurs exactly for alpha in (alpha*, 1], or None.

    Returns None if there is no violation on [0, 1]. Raises if the violating set
    on the grid is not an interval ending at alpha = 1.
    """
    grid = np.linspace(0.0, 1.0, num)
    violating = np.array([log_ratio(a, d, n, p) for a in grid]) > TOL
    if not violating.any():
        return None
    first = np.flatnonzero(violating)[0]
    if not violating[first:].all():
        raise RuntimeError("violating set is not an interval ending at alpha = 1")
    return brentq(lambda a: log_ratio(a, d, n, p), grid[first - 1], grid[first], xtol=1e-14)


def dense_output(alpha, d, n):
    """Y_{alpha,n} as a d^n x d^n matrix, built from the definition of W_alpha."""
    c_i, c_t = coefficients(alpha, d)
    y = np.zeros((d ** n, d ** n))
    for i in range(d):
        for j in range(d):
            e = np.zeros((d, d))
            e[i, j] = 1.0
            w = c_i * np.trace(e) * np.eye(d) + c_t * e.T
            term = w
            for _ in range(n - 1):
                term = np.kron(term, w)
            y += term / d
    return y


def check():
    """Compare the closed-form spectrum with dense diagonalization."""
    worst = 0.0
    for d, n in [(3, 2), (3, 3), (3, 4), (3, 5), (4, 2), (4, 3), (5, 2)]:
        for alpha in (0.0, 0.2, 1 / 3, 0.7, 0.9, 1.0):
            eigs, mults = ghz_spectrum(alpha, d, n)
            closed = np.sort(np.repeat(eigs, mults))
            dense = np.linalg.eigvalsh(dense_output(alpha, d, n))
            assert len(closed) == d ** n
            worst = max(worst, np.max(np.abs(closed - dense)))
    assert worst < 1e-12, worst
    print(f"spectrum check passed: closed form vs dense diagonalization, max error {worst:.1e}")


def fmt(x, digits):
    return "-" if x is None else f"{x:.{digits}f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="compare the closed-form spectrum with dense diagonalization first")
    args = parser.parse_args()
    if args.check:
        check()
        print()

    d = 3
    print(f"Table 1: GHZ input through n copies of W_alpha, d = {d}")
    header = ["n", "smallest p at alpha=1"] + [f"alpha*, p={p:g}" for p in P_VALUES]
    print("  ".join(f"{h:>22}" if k == 1 else f"{h:>14}" for k, h in enumerate(header)))
    for n in (2, 3, 4):
        row = [str(n), fmt(smallest_p(d, n), 4)]
        row += [fmt(alpha_star(d, n, p), 5) for p in P_VALUES]
        print("  ".join(f"{c:>22}" if k == 1 else f"{c:>14}" for k, c in enumerate(row)))
    print(f"('-' means no violation for alpha in [0, 1]; "
          f"in the second column, none for 1 < p <= {P_MAX:g})")

    print()
    print("Smallest p with a violation for n = 2 at alpha = 1:")
    for dim in (3, 4, 5):
        print(f"  d = {dim}: {fmt(smallest_p(dim, 2), 4)}")


if __name__ == "__main__":
    main()
