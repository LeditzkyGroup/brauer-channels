"""Region of Brauer channels whose classical capacity is known exactly.

The minimum output entropy of a Brauer channel Phi = p' id + q' T + (1-p'-q') Delta
is strongly additive, and hence C(Phi) = chi(Phi), in the following cases
(Section 4.4 of the paper):

- Phi is entanglement breaking (f >= 0 and b <= 1/d), by Shor's theorem;
- p', q' >= 0 and p' + q' <= 2/(d+2), because Phi is then a mixture of a
  depolarizing channel and an entanglement-breaking channel with the same
  minimum output entropy. In the (f, b) coordinates these conditions read
  b >= (1+f)/(d(d+1)), b <= ((d+1)f - 1)/d and f + d b <= 2.

The union of the two regions is the polygon returned by
`additivity_region_vertices`. Registering this module with a BoundsPlotter adds
the "upper bound" that equals the Holevo information on this polygon and is
infinite elsewhere, so that the gap between the best upper bound and the Holevo
information vanishes there.

The depolarizing channels (q' = 0) are also strongly additive, by King's
theorem. They form a line, on which the approximate covariance bound is already
tight, so they are not part of the polygon.
"""
import numpy as np

from ccap.common import fb_to_channel_parameters, holevo_information_fb

NAME = "Additivity"


def additivity_region_mask(f, b, d, tol=1e-12):
    f = np.asarray(f, dtype=float)
    b = np.asarray(b, dtype=float)
    entanglement_breaking = (f >= -tol) & (b <= 1.0 / d + tol)
    pprime, qprime = fb_to_channel_parameters(f, b, d)
    mixture = (pprime >= -tol) & (qprime >= -tol) & (pprime + qprime <= 2.0 / (d + 2) + tol)
    return entanglement_breaking | mixture


def additivity_region_vertices(d):
    """Vertices of the union of the EB rectangle and the triangle above it."""
    return np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0 / d],
        [3.0 / (d + 2), (2.0 * d + 1.0) / (d * (d + 2))],
        [2.0 / (d + 1), 1.0 / d],
        [0.0, 1.0 / d],
    ])


def new_additivity_region_vertices(d):
    """The triangle of non-entanglement-breaking channels in the region."""
    return additivity_region_vertices(d)[2:5]


def register(plotter):
    @plotter.register_upper(name=NAME)
    def known_capacity(f, b, d):
        f = np.asarray(f, dtype=float)
        b = np.asarray(b, dtype=float)
        chi = np.vectorize(holevo_information_fb)(f, b, d)
        return np.where(additivity_region_mask(f, b, d), chi, np.inf)
