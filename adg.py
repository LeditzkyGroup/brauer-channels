import math
from functools import lru_cache

import numpy as np
from scipy.spatial import ConvexHull

try:
    from .common import in_cptp
except ImportError:
    def in_cptp(f, b, tol=1e-10):
        return (
            (f >= -1 - tol)
            & (f <= 1 + tol)
            & (b >= -tol)
            & (b <= (1 + f) / 2 + tol)
        )


def antidegradable_boundary(d, num=720):
    delta = np.linspace(0, 2 * math.pi, num, endpoint=True)
    f = 1 - 1.5 * np.sin(delta) ** 2
    b = (
        np.sqrt(2 * (d + 2)) * np.cos(delta) + np.sqrt(d - 1) * np.sin(delta)
    ) ** 2 / (6 * d)
    return f, b



def antidegradable_hull_polygon(d, num=720):
    f, b = antidegradable_boundary(d, num=num)
    pts = np.column_stack([f, b])
    pts = np.vstack([pts, [[1.0, 0.0], [-1.0, 0.0]]])
    hull = ConvexHull(pts)
    polygon = pts[hull.vertices]
    return polygon, hull.equations



def _antidegradable_hull(d, num=720):
    _, equations = antidegradable_hull_polygon(d, num=num)
    return equations


def in_antidegradable_region(d, f, b, tol=1e-10):
    if not in_cptp(f, b, tol=tol):
        return False
    eqs = _antidegradable_hull(d)
    x = np.array([f, b, 1], dtype=float)
    return bool(np.all(eqs @ x <= tol))
