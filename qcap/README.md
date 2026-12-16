# Quantum Capacity Upper Bounds (Section 7)

Run the following command from the repository root to regenerate Figure 8,
`figures/qcap/brauer_upper_bounds/brauer_bound_regions_corrected.png`.
The script compares the analytic Rains bound with a sampled convex roof
over MAD, dephasing and antidegradable (ADG) channels.

```bash
python -m qcap.brauer_upper_bounds --check
```

Use `--out DIR` to change the output directory. The command also saves a
value plot, PDF versions, numerical arrays, convex-roof support and
`validation.json`. The defaults are a 2001 by 2001 evaluation grid,
401 samples per MAD parameter, 2001 dephasing samples plus the exact point
`b=1/3`, and 16001 ADG boundary samples. Use `--grid 401 --mad-grid 101` for a
quicker run. The finite convex roof gives a valid upper bound. The calculation
excludes the unrestricted continuous infimum and the additional zero-capacity
region from Section 8.

Figure 8 uses green for MAD + dephasing, orange for Rains and gray for ties.
The ADG region is white with a black outline. A tie means the two bounds
are within `--tie-tolerance` bits (default `1e-6`) of each other.
Gray ties remain on the plot but have no legend entry.
The saved category codes are `0=ADG`, `1=Rains`, `2=sampled convex roof`,
and `3=Tie`. Rendering uses interpolated contours between grid points.

Both plots include the depolarizing family as a black dashed line,
`b = (4f - 1)/3`, over its full CPTP segment from `(1/4, 0)` to `(1, 1)`.

The dephasing family contributes exactly degradable Choi states at `(f,b)=(1,b)`
with cost `log2(3) - h2(b) - (1-b)`. All original MAD and zero-cost ADG anchors
remain in the combined hull. Set `--dephasing-grid 0` to recover the original
MAD/ADG construction. No reference-filtered states are included.

The `--check` option compares the Rains formula with the independent CVXPY
problem in `qcap/rains_information.py` using CLARABEL. The qutrit sector
masses `(x,5y,3z)` correspond to eigenvalues `(x,y,z)`.
