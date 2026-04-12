# Quantum Capacity Bounds

Run these:

```bash
python -m qcap.max_rains_information
python -m qcap.rains_information
python -m qcap.single_letter_ci
python -m qcap.all_bounds
```

The single-bound scripts each make one plot. `python -m qcap.all_bounds` runs the full quantum comparison.

The default grid is: `d = 3`, `f` from `-1` to `1` with `100` points, and `b` from `0` to `1` with `50` points.

For different grid sizes, edit `default_grid()` in `common.py`. 