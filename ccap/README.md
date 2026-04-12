# Classical Capacity Bounds

Run these:

```bash
python -m ccap.log2_beta
python -m ccap.log2_zeta
python -m ccap.fukuda_gour
python -m ccap.approx_entanglement_breaking
python -m ccap.approx_covariance
python -m ccap.all_bounds
```

The single-bound scripts each make one plot. `python -m ccap.all_bounds` runs the full classical comparison.

The default grid is: `d = 3`, `f` from `-1` to `1` with `501` points, and `b` from `0` to `1` with `251` points.

For different grid sizes, edit `default_grid()` in `common.py`. 
