# Classical Capacity Bounds


```bash
python -m ccap.log2_beta
python -m ccap.log2_zeta
python -m ccap.fukuda_gour
python -m ccap.approx_entanglement_breaking
python -m ccap.approx_covariance
python -m ccap.all_bounds
```

The scripts each make one plot named `ccap_<bound>.png`. `python -m ccap.all_bounds` runs the full classical comparison and writes `ccap_upper_winners_d3.png` and `value_heatmap.png` in the repo.

The default grid is: `d = 3`, `f` from `-1` to `1` with `501` points, and `b` from `0` to `1` with `251` points.

For different grid sizes, edit `default_grid()` in `common.py`. 
