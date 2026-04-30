# Quantum Capacity Bounds

Run these:

```bash
python -m qcap.max_rains_information
python -m qcap.rains_information
python -m qcap.single_letter_ci
python -m qcap.all_bounds
```

The scripts each make one plot named `qcap_<bound>.png`. `python -m qcap.all_bounds` runs the full quantum comparison and writes `qcap_upper_winners_d3.png`, `qcap_upper_values_d3.png`, and `qcap_upper_lower_gap_d3.png` in the repo.

The qcap winner heatmap uses legend labels: `Max-Rains`, `Rains`, and `Tie`.

The quantum scripts use `capacity_bounds_plotter.py`. The quantum heatmaps remove and outline the antidegradable region.

The default grid is: `d = 3`, `f` from `-1` to `1` with `700` points, and `b` from `0` to `1` with `500` points.

For different grid sizes, edit `default_grid()` in `common.py`. 
