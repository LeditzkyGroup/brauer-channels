# Lower bounds on the quantum capacity (Section 6)

This folder contains the Python code, evaluated data, and fourteen-qutrit state
coefficients used for the lower-bound figures. The code redraws the figures from numerical
data. The paper uses the `phase` figure (single-copy maximizers) and the `regions`
figure (superadditivity regions). The other three selections are supplementary.

## Run

Use Python 3.11 or newer. Run these commands from the repository root, after
installing the packages in the top-level `requirements.txt`.

```sh
python qcap_lower_bounds/scripts/plot_qcap_lower_bound.py --figures phase regions
```

Each figure is saved as a vector PDF and a 300 dpi PNG in
`figures/qcap_lower_bounds/` (use `--output DIR` for another folder). The saved
numerical data are reused, so this does not rerun the scans.

To generate all five plots, run

```sh
python qcap_lower_bounds/scripts/plot_qcap_lower_bound.py \
  --figures rays phase rho14 regions rho14-wide
```

| Selection | Output filename | Contents |
|---|---|---|
| `rays` | `triangle_rasterization` | Supplementary: sampling downward from the identity |
| `phase` | `one_copy_maximizers` | Paper figure: best single-copy input, two panels, including the green strip near the hypotenuse |
| `rho14` | `rho14_region_and_rates` | Supplementary: local gain region and depolarizing rates of the fourteen-qutrit state |
| `regions` | `superadditivity_regions` | Paper figure: repetition-code and fourteen-qutrit gain along sampled rays |
| `rho14-wide` | `rho14_zoomed_out` | Separate wider view with both orange-region endpoints labeled |

## Recompute the numerical data

The following commands reevaluate the one-copy ray samples and depolarizing
curve and refine all three gain bands.

```sh
python qcap_lower_bounds/numerics/python/refine_regions.py
python qcap_lower_bounds/scripts/plot_qcap_lower_bound.py \
  --recompute-rays --recompute-curve \
  --figures rays phase rho14 regions rho14-wide
```

These commands replace the corresponding cached results. The refinement
uses fixed brackets for the three bands. It writes `superadditivity_bands.csv`,
which supplies Figure 7.

To repeat the broader search and rebuild the auxiliary one-copy map, run

```sh
python qcap_lower_bounds/numerics/python/scan_triangle.py
python qcap_lower_bounds/numerics/python/refine_phase_map.py
```

The scan writes its own `superadditivity_bands_coarse.csv` and preserves the
refined bands. Numerical results can vary slightly across systems. The
single-copy search gives numerical evidence for the optimum.

Run the numerical checks with

```sh
python qcap_lower_bounds/numerics/tests/test_brauer_bundle.py
```

The checks compare the repetition and symmetric-subspace evaluators against
independent implementations, verify the one-copy gradient, and reproduce the
fourteen-qutrit and repetition-code witnesses.

## Files

- `scripts/plot_qcap_lower_bound.py`: all five plots and their CLI.
- `scripts/paper_plot_style.py`: the paper's plot style, included
  locally so the code works outside the original repository.
- `data/`: the sampled one-copy rays and depolarizing rates.
- `numerics/results/`: the gain-band endpoints and numerical scans.
- `numerics/python/`: channel evaluators, optimizers, and the
  `rho14_coefficients.csv` defining the fixed input state.
- `numerics/tests/`: independent numerical checks.
