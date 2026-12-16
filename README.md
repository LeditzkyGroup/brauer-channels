# On the capacities of orthogonally covariant quantum channels

This repository contains the numerical code and data for the paper

> S. Bhalerao, M. Bhatia, and F. Leditzky,
> [*On the capacities of orthogonally covariant quantum channels*](https://arxiv.org/abs/2612.25015v1).

The paper studies *Brauer channels*, the quantum channels on `C^d` that are
covariant under the orthogonal group `O(d)`. The code here produces the figures
and Table 1 of the paper and holds the fourteen-qutrit input state used in
Section 6.

Each top-level folder corresponds to one section of the paper.

## Contents

- [Layout](#layout)
- [Setup](#setup)
- [Coordinates](#coordinates)
- [Reproducing the figures and Table 1](#reproducing-the-figures-and-table-1)
- [Section by section](#section-by-section)
- [The fourteen-qutrit state](#the-fourteen-qutrit-state)

## Layout

```
.
├── README.md
├── requirements.txt
├── adg.py                        shared: antidegradable region of Brauer channels
├── capacity_bounds_plotter.py    shared: grid evaluation and heat-map plotting class
│
├── parametrization/              Section 3: Brauer channels and their CPTP region
├── output_norms/                 Section 4: output p-norms and additivity
├── ccap/                         Section 5: upper bounds on the classical capacity
├── qcap_lower_bounds/            Section 6: lower bounds on the quantum capacity
│   ├── scripts/                  figure generator and plot style
│   ├── data/                     cached ray samples and depolarizing rates
│   └── numerics/
│       ├── python/               evaluators, optimizers, rho14_coefficients.csv
│       ├── results/              scans, gain-band endpoints and summaries
│       └── tests/                numerical checks
├── qcap/                         Section 7: upper bounds on the quantum capacity
├── zero_capacity/                Section 8: zero quantum and private capacity
│
└── figures/                      generated figures, one subfolder per section
```

`ccap/`, `qcap/` and `qcap_lower_bounds/` have their own README with more detail.

## Setup

Run the following commands from the repository root. The calculations were
verified with Python 3.11.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` pins the versions used for the paper: NumPy, SciPy,
Matplotlib, CVXPY (with the CLARABEL solver, used for the Rains information),
pandas and Numba (both only needed in `qcap_lower_bounds/`).

Run every command below from the repository root, with the virtual environment
active. The scripts in `parametrization/`, `output_norms/`, `ccap/` and `qcap/`
are run as modules (`python -m folder.script`, without `.py`), because several of
them import each other and the shared files `adg.py` and
`capacity_bounds_plotter.py` from the root.

## Coordinates

All scripts use the `(f, b)` coordinates of the paper. Writing `rho = J(Phi)/d`
for the normalized Choi state of a Brauer channel `Phi`,

- `f = tr(rho F)`, where `F` is the swap operator, and
- `b = tr(rho psi+)`, the overlap with the maximally entangled state.

In these coordinates

| Object | Description |
|---|---|
| CPTP region | the triangle `-1 <= f <= 1`, `0 <= b <= (1 + f)/2` |
| Identity channel | `(f, b) = (1, 1)` |
| Entanglement-breaking region | `f >= 0`, `b <= 1/d` |
| Depolarizing channels (`d = 3`) | the segment `b = (4f - 1)/3` from `(1/4, 0)` to `(1, 1)` |
| Antidegradable region | computed in `adg.py` |

The decomposition of the Choi state into the three `O(d)`-invariant projectors is

```
rho = b Pi_0 + (1 + f - 2b)/((d-1)(d+2)) Pi_+ + (1 - f)/(d(d-1)) Pi_-
```

For qutrits the channel acts as `Phi(X) = p X + q X^T + t tr(X) 1` with

```
p = (12b - f - 1)/10,   q = (4f - 3b - 1)/10,   t = (4 - 3b - f)/10.
```

Conversions for general `d` are in `ccap/common.py`
(`fb_to_channel_parameters`, `fb_to_choi_eigs`). The lower-bound code also uses
ray coordinates `(x0, nu)`, where `(f, b) = (1 - (1 - x0) nu, 1 - nu)` moves from
the identity at `nu = 0` to the base point `(x0, 0)` at `nu = 1`
(`ray_point` in `qcap_lower_bounds/numerics/python/brauer_core.py`).

## Reproducing the figures and Table 1

The commands below regenerate all nine figures and Table 1. Figures 6 and 7
use cached data by default. The classical comparison uses the POSIX `fork`
method for multiprocessing.

```bash
python -m parametrization.rk_subregion_adg                      # Figure 1
python -m output_norms.ghz_table --check                        # Table 1 (printed)
python -m output_norms.renyi2_regions                           # Figure 2
python -m output_norms.moe_regions --check                      # Figure 3
python -m ccap.paper_figures                                    # Figures 4 and 5
python qcap_lower_bounds/scripts/plot_qcap_lower_bound.py \
  --figures phase regions                                       # Figures 6 and 7
python -m qcap.brauer_upper_bounds --check                      # Figure 8
python zero_capacity/zero_capacity_convexity.py                 # Figure 9
```

Every figure is written to `figures/<section>/`. Table 1 is printed to the
terminal. The second column of the next table gives the file name of the figure
in the paper's `plots/` folder.

| Paper | File in the paper | Command | Output | Time |
|---|---|---|---|---|
| Figure 1: two-parameter Werner-Holevo family inside the CPTP region | `parametrization/rk_inside_full_fb_d3.png` | `python -m parametrization.rk_subregion_adg` | `figures/parametrization/rk_inside_full_fb_d3.png` | seconds |
| Table 1: violations of multiplicativity for GHZ inputs | (typeset in the paper) | `python -m output_norms.ghz_table` | printed | under 1 min |
| Figure 2: regions of multiplicativity of the output 2-norm | `renyi-2-entropy/fg_dierckx_in_brauer_fb_d3.png` | `python -m output_norms.renyi2_regions` | `figures/output_norms/renyi2_regions_d3.png` | seconds |
| Figure 3: regions of strong additivity of the minimum output entropy | `renyi-2-entropy/moe_additivity_regions_d3.png` | `python -m output_norms.moe_regions` | `figures/output_norms/moe_additivity_regions_d3.png` | seconds |
| Figure 4: gap between the best upper bound and the Holevo information | `classical-cap/ccap_upper_holevo_gap_d3_eacc.png` | `python -m ccap.paper_figures` | `figures/ccap/ccap_upper_holevo_gap_d3_eacc.png` | about 3 min for both |
| Figure 5: which upper bound on the classical capacity is strongest | `classical-cap/ccap_upper_winners_d3_eacc.png` | same command | `figures/ccap/ccap_upper_winners_d3_eacc.png` | |
| Figure 6: best single-copy input | `quantum-cap/one_copy_maximizers.png` | `python qcap_lower_bounds/scripts/plot_qcap_lower_bound.py --figures phase` | `figures/qcap_lower_bounds/one_copy_maximizers.{png,pdf}` | under 1 min for both |
| Figure 7: superadditivity regions | `quantum-cap/superadditivity_regions.png` | `python qcap_lower_bounds/scripts/plot_qcap_lower_bound.py --figures regions` | `figures/qcap_lower_bounds/superadditivity_regions.{png,pdf}` | |
| Figure 8: which upper bound on the quantum capacity is strongest | `quantum-cap/brauer_qcap_d3_bound.png` | `python -m qcap.brauer_upper_bounds --check` | `figures/qcap/brauer_upper_bounds/brauer_bound_regions_corrected.{png,pdf}` | about 2.5 min |
| Figure 9: zero-capacity region | `zero-cap-region/zhu-wang-0-qcap-pcap.png` | `python zero_capacity/zero_capacity_convexity.py` | `figures/zero_capacity/zero_capacity_convexity_d3.png` | seconds |

Notes on these commands:

- Figures 6 and 7 are drawn from the cached data in `qcap_lower_bounds/data/`
  and `qcap_lower_bounds/numerics/results/`. Recomputing that data is described
  in `qcap_lower_bounds/README.md` and takes much longer.
- The Figure 8 command also writes a value plot, a `validation.json` and two
  `.npz` files with the numerical arrays to the same folder. The grid file
  `brauer_upper_bounds_grid.npz` is about 43 MB and is listed in `.gitignore`.
- For a quick look at Figure 8, use `--grid 401 --mad-grid 101`.
- `--check` in the Table 1 command first compares the closed-form spectrum with
  a dense diagonalization. It can be left out.

## Section by section

### Section 3: `parametrization/`

- `rk_subregion_adg.py` draws the full CPTP triangle, the antidegradable region,
  the two-parameter Werner-Holevo family studied in earlier work and the
  entanglement-breaking region `f >= 0`, `b <= 1/d`. This is the figure in the
  paper.
- `adg.py` (repository root) computes the antidegradable region: its curved
  boundary, its convex hull as a polygon, and a membership test. It is shared
  with `qcap/`.

### Section 4: `output_norms/`

- `ghz_table.py` computes Table 1. For the generalized Werner-Holevo channel
  `W_alpha` and the `n`-partite GHZ input it uses the closed-form output spectrum
  of Section 4.2.1 and compares the output `p`-norm with the `n`-th power of the
  one-copy maximum. It prints, for `d = 3` and `n = 2, 3, 4`, the smallest `p`
  with a violation at `alpha = 1` (searched up to `p = 200`) and the threshold
  `alpha*` for `p = 5, 10, 20`. The entry for `n = 2`, `p = 5` is the root
  `alpha* = 0.98775` quoted in Section 4.2. It also prints the smallest `p` for
  `n = 2` and `d = 4, 5`, quoted below the table. The script's `alpha` and `p`
  correspond to the paper's channel parameter `s` and norm order `alpha`.
- `renyi2_regions.py` draws Figure 2. It shades the parts of the CPTP triangle
  where multiplicativity of the output 2-norm was already known from the
  criteria of Dierckx et al. and of Fukuda and Gour, and the part where neither
  criterion applies.
- `moe_regions.py` draws Figure 3: the entanglement-breaking region, the
  depolarizing and generalized Werner-Holevo channels, and the triangle of
  channels `p' id + q' T + (1 - p' - q') Delta` with `p', q' >= 0` and
  `p' + q' <= 2/(d+2)` that are not entanglement breaking. Section 4.4 proves
  strong additivity on the entanglement-breaking region, the depolarizing line
  and the triangle. The generalized Werner-Holevo line is shown for context. For `d = 3` the
  triangle has the vertices `(1/2, 1/3)`, `(1, 1/3)` and `(3/5, 7/15)`. With
  `--check` the script also verifies, at random points of the triangle, the
  decomposition into a depolarizing and an entanglement-breaking channel that
  the proof uses.

### Section 5: `ccap/`

One module per bound, each exposing a `register(plotter)` function:

| Module | Bound |
|---|---|
| `log2_beta.py` | SDP bound `C_beta`, reduced to a four-variable linear program |
| `log2_zeta.py` | SDP bound `C_zeta`, also as a linear program |
| `fukuda_gour.py` | Fukuda-Gour bound for unital channels |
| `approx_entanglement_breaking.py` | approximate entanglement-breaking bound |
| `approx_covariance.py` | approximate covariance bound (depolarizing approximator) |
| `entanglement_assisted.py` | entanglement-assisted classical capacity `C_EA` |
| `additivity.py` | region where `C` equals the Holevo information (Section 4.4) |
| `common.py` | coordinate conversions, the Holevo information, grid and plot drivers |

`python -m ccap.paper_figures` evaluates all of them once on a `1001 x 651`
grid for `d = 3`, in parallel, and writes the two figures of the paper. It also
prints where `C_EA` is the strongest bound. The `--no-lp` option skips
`C_beta` and `C_zeta`. Neither wins on this grid. Figure 5 uses the separate
legend in the paper.

In the gap plot the difference is zero on the region where the minimum output
entropy is strongly additive, because there the classical capacity equals the
Holevo information. This region is the entanglement-breaking rectangle together
with the triangle of Figure 3, and its outline is drawn in black
(`additivity_region_vertices` in `ccap/additivity.py`). The winner plot compares
the upper bounds outside this region and hatches the triangle.

To plot the beta bound alone, run `python -m ccap.log2_beta`. It saves
`figures/ccap/ccap_log2_beta.png`. The grid and dimension for these plots are
set by `default_grid()` in `ccap/common.py`.

### Section 6: `qcap_lower_bounds/`

Lower bounds on the quantum capacity of qutrit Brauer channels:

- the single-copy coherent information, optimized numerically over input states
  along rays from the identity channel,
- weighted repetition codes on up to 15 copies, and
- a fixed permutation-invariant state on fourteen qutrits.

`scripts/plot_qcap_lower_bound.py` draws the figures from cached data in `data/`
and `numerics/results/`, so it does not repeat the optimizations. The cached data
can be recomputed with `numerics/python/refine_regions.py` and the
`--recompute-rays --recompute-curve` flags. The broader exploratory scan is
`numerics/python/scan_triangle.py`. See `qcap_lower_bounds/README.md` for the
full set of commands and `numerics/tests/test_brauer_bundle.py` for the checks.

The one-copy search provides numerical evidence for the optimum.
Values of at most `1e-9` bits are treated as zero in the figures, and the space
between neighbouring rays is not sampled.

### Section 7: `qcap/`

- `brauer_upper_bounds.py` is a standalone qutrit implementation. It evaluates
  the Rains bound from its closed form and a sampled partial
  convex roof over multi-level amplitude damping and dephasing Choi states, and
  writes the winner plot used in the paper together with a value plot, the
  numerical arrays and a `validation.json`. The defaults are a `2001 x 2001`
  grid. Use `--grid 401 --mad-grid 101` for a quick run. The finite convex roof is
  a valid upper bound, but it is not the unrestricted infimum.
- `rains_information.py` supplies the independent CVXPY problem used by
  `--check` to validate the analytic Rains bound.

### Section 8: `zero_capacity/`

- `zero_capacity_convexity.py` draws Figure 9: the qutrit CPTP triangle, the
  antidegradable region, the Zhu-Wang point `(f, b) = (0, 1/2)` on the
  hypotenuse (the noisy Werner-Holevo line), and the convex hull of the two,
  which is the zero-capacity region obtained by convexity. The red dashed line
  is the segment `1/2 <= x <= 4/7` of the noisy Werner-Holevo family. The plot
  is zoomed to `-0.15 <= f <= 0.15`, `0.42 <= b <= 0.55`. Use `--output FILE`
  to write somewhere else.

## The fourteen-qutrit state

The state `rho_14` of Section 6 is defined by

```
qcap_lower_bounds/numerics/python/rho14_coefficients.csv
```

- One row per Dicke weight `w = 0, ..., 14`. The basis vectors are the
  normalized Dicke states of fourteen qutrits supported on the levels `0` and `1`.
- Columns `v0_real, v0_imag` and `v1_real, v1_imag` hold the complex coefficients
  `c_{a,w}` of the two codewords `a = 0, 1`.
- The two columns are orthogonal and each has squared norm `1/2`, so
  `rho_14 = V V^dagger` with `V` the `15 x 2` coefficient matrix.

The loader is `state14()` in `qcap_lower_bounds/numerics/python/dicke_brauer.py`.
It re-orthonormalizes the rounded decimal coefficients with a QR decomposition
before use. The class
`DickeBrauer` in `dicke_brauer.py` evaluates the coherent information of this
state for a given Brauer channel.
