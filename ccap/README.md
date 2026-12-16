# Classical Capacity Bounds (Section 5)

Run from the repository root. All figures are written to `figures/ccap/`.

Generate Figures 4 and 5 together with

```bash
python -m ccap.paper_figures
```

The script evaluates the bounds once on the qutrit grid and writes both plots.

| Figure | File | What it shows |
|---|---|---|
| 4 | `ccap_upper_holevo_gap_d3_eacc.png` | Gap between the strongest upper bound and the Holevo information |
| 5 | `ccap_upper_winners_d3_eacc.png` | Strongest upper bound outside the region where the capacity is known |

The hatched triangle in Figure 5 marks the channels covered by Theorem 4.11
outside the entanglement-breaking region. The figure legend is in the paper.

The comparison includes `C_beta` and `C_zeta` by default. Neither is the
strict winner anywhere on the paper grid. For Figure 5, keep both enabled.
At `(f,b) = (0.994, 648/650)` both fall within the 0.001-bit tie tolerance
of the Fukuda-Gour bound. The faster `--no-lp` option changes that one tie
to a Fukuda-Gour win and leaves the Figure 4 gap unchanged.

Use `--out DIR` to save the plots elsewhere.

## Individual bounds

```bash
python -m ccap.log2_beta
python -m ccap.log2_zeta
python -m ccap.fukuda_gour
python -m ccap.approx_entanglement_breaking
python -m ccap.approx_covariance
python -m ccap.entanglement_assisted
```

The first command plots `C_beta` alone in `ccap_log2_beta.png`. Its linear
program uses the eigenvalues of the partially transposed Choi matrix from
Eqs. (B.4) and (B.6).

`ccap/additivity.py` defines the region where the classical capacity equals
the Holevo information. Figure 4 sets the gap to zero there and outlines it.

The default grid in `ccap/common.py` uses 1001 points in `f` from −1 to 1
and 651 points in `b` from 0 to 1, with `d = 3`.
