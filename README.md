# Tipping points in vaccination systems

Simulation code and figures for *"Tipping points in vaccination systems: bistability,
irreversibility and early-warning signals"* (submitted to *Journal of the Royal Society
Interface*).

A reversible-state agent-based model of socially driven vaccination: individuals update
their vaccination status by a stochastic best response to a local social field on an
adaptively rewiring social layer, coupled to an independent SIS disease process on a
separate fixed network. The code reproduces the bistability/metastability results, the
early-warning-signal analysis, the topology and parameter robustness sweeps, the
mean-field bifurcation theory, and the metastable escape-time scaling.

> Author and affiliation details are omitted here for double-blind review and will be
> added on acceptance.

## Requirements

```
pip install -r requirements.txt
```

Python 3.10+ with NumPy, SciPy, NetworkX, Matplotlib, Pillow.

## Reproducing the figures

All experiments and figures are driven by `reversible_analysis.py`. Simulation scale is
set by the `PRESET` variable at the top of the file (`"QUICK"`, `"VALIDATE"`,
`"STANDARD"`, `"PUBLICATION"`); the manuscript uses `"PUBLICATION"`.

Run everything (re-simulates, then plots):

```
python reversible_analysis.py
```

Run selected stages only, e.g.:

```
python reversible_analysis.py ews escape
```

Set the worker count with the `NPROC` environment variable (default: cores − 1).

### Re-plotting from cached data (no re-simulation)

The `data/` directory holds the cached experiment outputs (`e1.npz` … `eS1.npy`). Copy
them next to the script and call the figure functions directly, e.g.:

```
cp data/*.npz data/*.npy .
python -c "import reversible_analysis as R; R.fig_bistability(); R.fig_escape()"
```

## Figure map

| Manuscript | Function | File |
|---|---|---|
| Fig 1 | `fig_bistability` | `figures/fig1_bistability.png` |
| Fig 2 | `fig_hysteresis` | `figures/fig5_hysteresis.png` |
| Fig 3 | `fig_ews` | `figures/fig2_ews.png` |
| Fig 4 | `fig_network_grid` | `figures/fig3_network_grid.png` |
| Fig 5 | `fig_epidemic` | `figures/fig6_epidemic.png` |
| Fig 6 | `fig_sensitivity_full` | `figures/fig8_sensitivity_full.png` |
| Fig 7 | `fig_theory` | `figures/fig7_theory.png` |
| Fig 8 | `fig_decision_only` | `figures/fig11_decision_only.png` |
| Fig 9 | `fig_ews_noise` | `figures/fig9_ews_noise.png` |
| Fig 10 | `fig_degree` | `figures/fig10_degree.png` |
| Fig S1 | `fig_escape` | `figures/figS1_escape.png` |

## License

Released under the MIT License (see `LICENSE`).
