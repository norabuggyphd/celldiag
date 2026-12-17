# celldiag

Diagnostics for lithium-ion cell test data: cycle metrics, incremental capacity and differential voltage analysis, degradation-mode fitting, and batch outlier detection.

The goal is to go from raw cycler exports to an evidence-backed statement about *why* a cell lost capacity (loss of lithium inventory vs. loss of active material on either electrode) and *which* cells in a batch do not match the rest.

## What it does

| Module | Purpose |
| --- | --- |
| `io` | Load Arbin and Neware exports into one standard table |
| `metrics` | Per-cycle capacity, energy, Coulombic and energy efficiency, pulse DCIR |
| `ica` | dQ/dV and dV/dQ with two derivative methods, IC peak finding |
| `dva` | Fit a slow full-cell curve with two half-cell curves to get electrode capacities, lithium inventory, N/P ratio, and LLI / LAM_PE / LAM_NE |
| `outliers` | Robust (median/MAD) z-scores to flag cells that drift from their batch |
| `synthetic` | Cells with known degradation, to check the analysis before trusting it |
| `oxford` | Loader and data quality checks for the Oxford Battery Degradation Dataset 1 |

## Validation on synthetic cells

Before applying the fitter to real data, it is checked on synthetic cells where the true degradation is known. The cell below loses lithium steadily and some negative active material later in life.

![Synthetic charge, IC and DV curves](figures/synthetic_curves.png)

The DVA fit recovers the imposed losses to within 0.1 percentage point with 0.5 mV of voltage noise:

![Recovered vs. true degradation modes](figures/synthetic_modes.png)

## Results on public data

The repo includes a compact copy of the [Oxford Battery Degradation Dataset 1](https://ora.ox.ac.uk/objects/uuid:03ba4b01-cfed-46d3-9b1a-7d4a7bdf6fac): 8 Kokam 740 mAh pouch cells aged at 40 °C, with 1C and pseudo-OCV characterization every 100 cycles. See [`data/README.md`](data/README.md) for details, license and citation.

Loading it surfaced three data quality problems that `celldiag.oxford.quality_flags()` now detects: a failed thermocouple (Cell1, cycle 1600), pseudo-OCV tests run near 22 °C instead of 40 °C (all cells, cycles 3500 and 3700), and segments holding two runs with a reset capacity counter (Cell1, cycles 3200 and 4500). The published readme also gives time in seconds, but the values are MATLAB datenums in days.

*Analysis in progress: the default NMC811 cathode reference fits these lithium cobalt oxide based cells poorly (about 35 mV RMSE), so a matching cathode half-cell curve is the next step.*

## Quick start

```bash
pip install -e ".[dev]"
pytest                                   # full-file tests skip unless data/raw/ has the .mat file
python examples/synthetic_demo.py
python examples/oxford_analysis.py --cell Cell1
```

```python
from celldiag import dva, ica

v_grid, dqdv = ica.incremental_capacity(q_ah, v)   # slow charge segment
fresh = dva.fit_dva(q_fresh, v_fresh)
aged = dva.fit_dva(q_aged, v_aged)
dva.degradation_modes(fresh, aged)                  # {'LLI': ..., 'LAM_PE': ..., 'LAM_NE': ...}
```

## Method notes and limitations

- **Data quality.** ICA and DVA need near-equilibrium data: C/20 or slower, controlled temperature, and fine voltage resolution. Faster data mixes kinetic effects into the curves.
- **Reference curves.** The fit is only as good as the half-cell OCP curves. The defaults are published analytic fits for graphite and NMC811 (Chen et al., 2020). For other chemistries, use `ocp.tabulated_ocp` with measured half-cell data.
- **Silicon anodes.** Si/graphite anodes show voltage hysteresis and a sloping silicon contribution, so a single graphite reference curve is not enough. Planned: separate lithiation and delithiation reference curves and a two-component anode model.
- **Identifiability.** Some combinations of degradation modes produce similar curves. Report fit residuals, and confirm conclusions with post-mortem half cells where possible.

## References

- M. Dubarry and D. Ansean, "Best practices for incremental capacity analysis," *Front. Energy Res.* 10:1023555 (2022).
- A. Weng, J. B. Siegel and A. Stefanopoulou, "Differential voltage analysis for battery manufacturing process control," *Front. Energy Res.* 11:1087269 (2023).
- C. R. Birkl et al., "Degradation diagnostics for lithium ion cells," *J. Power Sources* 341, 373 (2017).
- C.-H. Chen et al., "Development of experimental techniques for parameterization of multi-scale lithium-ion battery models," *J. Electrochem. Soc.* 167, 080534 (2020).

## License

Code: MIT (see `LICENSE`). Data in `data/`: Open Database License 1.0 (see `data/LICENSE`).
