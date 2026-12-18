# celldiag

[![tests](https://github.com/norabuggyphd/celldiag/actions/workflows/tests.yml/badge.svg)](https://github.com/norabuggyphd/celldiag/actions/workflows/tests.yml)

Diagnostics for lithium-ion cell test data: cycle metrics, incremental capacity and differential voltage analysis, degradation-mode fitting, and batch outlier detection.

The goal is to go from raw cycler exports to an evidence-backed statement about *why* a cell lost capacity (loss of lithium inventory vs. loss of active material on either electrode) and *which* cells in a batch do not match the rest.

**New here?** Start with the [walkthrough notebook](notebooks/oxford_cell_walkthrough.ipynb), which takes one cell from raw data to degradation modes. It renders on GitHub with all outputs, so you can read it without running anything.

## What it does

| Module | Purpose |
| --- | --- |
| `io` | Load Arbin, Neware and generic time/voltage/current exports (CSV, Excel, zipped) into one standard table |
| `metrics` | Per-cycle capacity, energy, Coulombic and energy efficiency, pulse DCIR |
| `ica` | dQ/dV and dV/dQ with two derivative methods, IC peak finding |
| `dva` | Fit a slow full-cell curve with two half-cell curves to get electrode capacities, lithium inventory, N/P ratio, and LLI / LAM_PE / LAM_NE |
| `outliers` | Robust (median/MAD) z-scores to flag cells that drift from their batch |
| `synthetic` | Cells with known degradation, to check the analysis before trusting it |
| `features` | Model-free aging features: IC peaks and capacity by voltage window, effective resistance |
| `calce` | Loader and data quality checks for the CALCE INR 18650-20R low-current OCV tests |
| `oxford` | Loader and data quality checks for the Oxford Battery Degradation Dataset 1 |

## Validation on synthetic cells

Before applying the fitter to real data, it is checked on synthetic cells where the true degradation is known. The cell below loses lithium steadily and some negative active material later in life.

![Synthetic charge, IC and DV curves](figures/synthetic_curves.png)

The DVA fit recovers the imposed losses to within 0.1 percentage point with 0.5 mV of voltage noise:

![Recovered vs. true degradation modes](figures/synthetic_modes.png)

## Results on public data

The repo includes a compact copy of the [Oxford Battery Degradation Dataset 1](https://ora.ox.ac.uk/objects/uuid:03ba4b01-cfed-46d3-9b1a-7d4a7bdf6fac): 8 Kokam 740 mAh pouch cells cycled at 40 °C with a drive-cycle profile, with 1C and pseudo-OCV (40 mA) characterization every 100 cycles. See [`data/README.md`](data/README.md) for details, license and citation. Reproduce everything below with `python examples/oxford_report.py`.

### Data quality first

Loading the data surfaced problems that `celldiag.oxford.quality_flags()` now detects and the tests check:

- a failed thermocouple reading 0.52 °C (Cell1, cycle 1600)
- pseudo-OCV tests run near 22 °C instead of 40 °C (all cells, cycles 3500 and 3700), which shifts OCV curves, so these points are excluded from OCV-based trends
- segments holding two runs about 6 days apart with a reset capacity counter (Cell1, cycles 3200 and 4500)
- time stored as MATLAB datenums in days, although the dataset readme says seconds

### Capacity fade and resistance growth

![Capacity fade and resistance](figures/oxford_fade_resistance.png)

Five cells that ran past 7,700 cycles kept 74 to 80% of their initial 1C capacity. Effective resistance, taken from the voltage gap between the 1C and pseudo-OCV curves at half capacity, rose from about 48 mΩ to 84 to 90 mΩ over the same span and tracked closely across cells.

Comparing 1C and pseudo-OCV capacity at each step separates resistance changes from capacity loss (`find_events` in the report script):

| Cell | Cycle | Change | 1C capacity | Pseudo-OCV capacity | Classification |
| --- | --- | --- | --- | --- | --- |
| Cell2 | 5000 | +32 mΩ, persists | −6.2% | −1.4% | Resistance step |
| Cell2 | 7400 | +46 mΩ, recovers next test | −10.0% | −2.8% | Transient, likely test artifact |
| Cell5 | 5000 | +63 mΩ, last test | −24.7% | −16.2% | Degradation event |

At Cell2's step, the slow-rate capacity fell by about its normal per-100-cycle amount while 1C capacity fell four times as much. Most of the capacity was still there but could not be delivered at 1C, which points to a resistance change. The DVA results below add a second piece of evidence about its likely cause.

### Incremental capacity

![IC evolution](figures/oxford_ic_evolution.png)

![IC features](figures/oxford_ic_features.png)

The main charge peak (near 3.79 V) falls from about 5.3 to 1.4 to 1.6 Ah/V in every cell and splits into two features near 3.70 and 3.76 V. Splitting Cell1's charge capacity by voltage window shows where the 171 mAh it lost went:

- **window A (3.45 to 3.65 V):** −60 mAh, almost all of it in the first 5,000 cycles, then level
- **window B (3.65 to 3.85 V):** −81 mAh, steadily throughout
- **window C (3.85 to 4.20 V):** −10 mAh

Early loss at the low-voltage start of charge is consistent with loss of lithium inventory (Dubarry and Ansean, 2022), which the DVA results below confirm as the dominant mode. Window B keeps losing capacity after window A levels off, alongside steadily growing cathode active material loss in the DVA fits.

### Cell-to-cell consistency at start of test

| Metric | Range across 8 cells | Spread |
| --- | --- | --- |
| 1C discharge capacity | 727.5 to 739.1 mAh | 1.6% |
| Pseudo-OCV discharge capacity | 727.0 to 739.8 mAh | 1.8% |
| Effective resistance | 46.5 to 49.7 mΩ | 6.6% |
| Main IC peak height | 5.07 to 5.36 Ah/V | 5.4% |

The robust z-score flags Cell8 (lowest capacity) and Cell7 (lowest peak height). With 8 cells the median absolute deviation is small, so these flags reflect 1 to 2% differences rather than defects. Cell7 went on to age the slowest of all cells.

### Degradation modes from DVA

![DVA fit and degradation modes](figures/oxford_dva.png)

The DVA fit uses the electrode OCV model that [Birkl et al. (2017)](https://doi.org/10.1016/j.jpowsour.2016.12.011) parameterized on electrodes harvested from these same Kokam cells (graphite negative, LCO/NCO blend positive; Equation 1 and Table 5 of the paper, CC BY 4.0), in `ocp.birkl2017_pe` and `ocp.birkl2017_ne`. Each characterization point is fitted on the average of its pseudo-OCV charge and discharge, which cancels most of the hysteresis.

| | Cell1 | Cell2 | Cell3 | Cell4 | Cell5 | Cell6 | Cell7 | Cell8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Last clean point (cycles) | 8200 | 7700 | 8100 | 5100 | 5000 | 5000 | 8100 | 8100 |
| LLI | 24% | 24% | 23% | 21% | 27% | 21% | 20% | 23% |
| LAM_PE | 14% | 15% | 14% | 10% | 25% | 11% | 13% | 15% |
| LAM_NE | 0% | 0% | −1% | −2% | 9% | −1% | −3% | 0% |

- **Fit quality:** median RMSE 11 mV (max 16 mV), and start-of-test N/P ratios of 1.04 to 1.06, which is physically reasonable. The remaining error sits around the graphite staging transitions and likely reflects the half cells being measured as coin cells at 30 °C while these pouch cells ran at 40 °C.
- **Loss of lithium inventory dominates** and tracks the capacity fade. The two cells that reached end of life first (Cell4 and Cell6) lost lithium fastest, and Cell7, the slowest-aging cell, lost it slowest.
- **Positive electrode active material loss** grows steadily to 10 to 15%. After about 4,000 cycles it alternates by about ±2% from one characterization to the next in every cell, so differences smaller than that should not be read into.
- **Negative electrode active material loss** stays within about ±5% of zero, which is the method's resolution here. A few percent of LAM_NE would not be detected by this fit.
- **Cell5's failure** at cycle 5000 shows a large jump in all three modes, including the only clear LAM_NE (9%).

**Cross-check against the original analysis.** Birkl's thesis analyzed the same 8 cells with a Bayesian version of this method. It reports LLI tracking (and slightly exceeding) the capacity loss, cathode active material losses of about 13% in the cells that failed, and only a few percent of anode active material loss with a late onset. The results here agree on LLI and LAM_PE, and are consistent with a LAM_NE too small for this simpler fit to resolve.

**Back to Cell2.** The thesis also reports that one cell's cathode active material loss rose above the others from about cycle 5000. Here, Cell2's LAM_PE jumps by 2.4 percentage points at cycle 5000 while Cell3's barely moves, at the same point as its resistance step. Electrode material losing electrical contact, for example through a degrading tab weld, would raise resistance and remove that material's capacity at the same time. That fits both observations better than a fixture problem alone, but only a teardown or a reference-electrode measurement could confirm it.

## A second dataset: CALCE NMC 18650 at three temperatures

The same tools run on a different cell: the CALCE low-current OCV tests of a Samsung INR 18650-20R (2.0 Ah, NMC/graphite, cylindrical) at 0, 25 and 45 °C. Each test discharges at C/20 (0.1 A) from full to 2.5 V, then charges at C/20. Reproduce with `python scripts/fetch_calce.py` then `python examples/calce_temperature.py`.

The data comes from [CALCE](https://calce.umd.edu/battery-data) (cite Zheng et al., *Applied Energy* 183, 513 (2016)). The page gives no license for redistribution, so the files are not in this repository; the download script fetches them, and the tests that need them skip when they are missing.

![CALCE temperature comparison](figures/calce_temperature.png)

**Loading.** The three files come from two different cyclers: an Arbin Excel export split across two sheets (0 °C), and another tester's export with only time, mV and mA (25 and 45 °C, one of them without a step column). `io.read_arbin` and `io.read_table` load both into the same table, inferring steps from the current where needed and integrating capacity per step.

**Data quality.**

- The final C/20 charge at 25 and 45 °C stops at 4.13 to 4.15 V after about 19.5 h, apparently on a time limit, so only the 0 °C charge is complete. `calce.slow_curves()` flags this, and the tests check it.
- The 25 and 45 °C files record whole mV and mA, so dQ/dV needs a wider smoothing window (61 points on a 2 mV grid) than the Oxford data.
- The 0 and 45 °C voltages carry a small oscillation (about 0.4 mV RMS, period about 55 to 60 minutes) that shows up as evenly spaced ripples in the 0 °C IC curve. An hourly cycle like this is typical of temperature chamber control, but the files have no temperature log to confirm it.

**Results.**

| Temperature | Test date | C/20 discharge | Main IC peak | Lower IC peak |
| --- | --- | --- | --- | --- |
| 0 °C | 2016-02-24 | 1.88 Ah | 3.574 V, 6.2 Ah/V | merged into a shoulder |
| 25 °C | 2015-11-05 | 2.16 Ah | 3.588 V, 7.1 Ah/V | 3.432 V, 3.0 Ah/V |
| 45 °C | 2015-11-21 | 2.02 Ah | 3.594 V, 6.4 Ah/V | 3.426 V, 3.0 Ah/V |

- At 0 °C the main discharge peak sits 14 to 20 mV lower and the lower peak flattens into a shoulder, consistent with slower kinetics in the cold.
- At 0 °C the main IC peak is at 3.648 V on charge and 3.574 V on discharge, 74 mV apart. Curves at different temperatures, or from different cells, should be compared in the same direction.
- The 0 °C charge passes 2.05 Ah after a 1.88 Ah discharge: the cold discharge reaches 2.5 V while capacity remains. So the charge and discharge do not cover the same window and cannot be averaged into one OCV curve the way the Oxford data can.
- Capacity ranks 25 °C > 45 °C > 0 °C. A cell normally delivers at least as much at 45 °C as at 25 °C at C/20, and this order follows the test dates rather than temperature, so aging between tests is likely mixed into the comparison. A temperature study would randomize or repeat the test order.

## Quick start

```bash
pip install -e ".[dev]"
pytest                                   # full-file tests skip unless data/raw/ has the .mat file
python examples/synthetic_demo.py
python examples/oxford_report.py
jupyter notebook notebooks/oxford_cell_walkthrough.ipynb   # needs: pip install jupyter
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
- **Hysteresis and temperature.** Fitting the average of a slow charge and discharge reduces hysteresis effects. Reference curves measured at a different temperature from the cell data add a few mV of systematic error.
- **Silicon anodes.** Si/graphite anodes show voltage hysteresis and a sloping silicon contribution, so a single graphite reference curve is not enough. Planned: separate lithiation and delithiation reference curves and a two-component anode model.
- **Identifiability.** Some combinations of degradation modes produce similar curves. Report fit residuals, and confirm conclusions with post-mortem half cells where possible.

## References

- F. Zheng, Y. Xing, J. Jiang, B. Sun, J. Kim and M. Pecht, "Influence of different open circuit voltage tests on state of charge online estimation for lithium-ion batteries," *Applied Energy* 183, 513 (2016). Source of the CALCE data.
- M. Dubarry and D. Ansean, "Best practices for incremental capacity analysis," *Front. Energy Res.* 10:1023555 (2022).
- A. Weng, J. B. Siegel and A. Stefanopoulou, "Differential voltage analysis for battery manufacturing process control," *Front. Energy Res.* 11:1087269 (2023).
- C. R. Birkl et al., "Degradation diagnostics for lithium ion cells," *J. Power Sources* 341, 373 (2017). Source of the electrode OCV model parameters (CC BY 4.0).
- C. R. Birkl, "Diagnosis and Prognosis of Degradation in Lithium-Ion Batteries," PhD thesis, University of Oxford (2017).
- C.-H. Chen et al., "Development of experimental techniques for parameterization of multi-scale lithium-ion battery models," *J. Electrochem. Soc.* 167, 080534 (2020).

## License

Code: MIT (see `LICENSE`). Data in `data/`: Open Database License 1.0 (see `data/LICENSE`).
