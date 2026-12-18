"""Build notebooks/oxford_cell_walkthrough.ipynb (run from the repo root).

    python scripts/make_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/oxford_cell_walkthrough.ipynb
"""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "oxford_cell_walkthrough.ipynb"

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# One cell, start to finish

This notebook walks through the analysis of a single cell (Cell1) from the Oxford Battery Degradation Dataset 1: a Kokam 740 mAh pouch cell (graphite / LCO-NCO) cycled at 40 °C with a drive-cycle profile, characterized every 100 cycles.

It runs on the compact data subset committed to this repo, so it needs nothing beyond `pip install -e .` from the repo root. The steps:

1. Load the data and check its quality
2. Look at the raw curves
3. Capacity fade and resistance growth
4. Incremental capacity analysis
5. DVA: which degradation modes caused the fade
6. A second cell with an anomaly: Cell2
""")

code("""
import sys
from pathlib import Path

try:
    import celldiag  # installed with pip install -e .
except ImportError:  # running from notebooks/ without installing
    sys.path.insert(0, str(Path.cwd().parent / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from celldiag import dva, features, ica, ocp, oxford

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
CELL = "Cell1"
""")

md("""
## 1. Load the data and check its quality

`oxford.load_subset()` returns `data[cell][cycle][segment]`, where each segment is a 1C charge or discharge (`C1ch`, `C1dc`) or a 40 mA pseudo-OCV charge or discharge (`OCVch`, `OCVdc`). Time is converted from the MATLAB datenums stored in the file (the dataset readme says seconds, but the values are days).

Before any analysis, `quality_flags()` lists the characterization points that should not be trusted as they are.
""")

code("""
data = oxford.load_subset()
cycles = sorted(data[CELL])
print(f"{CELL}: {len(cycles)} characterization points, cycles {cycles[0]} to {cycles[-1]}")

flags = oxford.quality_flags(data)
flags[flags.cell == CELL]
""")

md("""
Three kinds of problems show up for Cell1:

- **temp_sensor_fault** at cycle 1600: the thermocouple reads 0.52 °C while the chamber is at 40 °C.
- **off_temperature** at cycles 3500 and 3700: the pseudo-OCV tests ran near 22 °C. OCV depends on temperature, so these points are left out of OCV-based trends.
- **discontinuity** at cycles 3200 and 4500: the segment holds two runs about 6 days apart, with the capacity counter reset. `oxford.last_run()` keeps the second run.
""")

code("""
bad = set(flags[(flags.cell == CELL) & (flags.flag != "discontinuity")].cycle)
clean = [c for c in cycles if c not in bad]
print(f"Using {len(clean)} of {len(cycles)} points; skipping cycles {sorted(bad)}")
""")

md("""
## 2. The raw curves

The pseudo-OCV curves (40 mA, about C/18) are close to equilibrium, so their shape reflects the electrodes' thermodynamics. The 1C curves sit further from OCV, and the gap between the two grows as the cell's resistance grows.
""")

code("""
first, last = clean[0], clean[-1]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for cyc, color in ((first, "#1b6ca8"), (last, "#d1495b")):
    for seg, style in (("OCVch", "-"), ("C1ch", "--")):
        s = oxford.last_run(data[CELL][cyc][seg])
        ax[0].plot(s.q_mah, s.v, style, color=color, label=f"cycle {cyc}, {'pseudo-OCV' if seg == 'OCVch' else '1C'}")
    s = oxford.last_run(data[CELL][cyc]["OCVdc"])
    ax[1].plot(-s.q_mah, s.v, color=color, label=f"cycle {cyc}")
ax[0].set(xlabel="Charge passed (mAh)", ylabel="Voltage (V)", title="Charge")
ax[1].set(xlabel="Charge passed (mAh)", ylabel="Voltage (V)", title="Pseudo-OCV discharge")
ax[0].legend(frameon=False, fontsize=8)
ax[1].legend(frameon=False, fontsize=8)
fig.tight_layout()
""")

md("""
## 3. Capacity fade and resistance growth

The effective resistance comes from the voltage gap between the 1C and pseudo-OCV curves at half capacity, divided by the difference in current (0.70 A), averaged over charge and discharge. It lumps ohmic, charge-transfer and diffusion losses, so it is a trend metric rather than a pulse DCIR.
""")

code("""
rows = []
for cyc in clean:
    s = {k: oxford.last_run(v) for k, v in data[CELL][cyc].items()}
    r_ch = features.polarization_resistance(s["OCVch"].q_mah, s["OCVch"].v, s["C1ch"].q_mah, s["C1ch"].v, 0.70)
    r_dc = features.polarization_resistance(s["OCVdc"].q_mah, s["OCVdc"].v, s["C1dc"].q_mah, s["C1dc"].v, 0.70)
    rows.append({"cycle": cyc, "cap_ocv_mah": s["OCVdc"].capacity_mah, "cap_1c_mah": s["C1dc"].capacity_mah,
                 "r_eff_mohm": 1000 * np.mean([r_ch, r_dc])})
trend = pd.DataFrame(rows)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(trend.cycle, trend.cap_ocv_mah, ".-", label="pseudo-OCV")
ax[0].plot(trend.cycle, trend.cap_1c_mah, ".-", label="1C")
ax[0].set(xlabel="Drive cycles", ylabel="Discharge capacity (mAh)", title="Capacity fade")
ax[0].legend(frameon=False)
ax[1].plot(trend.cycle, trend.r_eff_mohm, ".-", color="0.3")
ax[1].set(xlabel="Drive cycles", ylabel="Effective resistance (mΩ)", title="Resistance growth")
fig.tight_layout()
trend.iloc[[0, -1]].round(1)
""")

md("""
## 4. Incremental capacity analysis

dQ/dV turns plateaus in the voltage curve into peaks, which makes changes in the electrodes easier to see. The curve is resampled on a 2 mV grid and smoothed with a Savitzky-Golay filter before differentiating; the choice of method and smoothing moves peak positions, so it should be stated (see Dubarry and Ansean, 2022).
""")

code("""
fig, ax = plt.subplots(figsize=(7, 4))
picks = clean[:: max(1, len(clean) // 7)]
for cyc, color in zip(picks, plt.cm.viridis(np.linspace(0, 0.9, len(picks)))):
    s = oxford.last_run(data[CELL][cyc]["OCVch"])
    v, dqdv = ica.incremental_capacity(s.q_mah / 1000, s.v, dv=0.002, window=21)
    ax.plot(v, dqdv, color=color, lw=1.2, label=f"cycle {cyc}")
ax.set(xlim=(3.4, 4.2), ylim=(0, 6), xlabel="Voltage (V)", ylabel="dQ/dV (Ah/V)", title=f"{CELL}: pseudo-OCV charge")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
""")

md("""
The main peak near 3.79 V shrinks to about a quarter of its starting height and splits in two. Splitting the charge capacity into voltage windows shows where the lost capacity came from:
""")

code("""
windows = {"A: 3.45-3.65 V": (3.45, 3.65), "B: 3.65-3.85 V": (3.65, 3.85), "C: 3.85-4.20 V": (3.85, 4.20)}
win = pd.DataFrame([
    {"cycle": cyc, **features.ic_features(oxford.last_run(data[CELL][cyc]["OCVch"]).q_mah / 1000,
                                         oxford.last_run(data[CELL][cyc]["OCVch"]).v, windows)}
    for cyc in clean
])
cap_cols = [c for c in win.columns if c.endswith("_cap_ah")]
change = 1000 * (win[cap_cols].iloc[-1] - win[cap_cols].iloc[0])
change.index = [c.replace("_cap_ah", "") for c in change.index]
change.round(0).rename("change from start (mAh)").to_frame()
""")

md("""
Most of the loss is at the low-voltage start of charge (window A) and in the main plateau (window B), with almost none at the top of charge. Early loss in window A is consistent with loss of lithium inventory. DVA can test that directly.

## 5. DVA: which degradation modes caused the fade

The full-cell pseudo-OCV is modeled as the positive electrode curve minus the negative electrode curve, each scaled by its capacity and shifted by its starting lithiation. The electrode curves come from Birkl et al. (2017), who measured half cells built from electrodes harvested from these same Kokam cells (Equation 1 and Table 5 of the paper).

Fitting the average of the pseudo-OCV charge and discharge cancels most of the hysteresis.
""")

code("""
pe, ne = ocp.birkl2017_pe(), ocp.birkl2017_ne()

def fit_point(cell, cyc):
    ch, dc = (oxford.last_run(data[cell][cyc][k]) for k in ("OCVch", "OCVdc"))
    q, v = dva.average_charge_discharge(ch.q_mah / 1000, ch.v, dc.q_mah / 1000, dc.v)
    return q, v, dva.fit_dva_multistart(q, v, u_pos=pe, u_neg=ne)

q, v, ref = fit_point(CELL, 0)
model = dva.full_cell_voltage(q, ref.c_pos_ah, ref.c_neg_ah, ref.x0, ref.y0, pe, ne)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(1000 * q, v, color="0.2", label="measured")
ax[0].plot(1000 * q, model, "--", color="#d1495b", label="model")
ax[0].set(xlabel="Capacity (mAh)", ylabel="Voltage (V)", title="Start-of-test fit")
ax[0].legend(frameon=False)
ax[1].plot(1000 * q, 1000 * (model - v), color="0.3")
ax[1].axhline(0, color="0.7", lw=0.5)
ax[1].set(xlabel="Capacity (mAh)", ylabel="Model minus measured (mV)", title=f"Residual, RMSE {1000 * ref.rmse_v:.1f} mV")
fig.tight_layout()
print(f"N/P ratio {ref.np_ratio:.2f}, positive {1000 * ref.c_pos_ah:.0f} mAh, negative {1000 * ref.c_neg_ah:.0f} mAh")
""")

md("""
The fit follows the curve to about 10 mV. The remaining error sits around the graphite staging transitions and likely comes from the reference half cells being coin cells measured at 30 °C, while this pouch cell ran at 40 °C. An N/P ratio of about 1.04 is physically reasonable.

Now fit every clean point and express the change against the first one:
""")

code("""
modes = []
for cyc in clean:
    _, _, r = fit_point(CELL, cyc)
    modes.append({"cycle": cyc, "rmse_mv": 1000 * r.rmse_v, **dva.degradation_modes(ref, r)})
modes = pd.DataFrame(modes)

fig, ax = plt.subplots(figsize=(7, 4))
for col, color in (("LLI", "#1b6ca8"), ("LAM_PE", "#d1495b"), ("LAM_NE", "#3c9d5d")):
    ax.plot(modes.cycle, 100 * modes[col], ".-", color=color, label=col)
ax.plot(trend.cycle, 100 * (1 - trend.cap_ocv_mah / trend.cap_ocv_mah.iloc[0]), "k:", label="capacity loss")
ax.axhline(0, color="0.7", lw=0.5)
ax.set(xlabel="Drive cycles", ylabel="Loss (%)", title=f"{CELL}: degradation modes")
ax.legend(frameon=False)
fig.tight_layout()
modes.iloc[[0, len(modes) // 2, -1]].round(3)
""")

md("""
- **Loss of lithium inventory (LLI)** dominates and tracks the capacity loss closely.
- **Loss of positive electrode active material (LAM_PE)** grows steadily, to about 14%.
- **Loss of negative electrode active material (LAM_NE)** stays near zero. This fit cannot resolve a few percent of LAM_NE, so "near zero" means "too small to detect here".

Birkl's thesis analyzed the same cells with a Bayesian version of this method and reports the same picture: LLI tracking capacity loss, LAM_PE second, and only a few percent of LAM_NE late in life.

## 6. A second cell with an anomaly: Cell2

Cell2's resistance jumps at cycle 5000 and stays high. Comparing 1C and pseudo-OCV capacity at that step separates "cannot deliver the capacity at rate" from "the capacity is gone".
""")

code("""
rows = []
for cyc in (4600, 4800, 5000, 5100, 5200):
    s = {k: oxford.last_run(v) for k, v in data["Cell2"][cyc].items()}
    r = np.mean([
        features.polarization_resistance(s["OCVch"].q_mah, s["OCVch"].v, s["C1ch"].q_mah, s["C1ch"].v, 0.70),
        features.polarization_resistance(s["OCVdc"].q_mah, s["OCVdc"].v, s["C1dc"].q_mah, s["C1dc"].v, 0.70),
    ])
    _, _, fit = fit_point("Cell2", cyc)
    rows.append({"cycle": cyc, "r_eff_mohm": 1000 * r, "cap_1c_mah": s["C1dc"].capacity_mah,
                 "cap_ocv_mah": s["OCVdc"].capacity_mah, "LAM_PE_vs_start": 1 - fit.c_pos_ah / fit_point("Cell2", 0)[2].c_pos_ah})
pd.DataFrame(rows).round(3)
""")

md("""
At cycle 5000, resistance rises by about 30 mΩ and 1C capacity drops by 6%, but pseudo-OCV capacity drops by only about 1.4%, close to its normal fade. At the same point, the DVA fit shows a jump of a few percentage points in LAM_PE that the other cells do not have.

A resistance step together with a sudden loss of active material is what part of an electrode losing electrical contact would produce, for example through a degrading tab weld. This is the leading hypothesis, not a conclusion: a CT scan of the tab region, EIS (an ohmic shift would point to a contact or weld), or a teardown would confirm or rule it out.

## Where to go next

- `examples/oxford_report.py` runs this analysis for all 8 cells and writes the figures in the README.
- `src/celldiag/` holds the reusable pieces: `oxford` (loading and quality checks), `ica`, `features`, `dva` and `ocp`.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
OUT.parent.mkdir(exist_ok=True)
nbf.write(nb, OUT)
print(f"Wrote {OUT}")
