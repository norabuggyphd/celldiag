"""Demo on synthetic cells with known degradation.

Shows that the analysis recovers known LLI and LAM values before it is used on
real data. Writes figures to figures/.

    python examples/synthetic_demo.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from celldiag import dva, ica, synthetic

OUT = Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(exist_ok=True)

# A cell that loses lithium steadily and some negative active material later in life
history = [
    (0, dict()),
    (200, dict(lli=0.04, lam_ne=0.01)),
    (400, dict(lli=0.08, lam_ne=0.03)),
    (600, dict(lli=0.12, lam_ne=0.06, lam_pe=0.02)),
]

curves, fits = [], []
for cycle, losses in history:
    q, v, _ = synthetic.charge_curve(synthetic.aged_params(**losses), noise_v=0.0005, seed=cycle)
    curves.append((cycle, q, v))
    fits.append(dva.fit_dva(q, v))

colors = plt.cm.viridis(np.linspace(0, 0.85, len(history)))

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
for (cycle, q, v), c in zip(curves, colors):
    axes[0].plot(q, v, color=c, label=f"cycle {cycle}")
    vv, ic = ica.incremental_capacity(q, v)
    axes[1].plot(vv, ic, color=c)
    qq, dvdq = ica.differential_voltage(q, v)
    axes[2].plot(qq, dvdq, color=c)
axes[0].set(xlabel="Capacity (Ah)", ylabel="Voltage (V)", title="Slow charge curves")
axes[0].legend(frameon=False)
axes[1].set(xlabel="Voltage (V)", ylabel="dQ/dV (Ah/V)", title="Incremental capacity")
axes[2].set(xlabel="Capacity (Ah)", ylabel="dV/dQ (V/Ah)", title="Differential voltage", ylim=(0, 1.5))
fig.tight_layout()
fig.savefig(OUT / "synthetic_curves.png", dpi=150)

# Recovered vs. true degradation modes
true = {k: [] for k in ("LLI", "LAM_PE", "LAM_NE")}
fit = {k: [] for k in true}
for (cycle, losses), r in zip(history, fits):
    modes = dva.degradation_modes(fits[0], r)
    for k, key in zip(true, ("lli", "lam_pe", "lam_ne")):
        true[k].append(100 * losses.get(key, 0.0))
        fit[k].append(100 * modes[k])

cycles = [h[0] for h in history]
fig, ax = plt.subplots(figsize=(6, 4.2))
for (k, c) in zip(true, ("#1b6ca8", "#d1495b", "#3c9d5d")):
    ax.plot(cycles, true[k], color=c, lw=1, ls="--")
    ax.plot(cycles, fit[k], "o", color=c, label=k)
ax.set(xlabel="Cycle", ylabel="Loss (%)", title="DVA-fitted degradation modes (dashed = true)")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "synthetic_modes.png", dpi=150)

print("cycle   LLI%   LAM_PE%  LAM_NE%   N/P   fit RMSE (mV)")
for (cycle, _), r in zip(history, fits):
    m = dva.degradation_modes(fits[0], r)
    print(f"{cycle:5d}  {100*m['LLI']:5.1f}  {100*m['LAM_PE']:6.1f}  {100*m['LAM_NE']:7.1f}  {r.np_ratio:5.2f}  {1000*r.rmse_v:6.2f}")
