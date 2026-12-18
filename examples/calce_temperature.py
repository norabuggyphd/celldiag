"""Temperature dependence of a 2 Ah NMC/graphite cell's slow curves (CALCE INR 18650-20R).

Same tools as the Oxford analysis, on a different chemistry, form factor and
two different cycler export formats. Needs the three CALCE zip files in
data/raw/calce/ (see scripts/fetch_calce.py).

    python examples/calce_temperature.py

Writes figures/calce_temperature.png and results/calce_summary.csv.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from celldiag import calce, ica, io

ROOT = Path(__file__).resolve().parents[1]
FIG, RES = ROOT / "figures", ROOT / "results"
COLORS = {0: "#1b6ca8", 25: "#3c9d5d", 45: "#d1495b"}
IC_KW = dict(method="interp", dv=0.002, window=61)  # wide window: 25 and 45 C data are in whole mV


def ripple(df, kind="discharge", hours=(2, 12), dt=2.0):
    """Period (min) and RMS (mV) of the strongest oscillation left after
    removing the slow trend from a long constant-current segment."""
    seg = io.segments(df)
    row = seg[seg.kind == kind].sort_values("duration_h").iloc[-1]
    g = df[df["step"].ne(df["step"].shift()).cumsum() == row.segment]
    t, v = g.time_s.to_numpy(), g.voltage_v.to_numpy()
    tg = np.arange(t[0], t[-1], dt)
    m = (tg - tg[0] > 3600 * hours[0]) & (tg - tg[0] < 3600 * hours[1])
    vg = np.interp(tg, t, v)[m]
    resid = vg - savgol_filter(vg, 1801, 3)
    f = np.fft.rfftfreq(resid.size, dt)
    p = np.abs(np.fft.rfft(resid)) ** 2
    k = np.argmax(p[1:]) + 1
    return 1 / f[k] / 60, 1000 * resid.std()


def main():
    if not calce.available():
        raise SystemExit("CALCE files not found in data/raw/calce/. See scripts/fetch_calce.py")
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)

    data = {t: calce.load(t) for t in calce.FILES}
    curves = {t: calce.slow_curves(df) for t, df in data.items()}

    rows = []
    for t, c in curves.items():
        d = c["discharge"]
        v, dqdv = ica.incremental_capacity(d.q_ah, d.v, **IC_KW)
        peaks = sorted(ica.ic_peaks(v, dqdv, prominence=0.1), key=lambda p: p["voltage_v"])
        main_peak = max(peaks, key=lambda p: p["height_ah_per_v"])
        low = [p for p in peaks if p["voltage_v"] < main_peak["voltage_v"] - 0.05]
        period, rms = ripple(data[t])
        rows.append({
            "temp_c": t, "test_date": calce.FILES[t]["date"],
            "discharge_ah": d.capacity_ah, "charge_ah": c["charge"].capacity_ah,
            "charge_complete": c["charge"].complete,
            "main_peak_v": main_peak["voltage_v"], "main_peak_ah_per_v": main_peak["height_ah_per_v"],
            "low_peak_v": low[-1]["voltage_v"] if low else np.nan,
            "low_peak_ah_per_v": low[-1]["height_ah_per_v"] if low else np.nan,
            "ripple_period_min": period, "ripple_rms_mv": rms,
        })
    summary = pd.DataFrame(rows).sort_values("temp_c")
    summary.to_csv(RES / "calce_summary.csv", index=False, float_format="%.4g")

    # 0 C is the only test with a complete C/20 charge. Its charge and discharge
    # do not span the same capacity window (the cold discharge stops early at
    # 2.5 V and the charge starts from a relaxed 3.2 V), so they cannot be
    # averaged into one curve; compare their IC peaks directly instead.
    c0 = curves[0]
    peak = {}
    for kind in ("discharge", "charge"):
        v, dqdv = ica.incremental_capacity(c0[kind].q_ah, c0[kind].v, **IC_KW)
        peak[kind] = max(ica.ic_peaks(v, dqdv, prominence=0.1), key=lambda p: p["height_ah_per_v"])["voltage_v"]

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for t, c in sorted(curves.items()):
        d = c["discharge"]
        ax[0].plot(d.q_ah, d.v, color=COLORS[t], label=f"{t} °C ({d.capacity_ah:.2f} Ah)")
        v, dqdv = ica.incremental_capacity(d.q_ah, d.v, **IC_KW)
        ax[1].plot(v, dqdv, color=COLORS[t], label=f"{t} °C")
    ax[0].set(xlabel="Discharge capacity (Ah)", ylabel="Voltage (V)", title="C/20 discharge")
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].set(xlim=(3.2, 4.2), xlabel="Voltage (V)", ylabel="dQ/dV (Ah/V)", title="Incremental capacity, C/20 discharge")
    ax[1].legend(frameon=False, fontsize=8)
    for kind, color in (("discharge", COLORS[0]), ("charge", "0.35")):
        v, dqdv = ica.incremental_capacity(c0[kind].q_ah, c0[kind].v, **IC_KW)
        ax[2].plot(v, dqdv, lw=1.3, color=color, label=f"C/20 {kind}, main peak {peak[kind]:.3f} V")
    ax[2].set(xlim=(3.2, 4.2), xlabel="Voltage (V)", ylabel="dQ/dV (Ah/V)", title="0 °C: charge vs. discharge")
    ax[2].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "calce_temperature.png", dpi=150)

    print(summary.round(3).to_string(index=False))
    print(f"\n0 C: main IC peak {peak['charge']:.3f} V on charge vs {peak['discharge']:.3f} V on discharge "
          f"({1000 * (peak['charge'] - peak['discharge']):.0f} mV apart); "
          f"charge passed {c0['charge'].capacity_ah:.3f} Ah after a {c0['discharge'].capacity_ah:.3f} Ah discharge")


if __name__ == "__main__":
    main()
