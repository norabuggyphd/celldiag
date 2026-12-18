"""Aging report for the Oxford Battery Degradation Dataset 1.

Model-free analysis that does not depend on half-cell reference curves:
capacity fade, IC peak tracking, effective resistance growth, and how
consistent the 8 cells were at the start of test.

    python examples/oxford_report.py           # committed subset
    python examples/oxford_report.py --full    # original file

Writes figures/oxford_*.png and results/oxford_features.csv.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from celldiag import features, ica, oxford, outliers

ROOT = Path(__file__).resolve().parents[1]
FIG, RES = ROOT / "figures", ROOT / "results"
DELTA_I_A = 0.740 - 0.040  # 1C minus pseudo-OCV current
WINDOWS = {"A": (3.45, 3.65), "B": (3.65, 3.85), "C": (3.85, 4.20)}  # pseudo-OCV charge


def segment_ok(flags, cell, cycle, seg):
    bad = flags[(flags.cell == cell) & (flags.cycle == cycle) & (flags.segment == seg) & (flags.flag != "discontinuity")]
    return bad.empty


def feature_table(data, flags):
    rows = []
    for cell, cycles in data.items():
        for cycle, segs in sorted(cycles.items()):
            s = {k: oxford.last_run(v) for k, v in segs.items()}
            row = {"cell": cell, "cycle": cycle, "cap_1c_mah": s["C1dc"].capacity_mah}
            if all(segment_ok(flags, cell, cycle, k) for k in ("OCVch", "OCVdc")):
                row["cap_ocv_mah"] = s["OCVdc"].capacity_mah
                r_ch = features.polarization_resistance(s["OCVch"].q_mah, s["OCVch"].v, s["C1ch"].q_mah, s["C1ch"].v, DELTA_I_A)
                r_dc = features.polarization_resistance(s["OCVdc"].q_mah, s["OCVdc"].v, s["C1dc"].q_mah, s["C1dc"].v, DELTA_I_A)
                row["r_eff_mohm"] = 1000 * np.nanmean([r_ch, r_dc])
                row.update(features.ic_features(s["OCVch"].q_mah / 1000, s["OCVch"].v, WINDOWS))
            rows.append(row)
    df = pd.DataFrame(rows)
    bol = df[df.cycle == 0].set_index("cell")
    df["retention_1c"] = df.cap_1c_mah / df.cell.map(bol.cap_1c_mah)
    df["r_eff_growth"] = df.r_eff_mohm / df.cell.map(bol.r_eff_mohm)
    return df


def find_events(df, dr_mohm=10.0, dcap_frac=0.03, ocv_frac=0.02):
    """Step changes between consecutive characterization points, classified by
    whether slow-rate capacity also dropped.

    resistance-only step: 1C capacity and resistance jump but pseudo-OCV capacity
        does not, so lithium and active material are still there; points to a
        resistance change (contacts, tabs, fixture) rather than a capacity loss.
    degradation event: pseudo-OCV capacity drops too, so capacity was lost.
    transient: the next point returns near the previous level. Lost capacity
        does not come back, so this points to a test or measurement artifact.
    """
    rows = []
    for cell, g in df.dropna(subset=["r_eff_mohm", "cap_ocv_mah"]).groupby("cell"):
        g = g.sort_values("cycle").reset_index(drop=True)
        for k in range(1, len(g)):
            prev, cur = g.loc[k - 1], g.loc[k]
            d_r = cur.r_eff_mohm - prev.r_eff_mohm
            d_1c = 1 - cur.cap_1c_mah / prev.cap_1c_mah
            d_ocv = 1 - cur.cap_ocv_mah / prev.cap_ocv_mah
            if d_r < dr_mohm and d_1c < dcap_frac:
                continue
            transient = k + 1 < len(g) and abs(g.loc[k + 1].r_eff_mohm - prev.r_eff_mohm) < dr_mohm / 2
            if transient:
                kind = "transient"
            else:
                kind = "degradation event" if d_ocv > ocv_frac else "resistance-only step"
            rows.append({"cell": cell, "cycle": int(cur.cycle), "kind": kind,
                         "persists": "no (recovers)" if transient else ("last point" if k + 1 == len(g) else "yes"),
                         "d_r_eff_mohm": d_r, "d_cap_1c_pct": 100 * d_1c, "d_cap_ocv_pct": 100 * d_ocv})
    return pd.DataFrame(rows)


def plot_fade_and_resistance(df, events):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for cell, g in df.groupby("cell"):
        ax[0].plot(g.cycle, 100 * g.retention_1c, ".-", ms=3, lw=1, label=cell)
        h = g.dropna(subset=["r_eff_mohm"])
        ax[1].plot(h.cycle, h.r_eff_mohm, ".-", ms=3, lw=1)
    for e in events.itertuples():
        r = df[(df.cell == e.cell) & (df.cycle == e.cycle)].r_eff_mohm.iloc[0]
        ax[1].annotate(f"{e.cell}: {e.kind}", (e.cycle, r), xytext=(-150, 8), textcoords="offset points",
                       fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.5, color="0.4"))
    ax[0].set(xlabel="Drive cycles", ylabel="1C discharge capacity (% of initial)", title="Capacity fade")
    ax[0].legend(frameon=False, fontsize=8, ncol=2)
    ax[1].set(xlabel="Drive cycles", ylabel="Effective resistance (mΩ)", title="Resistance from 1C vs. pseudo-OCV gap")
    fig.tight_layout()
    fig.savefig(FIG / "oxford_fade_resistance.png", dpi=150)


def plot_ic_evolution(data, flags, cell="Cell1"):
    cycles = [c for c in sorted(data[cell]) if segment_ok(flags, cell, c, "OCVch")]
    picks = cycles[:: max(1, len(cycles) // 8)]
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(picks)))
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for c, col in zip(picks, colors):
        s = oxford.last_run(data[cell][c]["OCVch"])
        v, ic = ica.incremental_capacity(s.q_mah / 1000, s.v, dv=0.002, window=21)
        ax.plot(v, ic, color=col, lw=1.2, label=f"cycle {c}")
    for name, (lo, hi) in WINDOWS.items():
        ax.axvspan(lo, hi, color="0.5", alpha=0.06 if name == "B" else 0.0)
        ax.text((lo + hi) / 2, 5.6, name, ha="center", color="0.35")
    ax.set(xlim=(3.4, 4.2), ylim=(0, 6), xlabel="Voltage (V)", ylabel="dQ/dV (Ah/V)",
           title=f"{cell}: incremental capacity, pseudo-OCV charge")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "oxford_ic_evolution.png", dpi=150)


def plot_ic_features(df):
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    d = df.dropna(subset=["B_peak_v"])
    for cell, g in d.groupby("cell"):
        ax[0].plot(g.cycle, g.B_peak_ah_per_v, ".-", ms=3, lw=1, label=cell)
    cell1 = d[d.cell == "Cell1"]
    bol = cell1.iloc[0]
    for w, col in zip("ABC", ("#1b6ca8", "#d1495b", "#3c9d5d")):
        lo, hi = WINDOWS[w]
        ax[1].plot(cell1.cycle, 1000 * cell1[f"{w}_cap_ah"], ".-", ms=3, lw=1, color=col, label=f"{w}: {lo:.2f} to {hi:.2f} V")
        ax[2].plot(cell1.cycle, 1000 * (cell1[f"{w}_cap_ah"] - bol[f"{w}_cap_ah"]), ".-", ms=3, lw=1, color=col)
    ax[0].set(xlabel="Drive cycles", ylabel="Peak height (Ah/V)", title="Main IC peak height (window B), all cells")
    ax[1].set(xlabel="Drive cycles", ylabel="Capacity (mAh)", title="Cell1: charge capacity by voltage window")
    ax[1].legend(frameon=False, fontsize=8)
    ax[2].set(xlabel="Drive cycles", ylabel="Change from start (mAh)", title="Cell1: where capacity was lost")
    ax[2].axhline(0, color="0.6", lw=0.5)
    ax[0].legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "oxford_ic_features.png", dpi=150)


def bol_consistency(df):
    bol = df[df.cycle == 0][["cell", "cap_1c_mah", "cap_ocv_mah", "r_eff_mohm", "B_peak_v", "B_peak_ah_per_v"]]
    return bol.reset_index(drop=True), outliers.flag_outliers(bol, id_col="cell")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)

    data = oxford.load(prefer_full=args.full)
    flags = oxford.quality_flags(data)
    df = feature_table(data, flags)
    df.to_csv(RES / "oxford_features.csv", index=False, float_format="%.5g")

    events = find_events(df)
    events.to_csv(RES / "oxford_events.csv", index=False, float_format="%.4g")
    plot_fade_and_resistance(df, events)
    plot_ic_evolution(data, flags)
    plot_ic_features(df)

    bol, flagged = bol_consistency(df)
    print("Start-of-test consistency across 8 cells:")
    print(bol.round(4).to_string(index=False))
    print("\nSpread (max - min):", {c: round(float(bol[c].max() - bol[c].min()), 4) for c in bol.columns[1:]})
    print("\nRobust z > 3.5:", "none" if flagged.empty else "\n" + flagged.round(3).to_string(index=False))

    print("\nStep-change events:")
    print(events.round(1).to_string(index=False))

    print("\nEnd of test, per cell:")
    end = df.loc[df.groupby("cell").cycle.idxmax(), ["cell", "cycle", "retention_1c"]]
    last_r = df.dropna(subset=["r_eff_mohm"]).groupby("cell").last()[["cycle", "r_eff_growth", "B_peak_ah_per_v"]]
    print(end.merge(last_r, left_on="cell", right_index=True, suffixes=("", "_r")).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
