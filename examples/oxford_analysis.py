"""ICA and DVA on the Oxford Battery Degradation Dataset 1.

Runs on the committed subset by default; add --full to use the original file.

    python examples/oxford_analysis.py --cell Cell1

Characterization points flagged by oxford.quality_flags() are skipped
(off-temperature tests and invalid temperature readings), and segments that
hold two runs are trimmed to their last run.

DVA uses the electrode OCV curves that Birkl et al. (2017) parameterized on
electrodes harvested from these Kokam cells (ocp.birkl2017_pe / birkl2017_ne),
fitted to the average of the pseudo-OCV charge and discharge.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from celldiag import dva, ica, ocp, oxford

ROOT = Path(__file__).resolve().parents[1]
SEGMENT = "OCVch"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", default="Cell1")
    ap.add_argument("--full", action="store_true", help="use the full .mat file")
    args = ap.parse_args()

    data = oxford.load(prefer_full=args.full)
    flags = oxford.quality_flags(data)
    skip = set(
        flags.loc[(flags.cell == args.cell) & (flags.flag != "discontinuity"), "cycle"]
    )
    cycles = [c for c in sorted(data[args.cell]) if c not in skip]
    picks = cycles[:: max(1, len(cycles) // 5)]
    print(f"{args.cell}: skipping flagged cycles {sorted(skip)}")

    colors = plt.cm.viridis(np.linspace(0, 0.85, len(picks)))
    fits = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for cycle, c in zip(picks, colors):
        seg = oxford.last_run(data[args.cell][cycle][SEGMENT])
        q = seg.q_mah / 1000  # Ah
        vv, ic = ica.incremental_capacity(q, seg.v)
        axes[0].plot(vv, ic, color=c, label=f"cycle {cycle}")
        qq, dvdq = ica.differential_voltage(q, seg.v)
        axes[1].plot(qq, dvdq, color=c)
        dc = oxford.last_run(data[args.cell][cycle]["OCVdc"])
        q_avg, v_avg = dva.average_charge_discharge(q, seg.v, dc.q_mah / 1000, dc.v)
        fits.append((cycle, dva.fit_dva_multistart(q_avg, v_avg, u_pos=ocp.birkl2017_pe(), u_neg=ocp.birkl2017_ne())))
    axes[0].set(xlabel="Voltage (V)", ylabel="dQ/dV (Ah/V)", title=f"{args.cell}: incremental capacity (pseudo-OCV charge)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set(xlabel="Capacity (Ah)", ylabel="dV/dQ (V/Ah)", title="Differential voltage", ylim=(0, 5))
    fig.tight_layout()
    out = ROOT / "figures" / f"oxford_{args.cell}.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")

    ref = fits[0][1]
    print("cycle   LLI%   LAM_PE%  LAM_NE%   fit RMSE (mV)")
    for cycle, r in fits:
        m = dva.degradation_modes(ref, r)
        print(f"{cycle:5d}  {100*m['LLI']:5.1f}  {100*m['LAM_PE']:6.1f}  {100*m['LAM_NE']:7.1f}  {1000*r.rmse_v:7.1f}")


if __name__ == "__main__":
    main()
