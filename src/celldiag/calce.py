"""CALCE INR 18650-20R low-current OCV tests (University of Maryland).

Samsung INR 18650-20R cells: 2,000 mAh, NMC / graphite, cylindrical. The
low-current OCV test charges the cell at 1C to 4.2 V with a CV hold, rests,
discharges at C/20 (0.1 A) to 2.5 V, rests, and charges at C/20. Sample 1 was
tested at 0, 25 and 45 C.

Data: https://calce.umd.edu/battery-data (INR 18650-20R, "Low Current OCV",
Sample 1). Cite F. Zheng et al., Applied Energy 183 (2016) 513-525. The page
gives no license for redistribution, so the files are not included in this
repository; scripts/fetch_calce.py lists the downloads.

The three files come from two different cyclers:
    0 C        Arbin Excel export, split across two sheets, V and A
    25 C, 45 C a different tester's export with time, mV and mA only
               (25 C also has a program step column; 45 C has none)

Known issues (checked December 2026):
    * At 25 and 45 C the final C/20 charge stops at 4.13 to 4.15 V after about 19.5 h,
      apparently on a time limit, so it never reaches 4.2 V. Only the 0 C charge
      is complete. Even there, the charge (2.05 Ah) and the discharge before it
      (1.88 Ah) do not span the same capacity window, because the cold discharge
      reaches 2.5 V early, so the two are not averaged into one curve.
    * The 25 and 45 C files record voltage and current in whole mV and mA.
    * The tests ran in sequence (25 C on 2015-11-05, 45 C on 2015-11-21, 0 C on
      2016-02-24), so capacity differences mix temperature with any aging between
      tests.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import io

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "calce"
RATED_CAPACITY_AH = 2.0
C20_CURRENT_A = 0.1

FILES = {
    0: dict(name="SP1_0C_LC_OCV_02_24_2016.zip", date="2016-02-24",
            url="https://web.calce.umd.edu/batteries/data/SP1_0C_LC_OCV_02_24_2016.zip"),
    25: dict(name="SP1_25C_LC_OCV_11_5_2015.zip", date="2015-11-05",
             url="https://web.calce.umd.edu/batteries/data/SP1_25C_LC_OCV_11_5_2015.zip"),
    45: dict(name="SP1_45C_LC_OCV_11_21_2015.zip", date="2015-11-21",
             url="https://web.calce.umd.edu/batteries/data/SP1_45C_LC_OCV_11_21_2015.zip"),
}


def path(temp_c, raw_dir=RAW_DIR):
    return Path(raw_dir) / FILES[temp_c]["name"]


def available(raw_dir=RAW_DIR):
    return all(path(t, raw_dir).exists() for t in FILES)


def load(temp_c, raw_dir=RAW_DIR):
    """Load one test into the standard schema (see celldiag.io)."""
    p = path(temp_c, raw_dir)
    if temp_c == 0:
        return io.read_arbin(p)
    return io.read_table(p, time="Duration (sec)", voltage="mV", current="mA",
                         step="Pgm step", temperature=None,
                         voltage_scale=1e-3, current_scale=1e-3, step_threshold_a=0.005)


@dataclass
class SlowCurve:
    q_ah: np.ndarray  # capacity passed, increasing from 0
    v: np.ndarray
    kind: str  # "charge" or "discharge"
    complete: bool  # reached its voltage limit (4.2 V charge, 2.5 V discharge)

    @property
    def capacity_ah(self):
        return float(self.q_ah[-1])


def slow_curves(df, current_a=C20_CURRENT_A, tol=0.3):
    """The C/20 discharge and the C/20 charge that follows it."""
    seg = io.segments(df)
    out = {}
    for kind in ("discharge", "charge"):
        cand = seg[(seg.kind == kind) & (np.abs(np.abs(seg.current_a) - current_a) < tol * current_a)]
        if kind == "charge" and "discharge" in out:
            cand = cand[cand.start_s > out["discharge"][1]]
        if cand.empty:
            continue
        row = cand.sort_values("duration_h").iloc[-1]
        sid = df["step"].ne(df["step"].shift()).cumsum()
        g = df[sid == row.segment]
        q = (g["charge_ah"] if kind == "charge" else g["discharge_ah"]).to_numpy()
        v = g["voltage_v"].to_numpy()
        limit_ok = v[-1] > 4.19 if kind == "charge" else v[-1] < 2.51
        out[kind] = (SlowCurve(q - q[0], v, kind, bool(limit_ok)), row.start_s)
    return {k: c for k, (c, _) in out.items()}
