"""Per-cycle metrics from a standard-schema table (see io.py)."""

import numpy as np
import pandas as pd


def cycle_summary(df):
    """Charge/discharge capacity (Ah), energy (Wh) and Coulombic efficiency per cycle.

    Capacity and energy are integrated from current and time, so the result does
    not depend on how a cycler resets its own capacity counters.
    """
    rows = []
    for cyc, g in df.groupby("cycle"):
        t = g["time_s"].to_numpy()
        i = g["current_a"].to_numpy()
        v = g["voltage_v"].to_numpy()
        dt = np.diff(t, prepend=t[0])
        q_chg = np.sum(np.clip(i, 0, None) * dt) / 3600
        q_dis = np.sum(np.clip(-i, 0, None) * dt) / 3600
        e_chg = np.sum(np.clip(i, 0, None) * v * dt) / 3600
        e_dis = np.sum(np.clip(-i, 0, None) * v * dt) / 3600
        rows.append(
            {
                "cycle": cyc,
                "charge_ah": q_chg,
                "discharge_ah": q_dis,
                "charge_wh": e_chg,
                "discharge_wh": e_dis,
                "coulombic_eff": q_dis / q_chg if q_chg > 0 else np.nan,
                "energy_eff": e_dis / e_chg if e_chg > 0 else np.nan,
            }
        )
    out = pd.DataFrame(rows)
    if len(out):
        out["capacity_retention"] = out["discharge_ah"] / out["discharge_ah"].iloc[0]
    return out


def pulse_dcir(df, min_step_a=0.05, dt_s=10.0):
    """DC internal resistance (ohm) at each current step larger than min_step_a.

    R = (V(t0 + dt_s) - V(t0 - )) / (I(t0 + dt_s) - I(t0 - )), where t0 is the
    first point after the current changes. A 10 s pulse is a common choice; HPPC
    protocols often report 1 s, 10 s and 30 s values, so pass dt_s to match yours.
    """
    t = df["time_s"].to_numpy()
    i = df["current_a"].to_numpy()
    v = df["voltage_v"].to_numpy()
    jumps = np.where(np.abs(np.diff(i)) > min_step_a)[0]
    rows = []
    for j in jumps:
        t0 = t[j + 1]
        k = np.searchsorted(t, t0 + dt_s)
        if k >= len(t) or np.abs(i[k] - i[j + 1]) > min_step_a:
            continue  # pulse shorter than dt_s
        di = i[k] - i[j]
        if abs(di) < min_step_a:
            continue
        rows.append(
            {
                "time_s": t0,
                "cycle": int(df["cycle"].iloc[j + 1]),
                "delta_i_a": di,
                "dcir_ohm": (v[k] - v[j]) / di,
            }
        )
    return pd.DataFrame(rows)
