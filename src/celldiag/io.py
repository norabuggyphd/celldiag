"""Load cycler exports into one standard table.

Standard schema (one row per data point):
    time_s, cycle, step, current_a, voltage_v, charge_ah, discharge_ah, temp_c (optional)

Sign convention: current_a is positive on charge, negative on discharge.
charge_ah and discharge_ah are the capacity passed within each step, integrated
from current and time, so they do not depend on how a cycler accumulates or
resets its own counters.

Readers:
    read_arbin   Arbin CSV or Excel exports, including multi-sheet Excel files
    read_neware  Neware CSV or Excel exports
    read_table   any export with time, voltage and current columns, in any units

Files can be read directly from a .zip archive holding one export. Column names
vary by software version and export settings; pass `column_map` to override the
defaults, and check the result with `validate`.
"""

import io as _io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

STANDARD_COLUMNS = ["time_s", "cycle", "step", "current_a", "voltage_v", "charge_ah", "discharge_ah"]

ARBIN_COLUMNS = {
    "Test_Time(s)": "time_s",
    "Cycle_Index": "cycle",
    "Step_Index": "step",
    "Current(A)": "current_a",
    "Voltage(V)": "voltage_v",
    "Charge_Capacity(Ah)": "charge_ah",
    "Discharge_Capacity(Ah)": "discharge_ah",
    "Temperature(C)": "temp_c",
}

NEWARE_COLUMNS = {
    "Total Time(s)": "time_s",
    "Cycle Index": "cycle",
    "Step Index": "step",
    "Current(A)": "current_a",
    "Voltage(V)": "voltage_v",
    "Chg. Cap.(Ah)": "charge_ah",
    "DChg. Cap.(Ah)": "discharge_ah",
    "T1(°C)": "temp_c",
}


def read_raw(path, required=(), **read_kwargs):
    """Read a CSV or Excel export, or one inside a .zip, into a raw DataFrame.

    For Excel files, every sheet that has all of the `required` columns is read
    and the sheets are joined in order. Arbin splits long tests across sheets
    (Channel_1-005_1, Channel_1-005_2, ...) and adds an Info sheet, which this skips.
    """
    path = Path(path)
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            members = [n for n in z.namelist() if not n.endswith("/") and not n.startswith("__MACOSX")]
            if len(members) != 1:
                raise ValueError(f"{path.name} holds {len(members)} files; extract the one you want")
            name, data = members[0], z.read(members[0])
        return _read_bytes(name, data, required, **read_kwargs)
    return _read_bytes(path.name, path.read_bytes(), required, **read_kwargs)


def _read_bytes(name, data, required, **read_kwargs):
    if name.lower().endswith((".xlsx", ".xls")):
        book = pd.ExcelFile(_io.BytesIO(data))
        frames = []
        for sheet in book.sheet_names:
            df = book.parse(sheet, **read_kwargs)
            if all(c in df.columns for c in required):
                frames.append(df)
        if not frames:
            raise ValueError(f"No sheet in {name} has the columns {list(required)}")
        return pd.concat(frames, ignore_index=True)
    return pd.read_csv(_io.BytesIO(data), **read_kwargs)


def segment_capacity(df):
    """Fill charge_ah and discharge_ah with the capacity passed within each step."""
    df = df.sort_values("time_s").reset_index(drop=True)
    dt = np.diff(df["time_s"].to_numpy(), prepend=df["time_s"].iloc[0])
    dq = df["current_a"].to_numpy() * dt / 3600
    new_step = df["step"].ne(df["step"].shift()).cumsum()
    df["charge_ah"] = pd.Series(np.clip(dq, 0, None)).groupby(new_step).cumsum().to_numpy()
    df["discharge_ah"] = pd.Series(np.clip(-dq, 0, None)).groupby(new_step).cumsum().to_numpy()
    return df


def steps_from_current(current_a, threshold_a):
    """Step numbers from changes in the current's sign (charge, rest, discharge),
    for exports that do not record the cycler's step index."""
    sign = np.sign(np.where(np.abs(current_a) > threshold_a, current_a, 0))
    return (pd.Series(sign).ne(pd.Series(sign).shift())).cumsum().to_numpy()


def _standardize(raw, column_map):
    df = raw.rename(columns=column_map)
    keep = [c for c in dict.fromkeys(column_map.values()) if c in df.columns]
    df = df[keep].copy()
    if "cycle" not in df:
        df["cycle"] = 1
    return validate(segment_capacity(validate(df, require_capacity=False)))


def read_arbin(path, column_map=None, **read_kwargs):
    """Read an Arbin CSV or Excel export (or a .zip holding one)."""
    cmap = {**ARBIN_COLUMNS, **(column_map or {})}
    raw = read_raw(path, required=[k for k, v in cmap.items() if v in ("time_s", "voltage_v", "current_a")], **read_kwargs)
    return _standardize(raw, cmap)


def read_neware(path, column_map=None, **read_kwargs):
    """Read a Neware CSV or Excel export. Neware time columns may be h:m:s strings;
    convert them before calling, or pass a column_map to a seconds column."""
    cmap = {**NEWARE_COLUMNS, **(column_map or {})}
    raw = read_raw(path, required=[k for k, v in cmap.items() if v in ("time_s", "voltage_v", "current_a")], **read_kwargs)
    return _standardize(raw, cmap)


def read_table(path, time, voltage, current, step=None, temperature=None,
               voltage_scale=1.0, current_scale=1.0, step_threshold_a=0.005, **read_kwargs):
    """Read any export with time (s), voltage and current columns.

    voltage_scale and current_scale convert to V and A (0.001 for mV and mA).
    If there is no step column, steps are inferred from changes in the current's
    sign, ignoring currents below step_threshold_a.
    """
    raw = read_raw(path, required=[time, voltage, current], **read_kwargs)
    df = pd.DataFrame({
        "time_s": pd.to_numeric(raw[time], errors="coerce"),
        "voltage_v": pd.to_numeric(raw[voltage], errors="coerce") * voltage_scale,
        "current_a": pd.to_numeric(raw[current], errors="coerce") * current_scale,
    })
    if step is not None and step in raw:
        df["step"] = pd.to_numeric(raw[step], errors="coerce")
    else:
        df["step"] = steps_from_current(df["current_a"].to_numpy(), step_threshold_a)
    if temperature is not None and temperature in raw:
        df["temp_c"] = pd.to_numeric(raw[temperature], errors="coerce")
    df["cycle"] = 1
    return validate(segment_capacity(df.dropna(subset=["time_s", "voltage_v", "current_a"])))


def segments(df, min_current_a=0.005):
    """Summarize each step: kind (charge, discharge or rest), duration, mean
    current, start and end voltage, and capacity passed."""
    rows = []
    for step_id, g in df.groupby(df["step"].ne(df["step"].shift()).cumsum()):
        i = g["current_a"].median()
        kind = "rest" if abs(i) < min_current_a else ("charge" if i > 0 else "discharge")
        rows.append({
            "segment": int(step_id), "step": g["step"].iloc[0], "kind": kind, "n": len(g),
            "start_s": g["time_s"].iloc[0], "duration_h": (g["time_s"].iloc[-1] - g["time_s"].iloc[0]) / 3600,
            "current_a": i, "v_start": g["voltage_v"].iloc[0], "v_end": g["voltage_v"].iloc[-1],
            "capacity_ah": max(g["charge_ah"].iloc[-1], g["discharge_ah"].iloc[-1]),
        })
    return pd.DataFrame(rows)


def validate(df, require_capacity=True):
    """Check that a table has the standard columns and sensible types."""
    needed = STANDARD_COLUMNS if require_capacity else [c for c in STANDARD_COLUMNS if not c.endswith("_ah")]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing standard columns: {missing}. Pass a column_map to fix.")
    for c in needed:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["cycle"] = df["cycle"].fillna(1).astype(int)
    return df.sort_values("time_s", kind="stable").reset_index(drop=True)
