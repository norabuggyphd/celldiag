"""Load cycler exports into one standard table.

Standard schema (one row per data point):
    time_s, cycle, step, current_a, voltage_v, charge_ah, discharge_ah, temp_c (optional)

Sign convention: current_a is positive on charge, negative on discharge.

Column names in Arbin and Neware exports vary by software version and export
settings. The maps below cover common names; pass `column_map` to override them
for your files, and check the result with `validate`.
"""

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


def _load(path, column_map, **read_kwargs):
    if str(path).lower().endswith((".xlsx", ".xls")):
        raw = pd.read_excel(path, **read_kwargs)
    else:
        raw = pd.read_csv(path, **read_kwargs)
    df = raw.rename(columns=column_map)
    keep = [c for c in df.columns if c in set(column_map.values())]
    return validate(df[keep].copy())


def read_arbin(path, column_map=None, **read_kwargs):
    """Read an Arbin CSV or Excel export."""
    return _load(path, {**ARBIN_COLUMNS, **(column_map or {})}, **read_kwargs)


def read_neware(path, column_map=None, **read_kwargs):
    """Read a Neware CSV or Excel export. Neware time columns may be h:m:s strings;
    convert them before calling, or pass a column_map to a seconds column."""
    return _load(path, {**NEWARE_COLUMNS, **(column_map or {})}, **read_kwargs)


def validate(df):
    """Check that a table has the standard columns and sensible types."""
    missing = [c for c in STANDARD_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing standard columns: {missing}. Pass a column_map to fix.")
    for c in STANDARD_COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["cycle"] = df["cycle"].astype(int)
    return df.sort_values("time_s").reset_index(drop=True)
