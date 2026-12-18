"""Cycler-format readers, on small synthetic files (always run)."""

import zipfile

import numpy as np
import pandas as pd
import pytest

from celldiag import io


def _profile():
    """1 h of charge at 0.5 A, 10 min rest, 1 h of discharge at 0.5 A, 1 s steps."""
    t = np.arange(0, 3600 * 2 + 600 + 1, 1.0)
    i = np.where(t < 3600, 0.5, np.where(t < 4200, 0.0, -0.5))
    v = 3.6 + 0.1 * np.sign(i)
    return t, i, v


def test_read_table_mv_ma_without_step_column(tmp_path):
    t, i, v = _profile()
    p = tmp_path / "export.csv"
    pd.DataFrame({"Duration (sec)": t, "mV": np.round(1000 * v), "mA": np.round(1000 * i)}).to_csv(p, index=False)
    df = io.read_table(p, time="Duration (sec)", voltage="mV", current="mA", voltage_scale=1e-3, current_scale=1e-3)
    seg = io.segments(df)
    assert list(seg.kind) == ["charge", "rest", "discharge"]
    assert seg.capacity_ah.iloc[0] == pytest.approx(0.5, rel=1e-3)
    assert seg.capacity_ah.iloc[2] == pytest.approx(0.5, rel=1e-3)
    assert df.voltage_v.max() == pytest.approx(3.7)


def test_read_arbin_joins_sheets_and_skips_info(tmp_path):
    t, i, v = _profile()
    full = pd.DataFrame({"Test_Time(s)": t, "Cycle_Index": 1, "Step_Index": np.where(t < 3600, 1, np.where(t < 4200, 2, 3)),
                         "Current(A)": i, "Voltage(V)": v, "Charge_Capacity(Ah)": 0.0, "Discharge_Capacity(Ah)": 0.0})
    p = tmp_path / "arbin.xlsx"
    with pd.ExcelWriter(p) as w:
        pd.DataFrame({"TEST REPORT": ["info"]}).to_excel(w, sheet_name="Info", index=False)
        full.iloc[:4000].to_excel(w, sheet_name="Channel_1-005_1", index=False)
        full.iloc[4000:].to_excel(w, sheet_name="Channel_1-005_2", index=False)
    z = tmp_path / "arbin.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.write(p, arcname=p.name)
    for source in (p, z):
        df = io.read_arbin(source)
        assert len(df) == len(full)
        seg = io.segments(df)
        assert list(seg.kind) == ["charge", "rest", "discharge"]
        assert seg.capacity_ah.iloc[2] == pytest.approx(0.5, rel=1e-3)


def test_capacity_resets_each_step():
    t, i, v = _profile()
    df = pd.DataFrame({"time_s": t, "cycle": 1, "step": io.steps_from_current(i, 0.01), "current_a": i, "voltage_v": v})
    df = io.segment_capacity(df)
    assert df.loc[df.time_s == 4200, "discharge_ah"].iloc[0] < 1e-3  # one second into the new step
    assert df.charge_ah.max() == pytest.approx(0.5, rel=1e-3)
