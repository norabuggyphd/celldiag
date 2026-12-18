"""CALCE INR 18650-20R low-current OCV files. Skipped unless the three zip
files are in data/raw/calce/ (see scripts/fetch_calce.py)."""

import numpy as np
import pytest

from celldiag import calce, io

pytestmark = pytest.mark.skipif(not calce.available(), reason="CALCE files not downloaded")


@pytest.fixture(scope="module")
def data():
    return {t: calce.load(t) for t in calce.FILES}


@pytest.fixture(scope="module")
def curves(data):
    return {t: calce.slow_curves(df) for t, df in data.items()}


def test_both_cycler_formats_load_to_standard_schema(data):
    for t, df in data.items():
        assert all(c in df.columns for c in io.STANDARD_COLUMNS), t
        assert np.all(np.diff(df.time_s) >= 0), t


def test_voltage_and_current_in_si_units(data):
    for t, df in data.items():
        assert 2.49 < df.voltage_v.min() and df.voltage_v.max() < 4.27, t
        assert df.current_a.abs().max() < 1.2, t  # 1C = 2 A; largest step is the 1C start


def test_c20_steps_found_at_every_temperature(curves):
    for t, c in curves.items():
        assert set(c) == {"discharge", "charge"}, t


def test_discharge_capacity_near_rating(curves):
    for t, c in curves.items():
        assert 1.8 < c["discharge"].capacity_ah < 2.2, t


def test_c20_duration_matches_current(data):
    for t, df in data.items():
        seg = io.segments(df)
        row = seg[seg.kind == "discharge"].sort_values("duration_h").iloc[-1]
        assert row.duration_h == pytest.approx(row.capacity_ah / abs(row.current_a), rel=0.02), t


def test_truncated_charges_are_flagged(curves):
    """Known issue: the 25 and 45 C charges end on time near 4.13 to 4.15 V."""
    assert curves[0]["charge"].complete
    assert not curves[25]["charge"].complete and not curves[45]["charge"].complete
    assert all(c["discharge"].complete for c in curves.values())


def test_capacity_increases_within_each_curve(curves):
    for t, c in curves.items():
        for kind, curve in c.items():
            assert np.all(np.diff(curve.q_ah) >= -1e-9), (t, kind)
