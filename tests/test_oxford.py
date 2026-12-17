"""Loader and data-quality tests for the Oxford Battery Degradation Dataset 1.

Subset tests always run (the subset is committed). Full-file tests are skipped
unless data/raw/Oxford_Battery_Degradation_Dataset_1.mat is present.
"""

import numpy as np
import pytest

from celldiag import oxford

EXPECTED_POINTS = {"Cell1": 78, "Cell2": 73, "Cell3": 76, "Cell4": 47,
                   "Cell5": 46, "Cell6": 46, "Cell7": 77, "Cell8": 76}

EXPECTED_FLAGS = (
    {("Cell1", 1600, seg, "temp_sensor_fault") for seg in oxford.SEGMENTS}
    | {(f"Cell{k}", 3500, "OCVch", "off_temperature") for k in range(1, 9)}
    | {(f"Cell{k}", 3700, seg, "off_temperature") for k in range(1, 9) for seg in ("OCVch", "OCVdc")}
    | {("Cell1", cyc, seg, "discontinuity") for cyc in (3200, 4500) for seg in ("OCVch", "OCVdc")}
)

has_full = pytest.mark.skipif(not oxford.FULL_PATH.exists(), reason="full .mat file not downloaded")


@pytest.fixture(scope="module")
def subset():
    return oxford.load_subset()


@pytest.fixture(scope="module")
def full():
    return oxford.load_full()


@pytest.fixture(scope="module", params=["subset", pytest.param("full", marks=has_full)])
def data(request):
    return request.getfixturevalue(request.param)


def clean_segments(data):
    """All segments that are not flagged, after taking the last continuous run."""
    flagged = {(c, cy, s) for c, cy, s, _ in EXPECTED_FLAGS if _ != "discontinuity"}
    for cell, cycles in data.items():
        for cycle, segs in cycles.items():
            for name, seg in segs.items():
                if (cell, cycle, name) not in flagged:
                    yield cell, cycle, name, oxford.last_run(seg)


# Structure ---------------------------------------------------------------------

def test_all_cells_and_points_present(data):
    assert {c: len(data[c]) for c in data} == EXPECTED_POINTS


def test_every_point_has_all_segments(data):
    for cell, cycles in data.items():
        for cycle, segs in cycles.items():
            assert set(segs) == set(oxford.SEGMENTS), (cell, cycle)


def test_cycles_are_multiples_of_100_starting_at_0(data):
    for cell, cycles in data.items():
        keys = sorted(cycles)
        assert keys[0] == 0 and all(k % 100 == 0 for k in keys), cell


def test_arrays_same_length(data):
    for cell, cycles in data.items():
        for cycle, segs in cycles.items():
            for name, s in segs.items():
                n = len(s.v)
                assert n > 100 and len(s.t_s) == len(s.q_mah) == len(s.temp_c) == n


# Physical sanity ----------------------------------------------------------------

def test_voltage_within_cell_limits(data):
    for _, _, _, s in clean_segments(data):
        assert 2.69 <= s.v.min() and s.v.max() <= 4.21


def test_capacity_sign_matches_segment(data):
    for cell, cycle, name, s in clean_segments(data):
        assert s.is_charge == (name in oxford.CHARGE_SEGMENTS), (cell, cycle, name)


def test_capacity_monotonic_within_run(data):
    for cell, cycle, name, s in clean_segments(data):
        q = s.q_mah if s.is_charge else -s.q_mah
        assert np.all(np.diff(q) > -1.0), (cell, cycle, name)  # allow 1 mAh of noise


def test_time_increases(data):
    for cell, cycle, name, s in clean_segments(data):
        assert np.all(np.diff(s.t_s) > 0), (cell, cycle, name)


def test_time_is_converted_from_datenum_days():
    """The readme says seconds, but a 1C charge only lasts ~1 h if t was in days."""
    s = oxford.load_subset()["Cell1"][0]["C1ch"]
    assert 0.8 < s.duration_h < 1.2
    assert str(s.start).startswith("2014-12")


def test_segment_durations_match_c_rates(data):
    for cell, cycle, name, s in clean_segments(data):
        expected_h = s.capacity_mah / (740.0 if name.startswith("C1") else 40.0)
        tol = 0.6 if name == "C1ch" else 0.15  # 1C charge includes a CV hold
        assert s.duration_h == pytest.approx(expected_h, rel=tol), (cell, cycle, name)


def test_beginning_of_life_capacity_near_rated(data):
    for cell in data:
        cap = data[cell][0]["OCVdc"].capacity_mah
        assert 0.95 * oxford.RATED_CAPACITY_MAH < cap < 1.05 * oxford.RATED_CAPACITY_MAH, cell


def test_all_cells_fade(data):
    for cell, cycles in data.items():
        first = cycles[0]["OCVdc"].capacity_mah
        last = oxford.last_run(cycles[max(cycles)]["OCVdc"]).capacity_mah
        assert last < 0.9 * first, cell


def test_unflagged_temperature_near_40c(data):
    for cell, cycle, name, s in clean_segments(data):
        assert abs(np.median(s.temp_c) - 40.0) < 5, (cell, cycle, name)


# Data quality flags ---------------------------------------------------------------

def test_quality_flags_find_known_problems(data):
    found = {tuple(r) for r in oxford.quality_flags(data)[["cell", "cycle", "segment", "flag"]].itertuples(index=False)}
    assert found == EXPECTED_FLAGS


def test_last_run_drops_first_of_two_runs(data):
    seg = data["Cell1"][3200]["OCVch"]
    run = oxford.last_run(seg)
    assert len(run.v) < len(seg.v)
    assert run.q_mah[0] == 0 and 600 < run.capacity_mah < 700
    assert run.duration_h < 25


# Subset matches the full file ------------------------------------------------------

@has_full
def test_subset_matches_full(subset, full):
    for cell in full:
        for cycle in full[cell]:
            for name, f in full[cell][cycle].items():
                s = subset[cell][cycle][name]
                idx = oxford.downsample_indices(len(f.v), 1000)
                assert len(s.v) == len(idx)
                np.testing.assert_allclose(s.v, f.v[idx], atol=1e-5)
                np.testing.assert_allclose(s.q_mah, f.q_mah[idx], atol=0.01)
                np.testing.assert_allclose(s.t_s, f.t_s[idx], atol=1.0)
                assert s.start == f.start
