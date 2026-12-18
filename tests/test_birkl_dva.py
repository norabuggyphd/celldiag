"""Birkl et al. (2017) electrode OCV model and DVA on the Oxford cells."""

import numpy as np
import pytest

from celldiag import dva, ocp, oxford


def test_table5_phase_fractions():
    assert sum(p[2] for p in ocp.BIRKL2017_PE) == pytest.approx(0.982, abs=1e-6)
    assert sum(p[2] for p in ocp.BIRKL2017_NE) == pytest.approx(0.999, abs=1e-6)


def test_electrode_curves_are_monotonic_and_in_range():
    pe, ne = ocp.birkl2017_pe(), ocp.birkl2017_ne()
    x = np.linspace(0.05, 0.95, 200)
    assert np.all(np.diff(pe(x)) < 0)  # PE potential falls as it lithiates
    assert np.all(np.diff(ne(x)) <= 0)  # NE potential falls as it lithiates
    assert 3.4 < pe(0.95) < 3.8 and 4.3 < pe(0.05) < 4.6
    assert 0.07 < ne(0.95) < 0.10 and ne(0.05) > 0.2


def test_equation1_inverse_roundtrip():
    pe = ocp.birkl2017_pe()
    x = np.linspace(0.1, 0.9, 9)
    assert ocp.birkl_x_of_e(pe(x), ocp.BIRKL2017_PE) == pytest.approx(x, abs=1e-3)


def test_average_charge_discharge_cancels_symmetric_hysteresis():
    q = np.linspace(0, 1, 500)
    v_true = 3.5 + 0.6 * q
    q_dc = q[::-1]  # discharge capacity passed from full, as voltage falls
    q_avg, v_avg = dva.average_charge_discharge(q, v_true + 0.01, 1 - q_dc, (v_true - 0.01)[::-1])
    assert v_avg == pytest.approx(3.5 + 0.6 * q_avg, abs=1e-6)


@pytest.fixture(scope="module")
def cell1_fits():
    data = oxford.load_subset()
    pe, ne = ocp.birkl2017_pe(), ocp.birkl2017_ne()
    fits = {}
    for cycle in (0, 8200):
        ch = oxford.last_run(data["Cell1"][cycle]["OCVch"])
        dc = oxford.last_run(data["Cell1"][cycle]["OCVdc"])
        q, v = dva.average_charge_discharge(ch.q_mah / 1000, ch.v, dc.q_mah / 1000, dc.v)
        fits[cycle] = dva.fit_dva_multistart(q, v, u_pos=pe, u_neg=ne)
    return fits


def test_fresh_cell_fit_is_physical(cell1_fits):
    r = cell1_fits[0]
    assert r.rmse_v < 0.015
    assert 1.0 < r.np_ratio < 1.1
    assert 0.6 < r.c_pos_ah < 1.5 and 0.6 < r.c_neg_ah < 1.5


def test_aged_cell1_degradation_modes(cell1_fits):
    """Regression check against the values in the README and the thesis's
    findings for these cells: LLI dominant, LAM_PE second, LAM_NE small."""
    m = dva.degradation_modes(cell1_fits[0], cell1_fits[8200])
    assert 0.18 < m["LLI"] < 0.30
    assert 0.08 < m["LAM_PE"] < 0.20
    assert abs(m["LAM_NE"]) < 0.06
    assert m["LLI"] > m["LAM_PE"] > abs(m["LAM_NE"])
