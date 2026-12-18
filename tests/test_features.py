import numpy as np
import pytest

from celldiag import features, synthetic


def test_ic_window_capacities_sum_to_total():
    q, v, _ = synthetic.charge_curve(synthetic.aged_params())
    windows = {"low": (3.0, 3.6), "mid": (3.6, 3.95), "high": (3.95, 4.2)}
    f = features.ic_features(q, v, windows)
    total = f["low_cap_ah"] + f["mid_cap_ah"] + f["high_cap_ah"]
    assert total == pytest.approx(q.max(), rel=0.03)


def test_ic_peak_moves_with_lithium_loss():
    windows = {"main": (3.4, 3.7)}
    q0, v0, _ = synthetic.charge_curve(synthetic.aged_params())
    q1, v1, _ = synthetic.charge_curve(synthetic.aged_params(lli=0.1))
    f0 = features.ic_features(q0, v0, windows)
    f1 = features.ic_features(q1, v1, windows)
    assert f1["main_peak_v"] != pytest.approx(f0["main_peak_v"], abs=1e-3)


def test_polarization_resistance_recovers_ohmic_offset():
    q, v, _ = synthetic.charge_curve(synthetic.aged_params())
    r_true, di = 0.08, 0.7
    r = features.polarization_resistance(q, v, q, v + r_true * di, di)
    assert r == pytest.approx(r_true, rel=1e-6)
