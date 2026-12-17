import numpy as np
import pandas as pd
import pytest

from celldiag import dva, ica, metrics, outliers, synthetic


@pytest.mark.parametrize(
    "losses",
    [dict(lli=0.10), dict(lam_pe=0.10), dict(lam_ne=0.08), dict(lli=0.05, lam_pe=0.03, lam_ne=0.04)],
)
def test_dva_recovers_known_degradation(losses):
    q0, v0, _ = synthetic.charge_curve(synthetic.aged_params(), noise_v=0.0005, seed=1)
    q1, v1, _ = synthetic.charge_curve(synthetic.aged_params(**losses), noise_v=0.0005, seed=2)
    modes = dva.degradation_modes(dva.fit_dva(q0, v0), dva.fit_dva(q1, v1))
    for key, name in [("lli", "LLI"), ("lam_pe", "LAM_PE"), ("lam_ne", "LAM_NE")]:
        assert modes[name] == pytest.approx(losses.get(key, 0.0), abs=0.01)


def test_ic_methods_agree_on_main_peak():
    q, v, _ = synthetic.charge_curve(synthetic.aged_params(), noise_v=0.0005)
    v_i, ic_i = ica.incremental_capacity(q, v, method="interp")
    v_b, ic_b = ica.incremental_capacity(q, v, method="bin", dv=0.005)
    assert abs(v_i[np.argmax(ic_i)] - v_b[np.argmax(ic_b)]) < 0.02


def test_ic_peak_area_close_to_capacity():
    q, v, _ = synthetic.charge_curve(synthetic.aged_params())
    vv, ic = ica.incremental_capacity(q, v, method="bin", dv=0.005)
    assert np.trapezoid(ic, vv) == pytest.approx(q.max(), rel=0.02)


def test_cycle_summary_and_dcir():
    # 1 A charge for 1 h, 10 s rest, 1 A discharge for 0.9 h with a voltage drop of 0.05 V
    t = np.arange(0, 3600 * 1.9 + 10, 1.0)
    i = np.where(t < 3600, 1.0, np.where(t < 3610, 0.0, -1.0))
    v = 3.7 + 0.05 * np.sign(i)
    df = pd.DataFrame(dict(time_s=t, cycle=1, step=1, current_a=i, voltage_v=v, charge_ah=0, discharge_ah=0))
    s = metrics.cycle_summary(df)
    assert s["charge_ah"].iloc[0] == pytest.approx(1.0, rel=1e-3)
    assert s["coulombic_eff"].iloc[0] == pytest.approx(0.9, rel=1e-2)
    r = metrics.pulse_dcir(df)
    assert np.allclose(r["dcir_ohm"], 0.05)


def test_outlier_flags_bad_cell():
    feats = pd.DataFrame({"cell_id": [f"c{k}" for k in range(10)], "dcir_mohm": [30, 31, 29, 30, 32, 30, 31, 29, 30, 45]})
    flagged = outliers.flag_outliers(feats)
    assert list(flagged["cell_id"]) == ["c9"]
