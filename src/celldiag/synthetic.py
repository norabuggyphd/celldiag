"""Synthetic cells with known degradation, for testing and demos.

Because the true LLI and LAM values are known, these let you check that the
analysis recovers them before trusting it on real data.
"""

import numpy as np
from scipy.optimize import brentq

from .dva import full_cell_voltage

FRESH = dict(c_pos=1.60, c_neg=1.80, x0=0.92, y0=0.02)


def aged_params(lli=0.0, lam_pe=0.0, lam_ne=0.0, fresh=FRESH):
    """Electrode parameters after the given fractional losses.

    LLI is taken from the negative electrode's starting lithium (as SEI growth
    would), so the discharged-state anode lithiation drops.
    """
    c_pos = fresh["c_pos"] * (1 - lam_pe)
    c_neg = fresh["c_neg"] * (1 - lam_ne)
    n_li = (fresh["x0"] * fresh["c_pos"] + fresh["y0"] * fresh["c_neg"]) * (1 - lli)
    x0 = fresh["x0"]  # cathode fully lithiated limit at discharge
    y0 = max((n_li - x0 * c_pos) / c_neg, 0.0)
    if n_li < x0 * c_pos:  # not enough lithium to refill the cathode
        x0 = n_li / c_pos
    return dict(c_pos=c_pos, c_neg=c_neg, x0=x0, y0=y0)


def charge_curve(params, v_min=3.0, v_max=4.2, n=1500, noise_v=0.0, seed=0):
    """Slow charge from v_min to v_max. Returns (q_ah, v)."""

    def v_of_q(q):
        return full_cell_voltage(q, **params)

    q_hi = 0.999 * min(params["c_pos"] * params["x0"], params["c_neg"] * (1 - params["y0"]))
    q_start = brentq(lambda q: v_of_q(q) - v_min, 1e-6, q_hi) if v_of_q(1e-6) < v_min else 0.0
    q_end = brentq(lambda q: v_of_q(q) - v_max, q_start + 1e-6, q_hi)
    q = np.linspace(q_start, q_end, n)
    v = v_of_q(q)
    if noise_v:
        v = v + np.random.default_rng(seed).normal(0, noise_v, n)
    params_shifted = dict(params)
    params_shifted["x0"] = params["x0"] - q_start / params["c_pos"]
    params_shifted["y0"] = params["y0"] + q_start / params["c_neg"]
    return q - q_start, v, params_shifted
