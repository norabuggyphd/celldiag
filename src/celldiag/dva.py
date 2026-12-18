"""Fit a slow full-cell voltage curve with two half-cell curves.

Model, on charge, with Q the capacity passed since the start of the segment (Ah):

    V_cell(Q) = U_pos(x0 - Q / C_pos) - U_neg(y0 + Q / C_neg)

Parameters:
    C_pos, C_neg : electrode capacities (Ah)
    x0           : positive electrode lithiation at Q = 0 (discharged cell)
    y0           : negative electrode lithiation at Q = 0

From these come the quantities used to describe degradation:
    lithium inventory  n_Li = x0 * C_pos + y0 * C_neg   (Ah of cyclable lithium)
    N/P ratio          C_neg / C_pos
    LLI    = 1 - n_Li / n_Li(ref)
    LAM_PE = 1 - C_pos / C_pos(ref)
    LAM_NE = 1 - C_neg / C_neg(ref)

This follows the approach described in, for example, Weng, Siegel and
Stefanopoulou, Front. Energy Res. 11:1087269 (2023) and Birkl et al.,
J. Power Sources 341 (2017) 373. The fit is only as good as the half-cell
reference curves; see ocp.py.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import least_squares

from .ocp import graphite_ocp, nmc811_ocp


@dataclass
class DVAResult:
    c_pos_ah: float
    c_neg_ah: float
    x0: float
    y0: float
    rmse_v: float

    @property
    def li_inventory_ah(self):
        return self.x0 * self.c_pos_ah + self.y0 * self.c_neg_ah

    @property
    def np_ratio(self):
        return self.c_neg_ah / self.c_pos_ah

    def to_dict(self):
        d = asdict(self)
        d.update(li_inventory_ah=self.li_inventory_ah, np_ratio=self.np_ratio)
        return d


def full_cell_voltage(q_ah, c_pos, c_neg, x0, y0, u_pos=nmc811_ocp, u_neg=graphite_ocp):
    q_ah = np.asarray(q_ah, float)
    return u_pos(x0 - q_ah / c_pos) - u_neg(y0 + q_ah / c_neg)


def fit_dva(q_ah, v, guess=None, u_pos=nmc811_ocp, u_neg=graphite_ocp, dvdq_weight=0.0):
    """Fit a slow charge curve. Returns a DVAResult.

    q_ah, v: a C/20 (or slower) charge segment, Q starting at 0.
    guess:   (c_pos, c_neg, x0, y0). A good default is built from the measured capacity.
    dvdq_weight: if > 0, also fit dV/dQ, which sharpens the match of electrode
                 features (graphite stage transitions) at the cost of more noise.
    """
    q_ah = np.asarray(q_ah, float)
    v = np.asarray(v, float)
    q_max = q_ah.max()
    if guess is None:
        guess = (1.1 * q_max, 1.2 * q_max, 0.95, 0.02)

    lower = [0.5 * q_max, 0.5 * q_max, 0.5, 0.0]
    upper = [3.0 * q_max, 3.0 * q_max, 1.0, 0.5]

    def residual(p):
        model = full_cell_voltage(q_ah, *p, u_pos=u_pos, u_neg=u_neg)
        r = model - v
        if dvdq_weight > 0:
            r = np.concatenate([r, dvdq_weight * (np.gradient(model, q_ah) - np.gradient(v, q_ah))])
        return r

    sol = least_squares(residual, guess, bounds=(lower, upper), x_scale="jac")
    model = full_cell_voltage(q_ah, *sol.x, u_pos=u_pos, u_neg=u_neg)
    rmse = float(np.sqrt(np.mean((model - v) ** 2)))
    return DVAResult(*map(float, sol.x), rmse_v=rmse)


def degradation_modes(ref, aged):
    """LLI, LAM_PE and LAM_NE (fractions) of an aged fit relative to a reference fit."""
    return {
        "LLI": 1 - aged.li_inventory_ah / ref.li_inventory_ah,
        "LAM_PE": 1 - aged.c_pos_ah / ref.c_pos_ah,
        "LAM_NE": 1 - aged.c_neg_ah / ref.c_neg_ah,
    }


def average_charge_discharge(q_ch_ah, v_ch, q_dc_ah, v_dc, n=800):
    """Average a slow charge and discharge onto one curve to cancel most of the
    OCV hysteresis and the small overpotential at the slow rate.

    q_ch_ah: charge capacity from empty (increasing). q_dc_ah: discharge capacity
    passed from full (positive or negative sign). Returns (q_ah, v) on a common
    grid, with Q measured from the empty state.
    """
    q_ch = np.abs(np.asarray(q_ch_ah, float))
    q_dc = np.abs(np.asarray(q_dc_ah, float))
    q_dc_from_empty = q_dc.max() - q_dc
    q_max = min(q_ch.max(), q_dc.max())
    grid = np.linspace(0, q_max, n)
    v_c = np.interp(grid, q_ch, np.asarray(v_ch, float))
    order = np.argsort(q_dc_from_empty)
    v_d = np.interp(grid, q_dc_from_empty[order], np.asarray(v_dc, float)[order])
    return grid, 0.5 * (v_c + v_d)


def fit_dva_multistart(q_ah, v, guesses=None, **kwargs):
    """Run fit_dva from several starting points and keep the lowest-RMSE fit."""
    q_max = float(np.max(q_ah))
    guesses = guesses or [
        (1.2 * q_max, 1.3 * q_max, 0.95, 0.02),
        (1.3 * q_max, 1.4 * q_max, 0.90, 0.01),
        (1.5 * q_max, 1.1 * q_max, 0.90, 0.05),
    ]
    return min((fit_dva(q_ah, v, guess=g, **kwargs) for g in guesses), key=lambda r: r.rmse_v)
