"""Half-cell open-circuit potential (OCP) curves.

These analytic fits are the graphite and NMC811 OCP functions published in
Chen et al., J. Electrochem. Soc. 167 (2020) 080534 (also used as defaults in
PyBaMM). They are good enough to develop and test the DVA fitter.

For real analysis, replace them with half-cell curves measured on (or
representative of) the electrodes in the cells you are studying. The DVA fit is
only as good as these reference curves, and silicon-containing anodes in
particular need their own measured curve because of hysteresis.
"""

import numpy as np


def graphite_ocp(sto):
    """Graphite OCP vs. Li/Li+ (V) as a function of lithiation stoichiometry (0 to 1)."""
    sto = np.asarray(sto, dtype=float)
    return (
        1.9793 * np.exp(-39.3631 * sto)
        + 0.2482
        - 0.0909 * np.tanh(29.8538 * (sto - 0.1234))
        - 0.04478 * np.tanh(14.9159 * (sto - 0.2769))
        - 0.0205 * np.tanh(30.4444 * (sto - 0.6103))
    )


def nmc811_ocp(sto):
    """NMC811 OCP vs. Li/Li+ (V) as a function of lithiation stoichiometry (0 to 1)."""
    sto = np.asarray(sto, dtype=float)
    return (
        -0.8090 * sto
        + 4.4875
        - 0.0428 * np.tanh(18.5138 * (sto - 0.5542))
        - 17.7326 * np.tanh(15.7890 * (sto - 0.3117))
        + 17.5842 * np.tanh(15.9308 * (sto - 0.3120))
    )


def tabulated_ocp(sto_points, v_points):
    """Build an OCP function from measured (stoichiometry, voltage) pairs.

    Use this to plug in your own half-cell data in place of the analytic curves.
    """
    order = np.argsort(sto_points)
    x = np.asarray(sto_points, dtype=float)[order]
    y = np.asarray(v_points, dtype=float)[order]

    def f(sto):
        return np.interp(sto, x, y)

    return f


# Birkl et al. (2017) parametric OCV model for the Kokam SLPB533459H4 cells ---
#
# C. R. Birkl, M. R. Roberts, E. McTurk, P. G. Bruce, D. A. Howey,
# "Degradation diagnostics for lithium ion cells," J. Power Sources 341 (2017)
# 373-386, doi:10.1016/j.jpowsour.2016.12.011 (CC BY 4.0). Equation (1) and
# Table 5. Half cells were built from electrodes harvested from the same Kokam
# 740 mAh pouch cells as the Oxford Battery Degradation Dataset 1: graphite
# negative electrode, LCO/NCO blend positive electrode, pseudo-OCV at C/25 and
# 30 C.
#
# Equation (1) gives the lithiation fraction as a function of potential:
#     x(E) = sum_i dx_i / (1 + exp((E - E0_i) * a_i * e / (k T)))
# It has no closed-form inverse, so it is inverted numerically on a fine grid.

BIRKL2017_PE = [  # (E0 [V], a [1], dx [1]) for phases P1 to P5
    (5.038, 1.753, 0.021),
    (4.079, 0.178, 0.523),
    (3.936, 0.681, 0.124),
    (3.900, 3.074, 0.136),
    (3.688, 0.470, 0.178),
]
BIRKL2017_NE = [
    (0.226, -18.072, 0.025),
    (0.219, -0.165, 0.112),
    (0.173, -1.188, 0.243),
    (0.132, -14.773, 0.254),
    (0.094, -6.690, 0.365),
]
BIRKL2017_T_K = 303.15  # half-cell test temperature (30 C)
_K_B_OVER_E = 8.617333262e-5  # V/K


def birkl_x_of_e(e, params, t_k=BIRKL2017_T_K):
    """Equation (1): fraction x as a function of potential e (V)."""
    e = np.asarray(e, float)[..., None]
    e0, a, dx = (np.array(c) for c in zip(*params))
    return np.sum(dx / (1 + np.exp((e - e0) * a / (_K_B_OVER_E * t_k))), axis=-1)


def _inverse(params, e_lo, e_hi, t_k):
    e = np.linspace(e_lo, e_hi, 20001)
    x = birkl_x_of_e(e, params, t_k)
    order = np.argsort(x)
    return x[order], e[order]


def birkl2017_pe(t_k=BIRKL2017_T_K):
    """Positive electrode OCP vs. Li/Li+ as a function of lithiation x
    (0 = delithiated, about 0.98 = fully lithiated as parameterized)."""
    x, e = _inverse(BIRKL2017_PE, 3.0, 4.6, t_k)

    def u(sto):
        return np.interp(sto, x, e)

    return u


def birkl2017_ne(t_k=BIRKL2017_T_K):
    """Negative electrode OCP vs. Li/Li+ as a function of lithiation y.

    In the paper's parameterization x rises with potential (a < 0), so x is the
    delithiated fraction; lithiation is y = sum(dx) - x, which rises on charge
    as the rest of this package expects."""
    x, e = _inverse(BIRKL2017_NE, 0.0, 1.2, t_k)
    total = sum(p[2] for p in BIRKL2017_NE)
    y = total - x
    order = np.argsort(y)
    y, e = y[order], e[order]

    def u(sto):
        return np.interp(sto, y, e)

    return u
