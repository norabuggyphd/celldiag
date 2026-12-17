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
