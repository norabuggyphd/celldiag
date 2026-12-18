"""Model-free features for tracking cell aging.

These do not need half-cell reference curves, so they are a safer first
analysis than DVA fitting when reference curves for the exact electrodes are
not available.

ic_features:            IC peak height and position, and capacity, in voltage windows
polarization_resistance: effective DC resistance from a fast and a slow curve
"""

import numpy as np

from .ica import incremental_capacity


def ic_features(q_ah, v, windows, dv=0.002, window=21):
    """Features of an IC curve in named voltage windows.

    windows: {"name": (v_lo, v_hi), ...}
    Returns {"<name>_peak_v", "<name>_peak_ah_per_v", "<name>_cap_ah"} for each window.
    The capacity in a window is the charge passed between its voltage limits,
    so window capacities add up to the total when the windows tile the range.
    """
    vv, ic = incremental_capacity(q_ah, v, dv=dv, window=window)
    out = {}
    for name, (lo, hi) in windows.items():
        m = (vv >= lo) & (vv <= hi)
        if not np.any(m):
            out.update({f"{name}_peak_v": np.nan, f"{name}_peak_ah_per_v": np.nan, f"{name}_cap_ah": np.nan})
            continue
        k = np.argmax(ic[m])
        out[f"{name}_peak_v"] = float(vv[m][k])
        out[f"{name}_peak_ah_per_v"] = float(ic[m][k])
        out[f"{name}_cap_ah"] = float(np.trapezoid(ic[m], vv[m]))
    return out


def polarization_resistance(q_slow, v_slow, q_fast, v_fast, delta_i_a, frac=0.5):
    """Effective resistance (ohm) from the voltage gap between a fast and a slow
    curve at the same charge passed.

    R = |V_fast(Q) - V_slow(Q)| / delta_i_a, evaluated at Q = frac * Q_slow,max.
    delta_i_a is the difference between the two currents. Averaging the charge
    and discharge results cancels most of the OCV hysteresis.
    This lumps ohmic, charge-transfer and diffusion losses at the fast rate's
    time scale; it is a trend metric, not a pulse DCIR.
    """
    q_slow, v_slow = np.abs(np.asarray(q_slow, float)), np.asarray(v_slow, float)
    q_fast, v_fast = np.abs(np.asarray(q_fast, float)), np.asarray(v_fast, float)
    q_eval = frac * q_slow.max()
    if q_eval > q_fast.max():
        return np.nan
    v_s = np.interp(q_eval, q_slow, v_slow)
    v_f = np.interp(q_eval, q_fast, v_fast)
    return float(abs(v_f - v_s) / delta_i_a)
