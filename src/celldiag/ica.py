"""Incremental capacity (dQ/dV) and differential voltage (dV/dQ) curves.

Best results need slow, near-equilibrium data (C/20 or slower) at a controlled
temperature; see Dubarry and Ansean, Front. Energy Res. 10:1023555 (2022).

Two derivative methods are provided because the choice moves peak positions,
and comparing them is part of a careful analysis:
    "interp": resample on a uniform grid, smooth with Savitzky-Golay, differentiate
    "bin":    histogram capacity into fixed voltage bins (robust to noise, coarser)
"""

import numpy as np
from scipy.signal import find_peaks, savgol_filter


def _monotonic(x, y):
    """Keep points where x strictly increases (cyclers log repeats and noise)."""
    keep = np.concatenate([[True], np.diff(x) > 0])
    x, y = x[keep], y[keep]
    keep = x >= np.maximum.accumulate(x)
    return x[keep], y[keep]


def incremental_capacity(q_ah, v, method="interp", dv=0.002, window=31, poly=3):
    """Return (voltage, dQ/dV) for one charge or discharge segment.

    q_ah: capacity passed in the segment (Ah), increasing.
    v:    voltage (V). For a discharge segment pass it as measured; it is sorted here.
    """
    q_ah = np.asarray(q_ah, float)
    v = np.asarray(v, float)
    order = np.argsort(v)
    v_s, q_s = v[order], q_ah[order]
    if q_s[0] > q_s[-1]:  # discharge: capacity rises as voltage falls
        q_s = q_s[-1] - q_s
    v_s, q_s = _monotonic(v_s, q_s)

    if method == "bin":
        edges = np.arange(v_s[0], v_s[-1] + dv, dv)
        q_edges = np.interp(edges, v_s, q_s)
        centers = 0.5 * (edges[1:] + edges[:-1])
        return centers, np.diff(q_edges) / dv

    grid = np.arange(v_s[0], v_s[-1], dv)
    q_grid = np.interp(grid, v_s, q_s)
    w = min(window, len(grid) - (1 - len(grid) % 2))
    q_smooth = savgol_filter(q_grid, w, poly) if w > poly else q_grid
    return grid, np.gradient(q_smooth, dv)


def differential_voltage(q_ah, v, dq=None, window=101, poly=3):
    """Return (capacity, dV/dQ) for one segment, on a uniform capacity grid."""
    q_ah = np.asarray(q_ah, float)
    v = np.asarray(v, float)
    q_s, v_s = _monotonic(q_ah, v)
    dq = dq or (q_s[-1] - q_s[0]) / 1000
    grid = np.arange(q_s[0], q_s[-1], dq)
    v_grid = np.interp(grid, q_s, v_s)
    w = min(window, len(grid) - (1 - len(grid) % 2))
    v_smooth = savgol_filter(v_grid, w, poly) if w > poly else v_grid
    return grid, np.gradient(v_smooth, dq)


def ic_peaks(v, dqdv, prominence=0.05):
    """Find IC peaks. Returns a list of dicts with voltage, height and area.

    prominence is relative to the tallest peak. Area is integrated between the
    peak's left and right bases, which approximates the capacity in that feature.
    """
    dqdv = np.asarray(dqdv, float)
    idx, props = find_peaks(dqdv, prominence=prominence * np.nanmax(dqdv))
    peaks = []
    for k, p in enumerate(idx):
        lo, hi = props["left_bases"][k], props["right_bases"][k]
        peaks.append(
            {
                "voltage_v": float(v[p]),
                "height_ah_per_v": float(dqdv[p]),
                "area_ah": float(np.trapezoid(dqdv[lo : hi + 1], v[lo : hi + 1])),
            }
        )
    return peaks
