"""Flag cells that drift from their batch.

Uses a robust z-score, (x - median) / (1.4826 * MAD), so one bad cell does not
pull the batch statistics toward itself. A threshold of 3.5 is a common default
(Iglewicz and Hoaglin); tune it to your sample size and how costly a miss is.
"""

import numpy as np
import pandas as pd


def robust_z(x):
    x = np.asarray(x, float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med)) * 1.4826
    if mad == 0:
        return np.zeros_like(x)
    return (x - med) / mad


def flag_outliers(features, id_col="cell_id", threshold=3.5):
    """features: one row per cell, numeric columns are metrics (first-cycle loss,
    DCIR, fitted N/P ratio, ...). Returns a long table of every flagged value."""
    rows = []
    for col in features.columns:
        if col == id_col or not pd.api.types.is_numeric_dtype(features[col]):
            continue
        z = robust_z(features[col])
        for cell, val, zi in zip(features[id_col], features[col], z):
            if abs(zi) > threshold:
                rows.append({id_col: cell, "metric": col, "value": val, "robust_z": zi})
    return pd.DataFrame(rows, columns=[id_col, "metric", "value", "robust_z"])
