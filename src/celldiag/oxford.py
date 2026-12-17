"""Load the Oxford Battery Degradation Dataset 1 (Birkl and Howey, 2017).

Eight Kokam SLPB533459H4 740 mAh pouch cells cycled at 40 C, with a
characterization test every 100 drive cycles. Each characterization point has
four segments:

    C1ch   1C (740 mA) charge
    C1dc   1C discharge
    OCVch  pseudo-OCV charge at 40 mA (about C/18)
    OCVdc  pseudo-OCV discharge at 40 mA

Both the full .mat file and the compact subset committed to this repo load into
the same structure:

    data[cell][cycle][segment] = Segment(t_s, v, q_mah, temp_c, start)

with cell as "Cell1" to "Cell8" and cycle as an int (0, 100, 200, ...).

Note on time units: the dataset readme says t is in seconds, but the stored
values (about 735954) are MATLAB datenums, in days. A 1C charge lasts about
one hour only if t is read as days. This loader converts t to seconds from the
start of each segment and keeps the absolute start time as a datetime.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FULL_PATH = ROOT / "data" / "raw" / "Oxford_Battery_Degradation_Dataset_1.mat"
SUBSET_PATH = ROOT / "data" / "oxford_subset.npz"

CELLS = [f"Cell{k}" for k in range(1, 9)]
SEGMENTS = ["C1ch", "C1dc", "OCVch", "OCVdc"]
CHARGE_SEGMENTS = ["C1ch", "OCVch"]
RATED_CAPACITY_MAH = 740.0

_DATENUM_UNIX_EPOCH = 719529.0  # MATLAB datenum of 1970-01-01


@dataclass
class Segment:
    t_s: np.ndarray  # seconds since segment start
    v: np.ndarray  # volts
    q_mah: np.ndarray  # mAh passed; positive on charge, negative on discharge
    temp_c: np.ndarray  # degrees C
    start: np.datetime64  # absolute start time

    @property
    def duration_h(self):
        return float(self.t_s[-1] - self.t_s[0]) / 3600

    @property
    def capacity_mah(self):
        return float(np.max(np.abs(self.q_mah)))

    @property
    def is_charge(self):
        return self.q_mah[-1] > 0


def datenum_to_datetime64(dn):
    seconds = (float(dn) - _DATENUM_UNIX_EPOCH) * 86400.0
    return np.datetime64(int(round(seconds)), "s")


def _cycle_number(key):
    return int(str(key).replace("cyc", ""))


def load_full(path=FULL_PATH):
    """Load the original .mat file (about 266 MB, about 20 s)."""
    from scipy.io import loadmat

    raw = loadmat(path, simplify_cells=True)
    data = {}
    for cell in CELLS:
        data[cell] = {}
        for key, segs in raw[cell].items():
            data[cell][_cycle_number(key)] = {
                name: Segment(
                    t_s=(np.asarray(f["t"], float) - float(f["t"][0])) * 86400.0,
                    v=np.asarray(f["v"], float),
                    q_mah=np.asarray(f["q"], float),
                    temp_c=np.asarray(f["T"], float),
                    start=datenum_to_datetime64(f["t"][0]),
                )
                for name, f in segs.items()
            }
    return data


def load_subset(path=SUBSET_PATH):
    """Load the compact subset committed to the repo."""
    z = np.load(path)
    data = {}
    for key in z.files:
        cell, cycle, seg, field = key.split("/")
        data.setdefault(cell, {}).setdefault(int(cycle), {}).setdefault(seg, {})[field] = z[key]
    for cell in data:
        for cycle in data[cell]:
            for seg, f in data[cell][cycle].items():
                data[cell][cycle][seg] = Segment(
                    t_s=f["t_s"].astype(float),
                    v=f["v"].astype(float),
                    q_mah=f["q_mah"].astype(float),
                    temp_c=f["temp_c"].astype(float),
                    start=np.datetime64(int(f["start_unix_s"]), "s"),
                )
    return data


def load(prefer_full=False):
    """Load the full file if asked for and present, otherwise the subset."""
    if prefer_full and FULL_PATH.exists():
        return load_full()
    return load_subset()


def downsample_indices(n, n_points):
    """Evenly spaced indices that always keep the first and last point."""
    if n <= n_points:
        return np.arange(n)
    return np.unique(np.round(np.linspace(0, n - 1, n_points)).astype(int))


def build_subset(full, n_points=1000):
    """Arrays for np.savez_compressed: every cell, cycle and segment, each
    downsampled to at most n_points evenly spaced points."""
    arrays = {}
    for cell, cycles in full.items():
        for cycle, segs in cycles.items():
            for name, s in segs.items():
                idx = downsample_indices(len(s.v), n_points)
                base = f"{cell}/{cycle}/{name}"
                arrays[f"{base}/t_s"] = s.t_s[idx].astype(np.float32)
                arrays[f"{base}/v"] = s.v[idx].astype(np.float32)
                arrays[f"{base}/q_mah"] = s.q_mah[idx].astype(np.float32)
                arrays[f"{base}/temp_c"] = s.temp_c[idx].astype(np.float32)
                arrays[f"{base}/start_unix_s"] = np.array(s.start.astype("datetime64[s]").astype(np.int64))
    return arrays


# Data quality ----------------------------------------------------------------
#
# Three problems found in the published file (checked December 2026):
#   temp_sensor_fault: Cell1 cycle 1600 reads 0.52 C in every segment while the
#       chamber is at 40 C, so the thermocouple reading is invalid.
#   off_temperature:   at cycles 3500 and 3700 the pseudo-OCV tests of all cells
#       ran near 22 C instead of 40 C. OCV curves shift with temperature, so
#       these points should not be trended with the rest.
#   discontinuity:     Cell1 cycles 3200 and 4500 pseudo-OCV segments hold two
#       runs about 6 days apart, with the capacity counter reset between them.

NOMINAL_TEMP_C = 40.0


def _runs(seg, max_gap_s=3600.0):
    """Index ranges of continuous runs: split at time gaps or capacity resets."""
    q = seg.q_mah if seg.is_charge else -seg.q_mah
    breaks = np.where((np.diff(seg.t_s) > max_gap_s) | (np.diff(q) < -0.5 * RATED_CAPACITY_MAH))[0] + 1
    edges = np.concatenate([[0], breaks, [len(q)]])
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]


def last_run(seg):
    """The last continuous run of a segment, with time and capacity re-zeroed."""
    a, b = _runs(seg)[-1]
    t, q = seg.t_s[a:b], seg.q_mah[a:b]
    return Segment(t_s=t - t[0], v=seg.v[a:b], q_mah=q - q[0], temp_c=seg.temp_c[a:b],
                   start=seg.start + np.timedelta64(int(round(seg.t_s[a])), "s"))


def quality_flags(data, temp_tol_c=5.0):
    """One row per flagged (cell, cycle, segment, flag)."""
    import pandas as pd

    rows = []
    for cell, cycles in data.items():
        for cycle, segs in cycles.items():
            for name, s in segs.items():
                t_med = float(np.median(s.temp_c))
                if t_med < 5.0:
                    rows.append((cell, cycle, name, "temp_sensor_fault", t_med))
                elif abs(t_med - NOMINAL_TEMP_C) > temp_tol_c:
                    rows.append((cell, cycle, name, "off_temperature", t_med))
                n_runs = len(_runs(s))
                if n_runs > 1:
                    rows.append((cell, cycle, name, "discontinuity", float(n_runs)))
    return pd.DataFrame(rows, columns=["cell", "cycle", "segment", "flag", "value"])
