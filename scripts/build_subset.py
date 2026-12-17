"""Rebuild data/oxford_subset.npz from the full Oxford dataset.

    python scripts/build_subset.py            # 1000 points per segment
    python scripts/build_subset.py --points 2000

The full file must be at data/raw/Oxford_Battery_Degradation_Dataset_1.mat
(see scripts/fetch_full_dataset.py).
"""

import argparse

import numpy as np

from celldiag import oxford


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", type=int, default=1000)
    args = ap.parse_args()

    full = oxford.load_full()
    arrays = oxford.build_subset(full, n_points=args.points)
    np.savez_compressed(oxford.SUBSET_PATH, **arrays)
    size_mb = oxford.SUBSET_PATH.stat().st_size / 1e6
    print(f"Wrote {oxford.SUBSET_PATH} ({size_mb:.1f} MB, {len(arrays)} arrays)")


if __name__ == "__main__":
    main()
