"""Get the CALCE INR 18650-20R low-current OCV files (Sample 1, 0, 25 and 45 C).

The files are public on the CALCE battery data page
(https://calce.umd.edu/battery-data, INR 18650-20R, "Low Current OCV"), but the
page gives no license for redistribution, so they are not in this repository.

    python scripts/fetch_calce.py           # try to download all three
    python scripts/fetch_calce.py --check   # only report which files are present

If the download fails (some networks block the site), open the links printed
below in a browser and save the zip files, unchanged, to data/raw/calce/.

Please cite: F. Zheng, Y. Xing, J. Jiang, B. Sun, J. Kim and M. Pecht,
"Influence of different open circuit voltage tests on state of charge online
estimation for lithium-ion batteries," Applied Energy 183 (2016) 513-525.
"""

import argparse
import urllib.request

from celldiag import calce


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    calce.RAW_DIR.mkdir(parents=True, exist_ok=True)

    missing = []
    for temp, info in calce.FILES.items():
        target = calce.path(temp)
        if target.exists():
            print(f"{temp:>3} C  present  {target.name}")
            continue
        if args.check:
            missing.append(info["url"])
            print(f"{temp:>3} C  missing  {info['url']}")
            continue
        try:
            urllib.request.urlretrieve(info["url"], target)
            print(f"{temp:>3} C  downloaded {target.name}")
        except OSError as err:
            missing.append(info["url"])
            print(f"{temp:>3} C  failed ({err.__class__.__name__}): {info['url']}")
    if missing:
        print(f"\nSave the missing files to {calce.RAW_DIR}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
