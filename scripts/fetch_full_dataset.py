"""Get the full Oxford Battery Degradation Dataset 1 (about 266 MB).

The file is hosted by the University of Oxford Research Archive (ORA):
    https://ora.ox.ac.uk/objects/uuid:03ba4b01-cfed-46d3-9b1a-7d4a7bdf6fac

Download Oxford_Battery_Degradation_Dataset_1.mat from that page into
data/raw/, then verify it:

    python scripts/fetch_full_dataset.py --verify

If you have a direct download link for the file, this script can fetch it:

    python scripts/fetch_full_dataset.py --url <direct link to the .mat file>
"""

import argparse
import hashlib
import urllib.request

from celldiag import oxford

ORA_PAGE = "https://ora.ox.ac.uk/objects/uuid:03ba4b01-cfed-46d3-9b1a-7d4a7bdf6fac"
SHA256 = "a8f0b928f4ea77d7ba98b97194b78cc77336f2338fee8b57573d043f0cf26781"


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", help="direct download link to the .mat file")
    ap.add_argument("--verify", action="store_true", help="only check the checksum of an existing file")
    args = ap.parse_args()

    path = oxford.FULL_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    if args.url and not args.verify:
        print(f"Downloading to {path} ...")
        urllib.request.urlretrieve(args.url, path)
    if not path.exists():
        print(f"File not found at {path}.\nDownload it from {ORA_PAGE}")
        raise SystemExit(1)
    ok = sha256(path) == SHA256
    print("Checksum OK" if ok else "Checksum does not match the version this repo was built from")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
