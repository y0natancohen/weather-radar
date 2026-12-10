"""Fingerprint the local study inputs, fitted models and paired prediction packets."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path

from sources import CACHE, ROOT


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def main(reference):
    here = Path(__file__).resolve().parent
    paths = sorted(
        {
            CACHE / "panel.npz",
            CACHE / "radar.npz",
            here / "municipal.csv.gz",
            here / "coast-correction-fit.json",
            *CACHE.glob("pred-*.npz"),
            *CACHE.glob("fits-*/*.pkl"),
        }
    )
    files = {str(p.relative_to(ROOT)): digest(p) for p in paths}
    files["phase46_reference_npz"] = digest(reference)
    (here / "fingerprints.json").write_text(json.dumps(files, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    main(parser.parse_args().reference)
