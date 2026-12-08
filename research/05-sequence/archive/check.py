"""Verify frozen metadata against source files and earlier radar archives."""
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PATHS = ("manifest.json", "supplemental-manifest.json")


def check():
    verified = []
    current = set()
    for filename, frames_per_origin in zip(PATHS, (9, 2), strict=True):
        path = ROOT / filename
        data = json.loads(path.read_text())
        assert len(data["origins"]) == 223
        assert len(data["frames"]) == 223 * frames_per_origin
        assert all(len(targets) == frames_per_origin for targets in data["origins"].values())
        usable = {
            stamp for stamp, targets in data["origins"].items()
            if all(data["frames"][key]["status"] == "ok" for key in targets)
        }
        assert usable == set(data["usable"])
        for key, row in data["frames"].items():
            if row["status"] == "ok":
                assert sha256((ROOT / "cache" / (key + ".png")).read_bytes()).hexdigest() == row["sha256"]
        assert current.isdisjoint(data["frames"])
        current.update(data["frames"])
        verified.append(usable)
        print(filename, len(usable), sha256(path.read_bytes()).hexdigest())
    for path in (ROOT.parents[1]).rglob("*manifest*.json"):
        if ROOT.parents[0] in path.parents:
            continue
        old = json.loads(path.read_text())
        old_keys = old["frames"] if "frames" in old else old
        assert current.isdisjoint(old_keys), path
    print("common eleven-frame cases", len(verified[0] & verified[1]))
    print("distinct usable core dates", len({key[:8] for key in verified[0]}))


if __name__ == "__main__":
    check()
