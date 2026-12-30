"""Stage the candidate and exercise real publication without touching live readers."""

import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def stage(folder):
    folder.mkdir()
    target = folder / "serving"
    shutil.copytree(
        ROOT / "serving", target, ignore=shutil.ignore_patterns("__pycache__", "node_modules", ".wrangler")
    )
    (folder / "research").symlink_to(ROOT / "research", target_is_directory=True)
    champion = target / "champion.json"
    config = json.loads(champion.read_bytes())
    config.update(model="quarter82_spatial", predictor="station_grid_quarter")
    champion.write_text(json.dumps(config))
    path = target / "thresholds.json"
    policy = json.loads(path.read_bytes())
    policy["coast"]["predictor"] = config["predictor"]
    path.write_text(json.dumps(policy))
    sys.path[:0] = [str(target), str(target / "public"), str(folder), str(ROOT / "research/72-five-minute")]


def check(root):
    folder = root / "reader82"
    stage(folder)
    import grid
    import mobile
    import predictor
    import publish
    import coast72 as archive

    sys.path.insert(0, str(ROOT / "research/76-station-calibration"))
    from replay82 import FUTURE, jobs, open_history

    assert predictor.CHAMPION.config["model"] == "quarter82_spatial"
    with open_history(root / "history.npz") as history:
        matched = history["matched_split"] > 0
        echo = history["x"][matched, 4]
        rows = list(jobs(history, history["issue"][matched]))
    tests = []
    for case, i in enumerate((np.argmax(echo), np.argmin(echo), np.argmax(echo))):
        data = folder / str(case)
        data.mkdir()
        t, paths, wet = rows[i]
        g = grid.build_grid(datetime.fromtimestamp(t, UTC), [archive.decode(p) for p in paths])
        g["published_at"] = t + 10
        m = predictor.CONFIG["coast"]
        coast = dict(
            station="coast",
            issue_time=t,
            published_at=t + 20,
            model=m,
            leads=[dict(model=m, lead_minutes=h, wet_probability=p) for h, p in zip(FUTURE, wet, strict=True)],
        )
        publish.write_atomic(data / "grid.json", g)
        if case == 2:
            assert publish.build(data, t + 119) is None
        else:
            publish.write_atomic(data / "coast.json", coast)
        snap = publish.build(data, t + 120)
        assert "station_rate" not in snap and (snap["coast_cell"] is None) == (case == 2)
        assert publish.build(data, t + 170) == snap
        phones = [
            mobile.forecast(snap, point, "point", t + 120, timeline=True)
            for point in (grid.live.COAST, (32.08, 34.78))
        ]
        tests.append(dict(snapshot=publish.project(snap), phones=phones))
    (folder / "tests.json").write_text(json.dumps(tests, allow_nan=False))


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
