"""Bundle the private event viewer with local Plotly and indexed radar thumbnails."""

import base64
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
from cases import inputs
from occurrence_data import ROLES, F, load
from PIL import Image, ImageColor
from plotly.offline import get_plotlyjs


def png(arr):
    image = Image.fromarray(arr).convert("P")
    colors = [
        "#102439",
        "#163b58",
        "#185578",
        "#117493",
        "#128997",
        "#19ab9b",
        "#55c6a5",
        "#a4da87",
        "#e2e37e",
        "#ffc956",
        "#ffa245",
        "#fb793e",
        "#ed5151",
        "#da336a",
        "#bd51bf",
        "#eee6ff",
        "#fff",
    ]
    image.putpalette([i for c in colors for i in ImageColor.getrgb(c)])
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def viewer(d, o):
    def get(key):
        with (o / (key + ".csv")).open() as f:
            return list(csv.DictReader(f))

    records = get("windows")
    cases = []
    for i, k in np.argwhere((d.y[:, F] >= 3) | d.burst[:, F]):
        j = F[k]
        row = records[3 * i + k]
        assert row["heavy"] == "True" or row["burst"] == "True"
        target = d.target[i, j]
        ii, jj = np.where((d.target == target) & (np.arange(13) > 0))
        row["timeline"] = [
            [int(lead * 5), float(d.p[ix, lead]), float(d.cut[lead])] for ix, lead in zip(ii, jj, strict=True)
        ]
        row["images"] = [png(x) for x in [*d.r["scans"][i], d.r["projected"][i, k], d.r["obs_scans"][i, k]]]
        row["missing"] = [str(v) for v, b in zip(d.e["aux_names"], d.e["aux_absent"][i, k], strict=True) if b]
        cases.append(row)
    assert sum(row["heavy"] == "True" for row in cases) == 138
    assert sum(row["burst"] == "True" for row in cases) == 69
    assert len(cases) == 182
    series = {}
    for s, name in enumerate(ROLES, 1):
        for j in [0, *F]:
            use = d.split == s
            series[name + str(j * 5)] = {
                "p": d.p[use, j].tolist(),
                "y": d.y[use, j].tolist(),
                "burst": d.burst[use, j].tolist(),
                "cut": d.cut[j],
                "call": d.call[use, j].tolist(),
            }
    curve = []
    for r in get("thresholds"):
        if r["rule"] != "curve" or float(r["threshold"]) in (np.arange(101) / 100):
            curve.append(r)
    payload = {
        "cases": cases,
        "series": series,
        "curve": curve,
        "bins": [r for r in get("reliability") if r["model"] == "release"],
        "scores": [r for r in get("scores") if r["lead"] in ("all", "future", "60", "middle")],
        "calls": [r for r in get("calls") if r["lead"] == "future" and r["rule"] == "fixed"],
    }
    doc = Path(__file__).with_name("viewer.html").read_text()
    content = doc.replace("/*PLOTLY*/", get_plotlyjs()).replace(
        "/*DATA*/", json.dumps(payload, allow_nan=False).replace("</", "<\\/")
    )
    (o / "index.html").write_text(content)


if __name__ == "__main__":
    q, h, o = map(Path, sys.argv[1:])
    d = load(q, h)
    inputs(d, o)
    viewer(d, o)
