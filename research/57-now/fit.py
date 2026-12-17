"""Refit the issue-time model on archived Coast projections and score later dates."""
import csv
from datetime import datetime
import gzip
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1] / "serving")]
from rain_target import TARGET, labels
from champion import load_model
from nowcast import features

ZONE = ZoneInfo("Asia/Jerusalem")


def sample():
    with gzip.open(HERE / "projections.csv.gz", "rt") as f:
        minute, growth, rank, persistence = np.loadtxt(f, delimiter=",", skiprows=1).T
    minute = minute.astype(int)
    if np.unique(minute).size != minute.size:
        raise ValueError("Duplicate issue")
    weights = {}
    for path in (HERE.parent / "07-point").glob("*-design.json"):
        weights.update(json.loads(path.read_bytes())["weights"])
    scans = [datetime.fromtimestamp((int(t)-10)*60, ZONE).strftime("%Y%m%d%H%M") for t in minute]
    # A regularly sampled scan can also appear in a stratified panel.
    with gzip.open(HERE.parent / "07-point/features.csv.gz", "rt") as f:
        regular = {row["scan"] for row in csv.DictReader(f)
                   if row["sampling"] in ("cadence", "uniform") and row["scan_lead"] == "10"}
    w = np.array([1 if s in regular else weights[s] for s in scans])
    start = minute.min()-2
    mm = np.full(minute.max()-start+3, np.nan)
    with gzip.open(HERE.parent / "32-maximum/gauge.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            index = int(datetime.fromisoformat(row["target"]).timestamp()//60)-start
            if 0 <= index < len(mm):
                mm[index] = float(row["mm"])
    y = labels(mm, minute-start)
    if (y < 0).any():
        raise ValueError("Missing gauge window")
    train = minute < datetime(2026, 1, 1, tzinfo=ZONE).timestamp()/60
    return growth, rank, persistence, y, w, train


def fit(x, y, w, *, ftol=1e-12):
    def loss(flat):
        b = flat.reshape(x.shape[1], 5)
        logp = log_softmax(x @ b, axis=1)
        penalty = b.copy()
        penalty[0] = 0
        value = -(w[:, None]*y*logp).sum() + (penalty**2).sum()/2
        gradient = x.T @ (w[:, None]*(np.exp(logp)-y)) + penalty
        return value, gradient.ravel()
    result = minimize(loss, np.zeros(x.shape[1]*5), jac=True, method="L-BFGS-B",
                      options={"maxiter": 1000, "ftol": ftol})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x.reshape(-1, 5)


if __name__ == "__main__":
    g, r, p, y, w, train = sample()
    x = features(g, r, p)
    truth = np.eye(5)[y]
    b = fit(x[train], truth[train], w[train])
    print(TARGET)
    print("Training rows", train.sum())
    frozen = np.asarray(json.loads((HERE / "model.json").read_bytes()))
    np.testing.assert_allclose(b, frozen, rtol=1e-4, atol=1e-5)
    old = json.loads((HERE.parent / "07-point/lock.json").read_bytes())["finalist"]["maps"]["5/5"]
    z = (g-old["mean"][0])/old["scale"][0]
    q = 1/(1+np.exp(-old["beta"][0]-old["beta"][1]*z))
    baseline = np.column_stack([1-q, q[:, None]*load_model()[1]])
    coverage = x[:, :2]
    control = softmax(coverage @ fit(coverage[train], truth[train], w[train]), axis=1)
    candidate = softmax(x @ b, axis=1)
    print("Model, Brier, ranked probability score, average rain probability, fraction above 50%")
    for name, mask in [("all", ~train), ("dry", (~train)&(y==0)), ("wet", (~train)&(y>0)),
                       ("strong", (~train)&(r>=5)), ("quiet", (~train)&(g==0))]:
        print(name, mask.sum(), "wet rate", np.average(y[mask]>0, weights=w[mask]))
        for model, forecast in (("previous", baseline), ("coverage", control), ("new", candidate)):
            errors = np.cumsum(forecast[mask]-truth[mask], axis=1)[:, :4]**2
            print(model, np.average(np.column_stack([errors[:,0], errors.mean(1), 1-forecast[mask,0],
                                               forecast[mask,0]<.5]), axis=0, weights=w[mask]))
