"""Estimate Brier over known-label cases including radar outages using a common frozen fallback."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
POINT = HERE.parent / "07-point"
sys.path.insert(0, str(POINT))
from tournament import predict


def main():
    rows = json.loads((HERE / "manifest.json").read_text())["rows"]
    scored = json.loads((HERE / "scores.json").read_text())["panels"]
    climate = json.loads((POINT / "lock.json").read_text())["climatology"]
    probability = float(predict([dict(age=10, horizon=5, features={})], climate)[0])
    summary = {}
    for key in ("weighted", "calendar"):
        eligible = [r for r in rows if r[key] and r["y"] is not None]
        kept = [r for r in eligible if r["supported"]]
        missing = [r for r in eligible if not r["supported"]]
        def weight(r):
            return r["weight"] if key == "weighted" else 1
        def mass(sample):
            return sum(weight(r) for r in sample)
        if len(kept) != scored[key]["paired"]:
            raise ValueError(f"Different supported sample for {key}")
        missing_loss = sum(weight(r) * (probability-r["y"])**2 for r in missing)
        scores = scored[key]["metrics"]["scores"]
        total_loss = {name: (v["brier"]*mass(kept)+missing_loss)/mass(eligible)
                      for name,v in scores.items()}
        coverage = {}
        for label, y in (("wet", 1), ("dry", 0)):
            selected = [r for r in eligible if r["y"] == y]
            coverage[label] = dict(known=len(selected), supported=sum(r["supported"] for r in selected),
                                   weighted_coverage=(mass([r for r in selected if r["supported"]])/mass(selected)
                                                      if selected else None))
        summary[key] = dict(coverage=coverage, fallback_probability=probability,
                            all_known_label_brier=total_loss, missing_loss_contribution=missing_loss/mass(eligible),
                            skill_vs_growth=1-total_loss["challenger"]/total_loss["growth"])
    (HERE/"coverage.json").write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    main()
