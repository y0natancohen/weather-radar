"""Secondary leave-one-role-out refits after the primary selection was locked."""

import argparse
import json
from pathlib import Path

import numpy as np
from blends import ROLES, fit, predict
from panels import CACHE, HERE, load_panel
from study import LOCK, metrics


def without_role(panel, members):
    experts = panel["expert"].copy()
    for key in members:
        experts[key] = panel["champion"]
    return panel | {"expert": experts}


def conditional_loss(data, p, wet):
    y = data["rows"][:, 3]
    active = data["active"]
    strata = [active & (y == wet) & (data["rows"][:, 2] == h) for h in (15, 30, 60)]
    return float(np.mean([np.square(p[m] - wet).mean() for m in strata]))


def main(archive):
    locked = json.loads(LOCK.read_text())
    training = load_panel("select", archive)
    fits = {}
    for role, members in ROLES.items():
        masked = without_role(training, members)
        fits[role] = fit("signed_roles", masked, masked["active"])
    periods = {}
    for period in ("spring", "test", "city"):
        data = load_panel(
            period, archive if period == "test" else CACHE / f"reference-{period}.npz"
        )
        full = predict(locked["fits"]["signed_roles"], data)
        full_loss = metrics(data, full)["active"]["brier"]
        missing = {}
        for role, members in ROLES.items():
            masked = without_role(data, members)
            p = predict(fits[role], masked)
            missing[role] = metrics(data, p)["active"]["brier"] - full_loss
        errors = {}
        for name in ("champion", "signed_roles", "equal_roles", "recalibrate"):
            p = predict(locked["fits"][name], data)
            errors[name] = {
                "dry_brier": conditional_loss(data, p, 0),
                "wet_brier": conditional_loss(data, p, 1),
            }
        periods[period] = {
            "loss_increase_without_role": missing,
            "conditional_active_error": errors,
        }
    (HERE / "diagnostics.json").write_text(json.dumps(periods, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    main(parser.parse_args().archive)
