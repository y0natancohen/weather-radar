"""Frozen phase 51 challenger for phase 50's receipt-timed Coast input packet."""

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "50-live-inputs"))
import auxiliary


def forecast(packet, active, fit):
    if packet["champion"]["model"] != auxiliary.CHAMPION:
        raise ValueError("Mismatched Coast champion")
    result = {}
    for lead in ("15", "30", "60"):
        base = packet["champion"]["probability"][lead]
        if type(active[lead]) is not bool or not 0 <= base <= 1:
            raise ValueError("Invalid issue packet")
        if active[lead]:
            offset, x = auxiliary.design(packet, lead, tuple(auxiliary.GROUPS))
            correction = sum(v * w for v, w in zip(x, fit[lead], strict=True))
            updated = float(auxiliary.expit(offset + correction))
            if not math.isfinite(updated):
                raise ValueError("Nonfinite weather correction")
            result[lead] = (base + updated) / 2
        else:
            result[lead] = base
    return result


def load_fit():
    return json.loads((HERE / "fit.json").read_text())["full"]
