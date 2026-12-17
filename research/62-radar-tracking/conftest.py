"""Match pytest's script imports to the dotted paths used by mutmut."""

import sys
from importlib import import_module
from pathlib import Path

import cv2
import numpy as np
import pytest

# OpenCV cannot reuse the parent process’s dispatch queue in forked workers.
cv2.setNumThreads(1)

# The CLI scripts use sibling imports. Several other studies also define
# replay.py. Bind the dependencies before their callers to avoid a second copy.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
for name in (
    "radar_run",
    "fields",
    "inventory",
    "transport",
    "compare",
    "splits",
    "replay",
    "report",
    "archive",
    "timing",
    "consensus",
    "vectors",
    "uncertainty",
    "tracker_benchmark",
    "tracker",
    "audit",
    "boundary",
    "stress",
    "latency",
    "lattice_check",
    "atlas",
    "rain_charts",
):
    sys.modules[name] = import_module(f"research.{HERE.name}.{name}")


@pytest.fixture(autouse=True)
def check_component_input(monkeypatch):
    # OpenCV can segfault on an absent mask before a test can report the defect.
    connected_components = cv2.connectedComponentsWithStats

    def checked(mask, *args, **kwargs):
        assert isinstance(mask, np.ndarray)
        assert mask.ndim == 2 and mask.size and mask.dtype == np.uint8
        return connected_components(mask, *args, **kwargs)

    monkeypatch.setattr(cv2, "connectedComponentsWithStats", checked)
