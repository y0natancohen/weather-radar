"""Run the phase 42 model comparison on the ten-minute peak target."""
from pathlib import Path
import sys

from ground_truth import OFFSETS, labels

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "42-centered"))
import trials

if __name__ == "__main__":
    trials.main(labeler=labels, offsets=OFFSETS, output=HERE)
