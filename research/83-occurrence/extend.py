"""Evaluate the unchanged Phase 72 occurrence network at untrained anchor leads."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
from experts import GRID, archive, checked_inputs, replay82
from coast_data import open_history

LEADS = (15, 30, 55, 60)
STEPS = [(h + 10) // 5 for h in LEADS]
REGION = GRID.regional
MOTION = REGION.motion


def project(job):
    t, paths, _ = job
    frames = [archive.decode(p) for p in paths]
    fields = None
    if any(mask.any() for mask, _ in frames[-2:]):
        fields = GRID.live.features(frames, (2, 5, 8, 14))
    _, context, flow = REGION._design(frames, fields)
    trajectories = [
        REGION.learned.tr.forecast(frames, flow[k], STEPS) for k in ("rank", "lk")
    ]
    x, y = np.subtract(GRID.live.pixel(*GRID.live.COAST), GRID.live.CENTER) + 31
    inputs = []
    probability = MOTION.probability

    def observe(features):
        inputs.append(features[y, x].copy())
        return probability(features)

    # Validate the native fit before extending the query times in this worker.
    MOTION.model()
    with (
        patch.object(MOTION, "LEADS", LEADS),
        patch.object(MOTION, "probability", observe),
    ):
        result = MOTION.predict(*context, trajectories)
    return t, [result[str(h)][y][x] for h in LEADS], inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("history", type=Path)
    parser.add_argument("experts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.source
    issues, direct = checked_inputs(source, args.history)
    with np.load(args.experts) as data:
        np.testing.assert_array_equal(data["issue"], issues)
        expected = data["motion"][:, -1]
    linear = replay82.predictor.blend(direct[:, 6], direct[:, 12], 25 / 30)
    np.testing.assert_array_equal((linear + expected) / 2, direct[:, 11])

    with open_history(args.history) as bank, ProcessPoolExecutor(
        6, initializer=GRID.live.cv2.setNumThreads, initargs=(1,)
    ) as pool:
        tasks = replay82.jobs(bank, issues)
        rows = []
        for i, row in enumerate(pool.map(project, tasks, chunksize=4)):
            rows.append(row)
            if i % 100 == 0:
                print("Projected", i + 1, flush=True)
    stamps, p, inputs = map(np.asarray, zip(*rows, strict=True))
    np.testing.assert_array_equal(stamps, issues)
    np.testing.assert_array_equal(inputs.shape, (len(issues), 4, 42))
    np.testing.assert_array_equal(
        inputs[:, :, 0], np.broadcast_to(np.array(LEADS) / 60, p.shape)
    )
    np.testing.assert_allclose(MOTION.probability(inputs), p, rtol=0, atol=1e-13)
    print("Raw +55 maximum absolute difference", np.abs(p[:, 2] - expected).max())
    np.testing.assert_array_equal(p[:, 2], expected)
    if not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Invalid extended motion probability")
    with args.output.open("xb") as stream:
        np.savez_compressed(
            stream,
            issue=stamps,
            p=p[:, [0, 1, 3]],
            p55=p[:, 2],
            inputs=inputs,
            leads=LEADS,
        )


if __name__ == "__main__":
    main()
