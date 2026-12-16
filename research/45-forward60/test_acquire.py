from datetime import UTC, datetime, timedelta
from unittest.mock import patch
import unittest

import numpy as np

import acquire as a


class AcquisitionTest(unittest.TestCase):
    def test_causal_inputs_and_dry_lock(self):
        slot = datetime(2026, 2, 1, 12, 0, tzinfo=UTC)
        minute = int(slot.timestamp())//60
        field = np.zeros((256, 256), dtype=np.uint8)
        with patch.object(a.radar, "load_frame", return_value=((field, field), {"source":"radar"})) as load, \
             patch.object(a.live_gauge, "fetch", return_value=({}, {"source":"gauge"})) as fetch:
            payload = a.predict(slot)
        self.assertEqual([c.args[0] for c in load.call_args_list],
                         [slot-timedelta(minutes=n) for n in (25, 20, 15, 10)])
        fetch.assert_called_once_with(minute-79, minute-20)
        self.assertEqual(payload["receipts"]["gauge_features"], [0, 0, 0, 1])
        for row in payload["leads"].values():
            self.assertTrue(row["active"])
            self.assertAlmostEqual(sum(row["reference"]), 1)
            np.testing.assert_allclose(row["candidate"], row["reference"], atol=1e-14)
        self.assertFalse(any(payload["echo60"]["repeat_last_echo"].values()))

    def test_motion_uses_its_projected_fields_and_frozen_threshold(self):
        size = 2*a.radar.HALF_SCORE
        growth = np.full((size, size), .4, dtype=np.float32)
        coverage = np.full((size, size), .31, dtype=np.float32)
        rank = np.full((size, size), 7., dtype=np.float32)
        gauge = [1., 2., 3., 0.]
        with patch.object(a.motion, "project60", return_value=(growth, coverage, rank)) as project:
            arms = a.motion_forecasts([], gauge)
        self.assertEqual([c.args[1:] for c in project.call_args_list], [("full",4), ("blend",2)])
        ref, candidate = a.distributions(60, [float(growth[0,0]),float(coverage[0,0]),float(growth[0,0]),*gauge], 7.)
        np.testing.assert_allclose(arms["full_blur4_strength"]["probabilities"], candidate)
        np.testing.assert_allclose(arms["speed_mix_blur2"]["probabilities"], ref)
        self.assertFalse(np.allclose(ref, candidate))
        for arm in arms.values():
            self.assertEqual(set(arm["echo"]), set(a.LATTICE))
            self.assertTrue(all(arm["echo"].values()))

    def test_five_observed_minutes_and_no_future_access(self):
        target = 1700000100
        minute = target//60
        readings = {m: 0. for m in range(minute-4, minute+6)}
        readings[minute+2] = .7
        future = ((int(datetime.now(UTC).timestamp())//60)+5)*60
        with patch.object(a.live_gauge, "fetch", return_value=(readings, {"source":"gauge"})) as fetch:
            verified = a.observations([target, future])
            self.assertEqual(set(verified), {target})
            self.assertEqual(verified[target][0], 4)
            fetch.assert_called_once_with(minute-2, minute+2)
            del readings[minute]
            self.assertEqual(a.observations([target]), {})

    def test_verifying_scan_at_target_and_missing_echo(self):
        target = 1700000100
        field = np.zeros((256, 256), dtype=np.uint8)
        cell = next(iter(a.LATTICE))
        field[a.point(a.LATTICE[cell], 128)] = 1
        with patch.object(a.radar, "load_frame", return_value=((field, field), {"source":"radar"})) as load:
            obs = a.echo_observations([target])
            self.assertEqual(int(load.call_args.args[0].timestamp()), target)
            self.assertTrue(obs[target][0][cell])
            self.assertEqual(len(obs[target][0]), 9)
        with patch.object(a.radar, "load_frame", side_effect=a.radar.RadarUnavailable("404")), \
             self.assertLogs(level="WARNING"):
            self.assertEqual(a.echo_observations([target]), {})


if __name__ == "__main__":
    unittest.main()
