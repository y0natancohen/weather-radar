import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import timing
from timing import evaluate, transitions


class TimingTests(unittest.TestCase):
    def test_shortest_confirmable_path_requires_two_binary_scans(self):
        paths = np.array([[1, 1], [1, 0], [0, 1]], bool)
        times, counts = transitions(paths)
        np.testing.assert_array_equal(times, [5, 0, 0])
        self.assertEqual(counts["right_censored"], 2)
        for bad in (paths[:, :1], paths.astype(int), paths[:, :, None]):
            with self.assertRaisesRegex(
                ValueError, "^need at least two binary future scans per path$"
            ):
                transitions(bad)

    def test_first_sustained_change_spikes_and_unconfirmed_tail(self):
        paths = np.array(
            [
                [1, 1, 0, 1, 0, 0],
                [1, 0, 1, 1, 0, 0],
                [0, 0, 1, 0, 0, 1],
                [0, 0, 0, 0, 1, 1],
            ],
            bool,
        )
        times, counts = transitions(paths)
        np.testing.assert_array_equal(times, [5, 15, 0, 25])
        self.assertEqual(counts["false_starts"], 2)
        self.assertEqual(counts["paths_with_false_starts"], 2)
        self.assertEqual(counts["pending_at_cutoff"], 1)
        self.assertEqual(counts["right_censored"], 1)
        self.assertEqual(counts["confirmed"], 3)

    def test_arrivals_clearances_and_unmatched(self):
        obs = np.zeros((1, 15, 9), np.int8)
        obs[0, 2:, 0:2] = 1
        obs[0, :4, 3] = 1
        obs[0, 5:, 4] = 1
        forecasts = np.zeros((1, 2, 14, 9), bool)
        forecasts[0, 0, 0:, 0] = True
        forecasts[0, 0, 2:, 2] = True
        forecasts[0, 0, :4, 3] = True
        out = evaluate(obs, forecasts, ["moving", "quiet"])
        arrival = out["25"]["arrival"]
        self.assertEqual(arrival["paths"], 8)
        self.assertEqual(arrival["observed"]["pending_at_cutoff"], 1)
        self.assertEqual(arrival["observed"]["confirmed"], 2)
        self.assertEqual(out["40"]["arrival"]["observed"]["confirmed"], 3)
        moving = arrival["methods"]["moving"]
        self.assertEqual(moving["matched"], 1)
        self.assertEqual(moving["false"], 1)
        self.assertEqual(moving["missed"], 1)
        self.assertEqual(moving["neither"], 5)
        self.assertEqual(moving["bias_min"], -5)
        self.assertEqual(moving["mae_min"], 5)
        self.assertEqual(moving["within_5_min"], 1)
        self.assertEqual(moving["within_5_fraction_union"], 1 / 3)
        self.assertIsNone(arrival["methods"]["quiet"]["mae_min"])
        self.assertEqual(out["25"]["clearance"]["methods"]["moving"]["missed"], 1)
        self.assertEqual(out["40"]["clearance"]["methods"]["moving"]["bias_min"], 5)
        json.dumps(out, allow_nan=False)

    def test_gap_excludes_only_affected_cutoffs(self):
        obs = np.zeros((4, 15, 9), np.int8)
        obs[0, 6] = -1
        obs[1, 1] = -1
        obs[2, 5] = -1
        obs[3, 1:] = 1
        obs[3, 14] = -1
        out = evaluate(obs, np.zeros((4, 1, 14, 9), bool), ["still"])
        self.assertEqual(out["25"]["complete_origins"], 2)
        self.assertEqual(out["25"]["arrival"]["observed"]["confirmed"], 9)
        self.assertEqual(out["40"]["missing_origins"], 3)
        self.assertEqual(out["70"]["arrival"]["paths"], 0)
        self.assertEqual(out["70"]["arrival"]["methods"]["still"]["missed"], 0)
        self.assertIsNone(
            out["70"]["clearance"]["methods"]["still"]["within_5_fraction_union"]
        )

    def test_shared_matches_hold_hit_set_constant(self):
        obs = np.zeros((1, 15, 9), np.int8)
        obs[0, 2:, :3] = 1
        forecasts = np.zeros((1, 2, 14, 9), bool)
        forecasts[0, 0, 0:, 0] = True
        forecasts[0, 0, 2:, 1] = True
        forecasts[0, 1, 1:, 1] = True
        forecasts[0, 1, :, 2] = True
        forecasts[0, :, :, 3] = True
        state = evaluate(obs, forecasts, ["combined", "spread"])["25"]
        self.assertEqual(state["arrival"]["methods"]["combined"]["false"], 1)
        self.assertEqual(state["arrival"]["common_matches"], 1)
        self.assertEqual(
            state["arrival"]["common_mae_min"], {"spread": 0, "combined": 5}
        )
        self.assertIsNone(state["clearance"]["common_mae_min"]["combined"])

    def test_invalid_paths_or_methods(self):
        obs = np.zeros((1, 15, 9), np.int8)
        missing_initial = obs.copy()
        missing_initial[0, 0, 0] = -1
        lattice = np.zeros((1, 2, 14, 9), bool)
        names = ["still", "spread"]
        for case in (
            (missing_initial, lattice, names),
            (obs + 2, lattice, names),
            (obs[:, :-1], lattice, names),
            (obs, lattice[:, :, :-1], names),
            (obs, lattice.astype(int), names),
            (obs, lattice, ["still", "still"]),
            (obs, lattice[:, :0], []),
        ):
            with self.assertRaisesRegex(
                ValueError, "^invalid observation, method or forecast layout$"
            ):
                evaluate(*case)


class TimingReplayTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.multiple(timing, OUT=self.root, RESULTS=self.root))
        self.lock = self.enterContext(patch.object(timing, "locked_selection"))
        issues = {"202601010030": "a", "202601010000": "a"}
        self.digest = sha256(json.dumps(issues, sort_keys=True).encode()).hexdigest()
        self.write("splits", {"confirmation": issues})
        self.write(
            "inventory", {"confirmation": {"digest": self.digest, "continuous": 2}}
        )
        (self.root / "confirmation").mkdir()

    def write(self, name, data):
        (self.root / f"{name}.json").write_text(json.dumps(data))

    def shard(self, minute, **changes):
        data = {
            "signature": "frozen",
            "steps": np.arange(1, 15),
            "keys": [f"2026010100{minute}"],
            "names": ["spread", "combined"],
            "obs": np.zeros((1, 15, 9), np.int8),
            "lattice": np.zeros((1, 2, 14, 9), bool),
        }
        np.savez(self.root / "confirmation" / f"{minute}.npz", **(data | changes))

    def test_confirmation_requires_locked_selection_and_complete_replay(self):
        with self.assertRaisesRegex(
            FileNotFoundError, "no replay shards for confirmation"
        ):
            timing.run("confirmation")
        self.lock.assert_called_once_with()
        self.shard("00")
        self.shard("30")
        self.write("freeze", {"signature": "frozen"})
        self.assertEqual(timing.run("confirmation")["split_digest"], self.digest)
        self.write("freeze", {"signature": "different"})
        with self.assertRaisesRegex(ValueError, "frozen signature in confirmation"):
            timing.run("confirmation")
        self.write("splits", {"confirmation": {}})
        with self.assertRaisesRegex(ValueError, "stale split for confirmation"):
            timing.run("confirmation")

    def test_rejects_inconsistent_shards(self):
        self.shard("00")
        missing = np.zeros((1, 15, 9), np.int8)
        missing[0, -1] = -1
        for changes, message in (
            ({"signature": "other"}, "mixed replay signatures"),
            ({"steps": np.arange(14)}, "wrong leads"),
            ({"names": ["combined", "spread"]}, "inconsistent method order"),
            ({"keys": np.array(["202601010030"], dtype=object)}, "allow_pickle=False"),
            ({"keys": ["202601010000"]}, "replay issues differ"),
            ({"obs": missing[:0]}, "incorrect row count"),
            ({"lattice": np.zeros((2, 2, 14, 9), bool)}, "incorrect row count"),
            ({"obs": missing}, "incorrect number of complete sequences"),
        ):
            with self.subTest(message=message):
                self.shard("30", **changes)
                with self.assertRaisesRegex(ValueError, message):
                    timing.run("confirmation")
