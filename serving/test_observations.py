import json
import sqlite3
import subprocess
import sys
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import eyewitness as obs
from import_home_reports import import_reports


class ObservationTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "observations.sqlite3"
        self.home = (0.0, 5.0)
        self.base = 1600000000000
        obs.initialize(self.path)

    def tap(self, condition, minutes, location=None):
        return dict(id=str(uuid.uuid4()), condition=condition, observed_at=self.base + minutes * 60000,
                    location=location if location is not None or condition == "no data" else {"place": "home"})

    def save(self, tap, now=None):
        return obs.save(self.path, tap, self.home, now if now is not None else tap["observed_at"])

    def test_sparse_labels_and_age(self):
        self.assertIsNone(obs.status(self.path, self.base)["latest"])
        taps = [self.tap(c, m) for c, m in [("light", 0), ("light", 15), ("no data", 22), ("dry", 50)]]
        for tap in taps:
            self.save(tap)
        now = self.base + 70 * 60000
        rows = list(obs.export_rows(self.path, "intervals", now))
        self.assertEqual([(r["condition"], (r["valid_from"] - self.base)//60000,
                           (r["valid_until"] - self.base)//60000) for r in rows],
                         [("light", 0, 15), ("light", 15, 22), ("dry", 50, 70)])
        self.assertTrue(all(r["observed_at"] == r["valid_from"] for r in rows))
        self.assertEqual(obs.status(self.path, now)["latest"]["expires_at"], now)
        raw = list(obs.export_rows(self.path, "events", now))
        self.assertEqual([r["id"] for r in raw], [t["id"] for t in taps])
        self.assertEqual(raw[2]["latitude"], None)
        self.assertEqual(raw[0]["source"], "eyewitness")

    def test_order_cutoff_and_phone_location(self):
        earlier = self.tap("moderate", 0)
        at_edge = self.tap("light", 20, {"latitude": 1, "longitude": 2, "accuracy": 4,
                                          "fix_at": self.base + 20 * 60000})
        late = self.tap("heavy", 41)
        self.save(at_edge)
        result = self.save(earlier, at_edge["observed_at"] + 10)
        self.assertEqual(result["latest"]["id"], at_edge["id"])
        self.assertEqual(result["receipt"]["id"], earlier["id"])
        self.save(late)
        rows = list(obs.export_rows(self.path, "intervals", late["observed_at"] + 1))
        self.assertEqual(rows[0]["valid_until"], at_edge["observed_at"])
        self.assertEqual(rows[1]["valid_until"], self.base + 40 * 60000)
        self.assertEqual((rows[1]["latitude"], rows[1]["place"]), (1, "current"))
        self.assertEqual(rows[2]["valid_until"], late["observed_at"] + 1)

    def test_idempotence_concurrent_retry_and_collision(self):
        tap = self.tap("very light", 0)
        with ThreadPoolExecutor(max_workers=5) as pool:
            replies = list(pool.map(self.save, [tap] * 5))
        self.assertEqual(len(set(r["receipt"]["id"] for r in replies)), 1)
        obs.initialize(self.path)
        later = self.base + 86400001
        self.assertEqual(self.save(tap, later)["receipt"]["expires_at"], self.base + 1200000)
        self.assertEqual(len(list(obs.export_rows(self.path, "events", later))), 1)
        with self.assertRaises(obs.Error) as err:
            self.save(dict(tap, condition="heavy"))
        self.assertEqual(err.exception.status, 409)

    def test_validate_inputs_and_limit(self):
        for tap in [self.tap("wet", 0), dict(self.tap("dry", 0), id="bad"),
                    self.tap("light", 0, {"latitude": float("nan")}),
                    self.tap("dry", 0, {"latitude": 1, "longitude": 2, "accuracy": 5, "fix_at": 1}),
                    self.tap("no data", 0, {"place":"home"}), self.tap("heavy", 5)]:
            with self.assertRaises(obs.Error):
                self.save(tap, self.base)
        for _ in range(obs.WRITES_PER_MINUTE):
            self.save(self.tap("light", 0))
        with self.assertRaises(obs.Error) as err:
            self.save(self.tap("light", 0))
        self.assertEqual(err.exception.status, 429)

    def test_chat_import_preserves_gaps_and_is_repeatable(self):
        rows = []
        for stamp, condition in [("08:00:00", "rain"), ("08:29:00", "rain_stopped")]:
            at = "2025-01-01T" + stamp + "+02:00"
            rows.append(dict(observed_at=at, reported_at=at, condition=condition, intensity="light"))
        log = dict(source="eyewitness", location="home", episodes=[dict(observations=rows)])
        for _ in range(2):
            import_reports(self.path, log, self.home)
        cutoff = 2000000000000
        self.assertEqual([r["condition"] for r in obs.export_rows(self.path, "events", cutoff)],
                         ["light", "no data"])
        segment, = obs.export_rows(self.path, "intervals", cutoff)
        self.assertEqual(segment["valid_until"] - segment["valid_from"], obs.WINDOW)
        self.assertEqual(segment["source"], "eyewitness_chat")

    def test_deterministic_ties_and_cli(self):
        self.save(self.tap("light", 0))
        last = self.tap("no data", 0)
        self.save(last)
        args = [sys.executable, str(Path(obs.__file__)), "--db", str(self.path), "--export"]
        self.assertEqual(subprocess.check_output(args + ["intervals"]), b"")
        rows = [json.loads(line) for line in subprocess.check_output(args + ["events"]).splitlines()]
        self.assertEqual([r["condition"] for r in rows], ["light", "no data"])
        self.assertEqual(obs.status(self.path, self.base)["latest"]["id"], last["id"])
        with self.assertRaises(sqlite3.OperationalError):
            obs.status(self.path.with_name("missing"), self.base)
