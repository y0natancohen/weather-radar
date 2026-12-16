from __future__ import annotations

import io
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

import auxiliary as a
from PIL import Image
from source_store import Record, SourceStore


class AuxiliaryTest(unittest.TestCase):
    day = int(datetime(2026, 12, 11, tzinfo=UTC).timestamp())

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = SourceStore(Path(folder.name))
        self.issue = self.day + 14 * 3600

    def production(self, issue, when, probability=0.2):
        self.store.save_issue(
            "production_coast",
            issue,
            {
                "issue_time": issue,
                "model": a.CHAMPION,
                "station": "coast",
                "archived_at": when,
                "leads": [
                    {"lead_minutes": h, "wet_probability": probability}
                    for h in a.p.LEADS
                ],
            },
        )

    def test_invalid_values_cannot_be_clipped_to_dry(self):
        for value in (True, False, float("nan"), float("inf"), "-inf"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                a.bounded(value, 1)
        self.assertIsNone(a.bounded(None, 1))
        self.assertEqual(a.bounded(0, 1), 0)

    def test_exact_receipt_times_delays_and_ineligible_revisions(self):
        t = self.issue
        self.production(t, t + 20.1)
        observation = t - 20 * 60
        metar = {"relh": 90, "vsby": 4.0, "sknt": 10.0, "rain": 1}
        self.store.put("metar", [Record("LLBG", observation, metar)], received=t - 1)
        self.store.put(
            "metar", [Record("LLBG", observation, dict(metar, rain=0))], received=t + 1
        )
        self.store.put(
            "metar",
            [Record("LLBG", observation + 60, dict(metar, rain=0))],
            received=t - 1,
        )
        for lag, value in [(1800, 153), (3600, 51)]:
            buf = io.BytesIO()
            Image.new("L", (160, 112), value).save(buf, format="PNG")
            self.store.tile(
                "infrared", "mtg_fd:ir105_hrfi", t - lag, buf.getvalue(), received=t - 1
            )
        body = {
            "model": "gfs_seamless",
            "previous_day": 1,
            "fields": {"precipitation": 2.0},
        }
        hour = t + 3600
        self.store.put("gfs", [Record("onshore", hour, body)], received=t - 3)
        self.store.put("gfs", [Record("offshore", hour, body)], received=t + 1)
        sonde = {
            "profile": [
                {
                    "pressure_hPa": "850",
                    "relative humidity_%": "80",
                    "wind speed_m/s": "10",
                }
            ]
        }
        self.store.put(
            "sounding",
            [
                Record("40179", t - 22 * 3600 - 1, sonde),
                Record("40179", t - 210 * 60 + 1, sonde),
            ],
            received=t - 1,
        )
        self.assertIsNone(a.capture(self.store, t, lambda: t + 5))
        packet = a.capture(self.store, t, lambda: t + 24.2)
        self.assertEqual(packet["read_started_at"], t + 24.2)
        self.assertEqual(packet["champion"]["captured_at"], t + 20.1)
        f = packet["features"]
        self.assertEqual(f["15"]["metar"], [0.9, 0.4, 0.5, 1])
        self.assertAlmostEqual(f["15"]["infrared"][0], 0.6)
        self.assertAlmostEqual(f["15"]["infrared"][1], 0.4)
        self.assertEqual(f["15"]["sounding"], [None, None])
        self.assertTrue(all(v is None for v in f["15"]["gfs"]))
        self.assertEqual(f["60"]["gfs"][0], 0.4)
        self.assertIsNone(f["60"]["gfs"][5])
        self.assertTrue(all(r["received"] <= t for r in packet["input_revisions"]))
        self.assertEqual(a.capture(self.store, t, lambda: t + 200), packet)
        self.production(t + 300, t + 599.99)
        times = iter([t + 599.99, t + 600.02])
        self.assertIsNone(a.capture(self.store, t + 300, lambda: next(times)))
        self.assertIsNone(self.store.get_issue(a.PACKETS, t + 300))
        self.production(t + 600, t + 900)
        self.assertIsNone(a.champion(self.store, t + 600, t + 901))

    def add_labels(self, issue, y, received):
        rows = [
            Record("299", issue + (h + m) * 60, float(y))
            for h in a.p.LEADS
            for m in range(-4, 6)
        ]
        self.store.put("coast_minute", rows, received=received)

    def fit_rows(self):
        for d in range(4):
            for i in range(12):
                issue = self.day + d * a.p.DAY + 90 * 60 * i
                outcome = i % 2
                self.production(issue, issue + 20)
                self.store.put(
                    "metar",
                    [
                        Record(
                            "LLBG",
                            issue - 20 * 60,
                            {"relh": 100, "vsby": 1.0, "sknt": 5.0, "rain": outcome},
                        )
                    ],
                    received=issue,
                )
                a.capture(self.store, issue, lambda issue=issue: issue + 30)
                self.add_labels(issue, outcome, issue + 90 * 60)
        return a.fit(self.store, self.day, self.day + 14 * a.p.DAY)

    def test_fit_and_forward_score_only_saved_predictions(self):
        model = self.fit_rows()
        model["fitted_at"] = model["training_end"] + 10
        t = model["evaluation_start"]
        for fit in model["models"].values():
            self.assertTrue(fit["ready"])
            self.assertEqual(fit["n"], 48)
            self.assertEqual(fit["wet_days"], 4)
            self.assertEqual(set(fit["arms"]), set(a.ARMS))
        self.production(t, t + 15)
        self.store.put(
            "metar",
            [
                Record(
                    "LLBG",
                    t - 20 * 60,
                    {"relh": 100, "vsby": 1.0, "sknt": 5.0, "rain": 1},
                )
            ],
            received=t,
        )
        result = a.tick(self.store, model, lambda: t + 25)
        self.assertEqual(result["status"], "predicted")
        self.assertEqual(a.tick(self.store, model, lambda: t + 200), result)
        self.production(t + 300, t + 315)
        self.add_labels(t, 1, t + 7200)
        score = a.score(self.store, model, t, t + 600, t + 3 * a.p.DAY)["leads"]["15"]
        self.assertEqual(
            (score["scheduled"], score["timely_champion"], score["archived_shadow"]),
            (2, 2, 1),
        )
        self.assertEqual(score["paired"]["without_metar/source_present"]["paired"], 1)
        self.assertEqual(
            score["paired"]["without_sounding/source_present"]["paired"], 0
        )
        self.assertGreater(score["paired"]["without_metar/all"]["brier_gain_full"], 0)
        self.assertIsNone(score["paired"]["calibration/all"]["utc_day_95pct"])

    def test_served_policy_reconciles_all_labelled_slots(self):
        model = self.fit_rows()
        model["fitted_at"] = model["training_end"] + 10
        t = model["evaluation_start"]
        for offset in (0, 300, 600):
            self.add_labels(t + offset, 1, t + 7200)
        self.production(t, t + 20)
        self.production(t + 300, t + 360, probability=0.7)
        self.production(t + 600, t + 910, probability=0.9)
        a.tick(self.store, model, lambda: t + 40)
        # The second snapshot was captured before the deadline but the shadow job missed it.
        # The third snapshot was late and cannot be substituted as an on-time forecast.
        s = a.score(self.store, model, t, t + 900, t + 3 * a.p.DAY)["leads"]["15"]
        policy = s["served_policy"]["full"]
        self.assertEqual(
            (
                policy["labelled"],
                policy["shadow_used"],
                policy["production_fallback"],
                policy["unavailable"],
                policy["scored"],
            ),
            (3, 1, 1, 1, 2),
        )
        self.assertAlmostEqual(policy["coverage_of_labelled"], 2 / 3)
        self.assertAlmostEqual(
            policy["brier"], (s["arms"]["full"]["brier"] + 0.3**2) / 2
        )
        self.assertAlmostEqual(
            policy["paired_gain_over_production"],
            s["production_brier"] - policy["brier"],
        )

    def test_score_rejects_misfiled_model_or_issue(self):
        model = {
            "evaluation_start": self.issue,
            "fitted_at": self.issue - 1,
            "models": {str(h): {"ready": False, "source_cases": {}} for h in a.p.LEADS},
        }
        key = a.run_key(model)
        for i, changed in enumerate(
            ("run", "issue_time", "input_issue", "champion", "clock")
        ):
            with self.subTest(changed=changed):
                t = self.issue + i * 300
                self.production(t, t + 20)
                # Deliberately bypass the writer to exercise archive validation.
                features, refs = a.features(self.store, t)
                base = a.champion(self.store, t, t + 30)
                packet = {
                    "issue_time": t - 300 if changed == "input_issue" else t,
                    "input_as_of": t,
                    "read_started_at": t + 21,
                    "read_finished_at": t + 25,
                    "champion": base,
                    "features": features,
                    "input_revisions": refs,
                }
                self.store.save_issue(a.PACKETS, t, packet)
                pred = a.predict(model, packet)
                if changed == "champion":
                    pred["15"]["champion"] = 0.99
                saved = {
                    "issue_time": t + 300 if changed == "issue_time" else t,
                    "run": "different-run" if changed == "run" else key,
                    "published_at": t + 23 if changed == "clock" else t + 30,
                    "champion_captured_at": t + 20,
                    "input_packet_digest": a.p.digest(packet),
                    "predictions": pred,
                }
                self.store.save_issue(key, t, saved)
                with self.assertRaisesRegex(ValueError, "Invalid"):
                    a.score(self.store, model, t, t + 300, t + 3 * a.p.DAY)

    def test_immature_fits_freeze_and_abstain(self):
        model = a.fit(self.store, self.day, self.day + 14 * a.p.DAY)
        self.assertEqual(sum(fit["ready"] for fit in model["models"].values()), 0)
        model["fitted_at"] = model["training_end"] + 100
        t = model["evaluation_start"]
        self.production(t, t + 5)
        self.assertEqual(
            a.tick(self.store, model, lambda: t + 7)["status"], "insufficient_training"
        )
        output = self.store.get_issue(a.run_key(model), t)
        self.assertEqual(output["predictions"]["15"], {"champion": 0.2})
        with self.assertRaises(ValueError):
            a.fit(self.store, self.day, self.day + 13 * a.p.DAY)
