"""Exercise the registered radar protocol with a private two-issue archive."""

import csv
import io
import json
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import radar_run
import replay
import report
import timing
from compare import paired
from fields import score
from inventory import minute
from splits import events, split


class ProtocolTests(unittest.TestCase):
    def test_clear_hours_cannot_span_missing_scans(self):
        scans = {i * 5: {"active": i in (0, 74)} for i in range(75)}
        del scans[180]
        self.assertEqual(events(scans), {0: 370})

    def test_crossing_event_purges_entire_support(self):
        cut = minute("202603010000")
        data = {
            str(i): {"t": cut + i, "active": i in (-80, 10)} for i in range(-180, 36, 5)
        }
        parts, counts = split(data)
        for block, offsets in (
            ("selection", (-165, -160, -155)),
            ("confirmation", (30, 35)),
        ):
            expected = {str(t): f"day{t}" for t in offsets}
            self.assertEqual(parts[block], expected)
            canonical = json.dumps(expected, sort_keys=True).encode()
            self.assertEqual(counts[block]["digest"], sha256(canonical).hexdigest())

    def test_both_csi_limits_apply_against_each_control(self):
        base = {"fss": 0.5, "brier": 0.1, "central_csi": 0.4, "core_csi": 0.4}
        for control in ("still", "combined"):
            for metric in ("central_csi", "core_csi"):
                with self.subTest(control=control, metric=metric):
                    rows = {
                        "still": base,
                        "combined": base,
                        "rank": {**base, "fss": 0.7},
                    }
                    rows[control] = {**base, metric: 0.42}
                    self.assertEqual(report.choose(rows)["name"], control)
                    rows["rank"][metric] = 0.41
                    self.assertEqual(report.choose(rows)["name"], "rank")

    def test_losses_stay_negative(self):
        wet = np.ones((82, 82), np.float32)
        dry = np.zeros_like(wet)
        losses = paired(score(dry, dry, wet)[None], score(wet, wet, wet)[None], ["a"])
        for metric in ("fss", "csi", "brier"):
            self.assertEqual(losses[metric]["gain"], -1)


class ReplayProtocolTests(unittest.TestCase):
    def setUp(self):
        self.issues = {"selection": "202601021200", "confirmation": "202603021200"}
        self.out = Path(self.enterContext(TemporaryDirectory()))
        self.results = self.out / "results"
        self.results.mkdir()
        (self.out / "decoded").mkdir()
        for module in (radar_run, replay, report, timing):
            self.enterContext(patch.object(module, "OUT", self.out))
        for module in (radar_run, report, timing):
            self.enterContext(patch.object(module, "RESULTS", self.results))
        for cached in (replay.index, replay.read):
            cached.cache_clear()
            self.addCleanup(cached.cache_clear)

        index, parts, manifest = {}, {}, {}
        for block, key in self.issues.items():
            (self.out / block).mkdir()
            parts[block] = {key: "storm" + key}
            manifest[block] = {
                "digest": sha256(
                    json.dumps(parts[block], sort_keys=True).encode()
                ).hexdigest(),
                "continuous": 1,
            }
            for step in range(-3, 15):
                rank = np.zeros((328, 328), np.uint8)
                rank[148:180, 148:180] = 12
                if step > 0:
                    # One more central miss per scan makes the verification clock measurable.
                    rank[164, 156 : 156 + step] = 0
                    if block == "confirmation":
                        # Rounded corners favor blur, exposing any retuning on confirmation.
                        for y in (148, 176):
                            for x in (148, 176):
                                rank[y : y + 4, x : x + 4] = 0
                t = minute(key) + step * 5
                sha = sha256(rank).hexdigest()
                rank.tofile(self.out / "decoded" / f"{sha}.bin")
                index[str(t)] = {
                    "t": t,
                    "sha": sha,
                    "active": True,
                    "area": int((rank > 0).sum()),
                }
        report.dump(self.out / "index.json", index)
        report.dump(self.out / "splits.json", parts)
        manifest["source"] = {
            "index": sha256((self.out / "index.json").read_bytes()).hexdigest()
        }
        report.dump(self.results / "inventory.json", manifest)

    def task(self, block):
        key = self.issues[block]
        return (
            self.out / block,
            [key],
            [minute(key)],
            replay.NAMES,
            replay.STEPS,
            radar_run.signature(),
        )

    def test_hash_includes_ranks_before_any_verification_read(self):
        t = minute(self.issues["selection"])
        target = replay.index()[t + 5]["sha"]
        (self.out / "decoded" / f"{target}.bin").unlink()
        mask = np.zeros((1, 82, 82), np.float32)
        mask[:, 25:57, 25:57] = 1
        expected = sha256(mask)
        expected.update(mask * 12)
        actual = sha256()
        with (
            patch.object(replay.hashlib, "sha256", return_value=actual),
            self.assertRaises(FileNotFoundError),
        ):
            replay.issue(t, ["still"], [1])
        self.assertEqual(actual.digest(), expected.digest())

    def test_replay_clock_and_selection_freeze(self):
        with self.assertRaisesRegex(
            ValueError, "^Run the selection report before opening confirmation$"
        ):
            report.report("confirmation")
        for block in self.issues:
            task = self.task(block)
            interrupted = task[0] / f"{task[1][0]}.tmp"
            interrupted.write_bytes(b"partial replay")
            with (
                patch.object(replay, "time") as clock,
                patch.object(
                    replay.cv2, "setNumThreads", wraps=replay.cv2.setNumThreads
                ) as threads,
            ):
                clock.monotonic.side_effect = [100, 102.5]
                self.assertEqual(replay.shard(task), 2.5)
                threads.assert_called_once_with(1)
            self.assertFalse(interrupted.exists())
            self.assertEqual(replay.shard(task), 0)
            stats, valid, flags, keys, _, origins, signature, bank = report.collect(
                block
            )
            self.assertEqual(flags.dtype, np.bool_)
            with np.load(task[0] / f"{keys[0]}.npz") as raw:
                self.assertEqual(
                    bank, sha256(str(raw["hashes"][0]).encode()).hexdigest()
                )
            self.assertEqual(keys, [self.issues[block]])
            self.assertEqual(origins.tolist(), [minute(keys[0])])
            self.assertEqual(valid.tolist(), [[True] * 14])
            self.assertTrue(np.isfinite(stats).all())
            with redirect_stdout(io.StringIO()) as console:
                report.report(block)
            lines = iter(console.getvalue().splitlines())
            frozen = radar_run.locked_selection()
            self.assertEqual(frozen["signature"], signature)
            self.assertEqual(set(frozen["leads"]), {"15", "30", "60"})
            result = json.loads((self.results / f"{block}.json").read_text())
            self.assertEqual(result["bank"], bank)
            self.assertEqual(result["signature"], signature)
            private = json.loads((self.out / f"{block}.json").read_text())
            times = timing.run(block)
            self.assertEqual(times["replay_signature"], signature)
            self.assertEqual(set(times["scan_minutes"]), {"25", "40", "70"})
            for lead, step in (("15", 5), ("30", 8), ("60", 14)):
                detail = result["leads"][lead]
                full = private["leads"][lead]
                self.assertEqual(private["signature"], signature)
                self.assertIn("points", full["scores"]["still"]["lattice"])
                self.assertNotIn("points", detail["scores"]["still"]["lattice"])
                for zone in ("central", "ring"):
                    self.assertIn(
                        "reliability", full["scores"]["still"]["by_cut"]["1"][zone]
                    )
                    self.assertNotIn(
                        "reliability", detail["scores"]["still"]["by_cut"]["1"][zone]
                    )
                for pair in ("rank-lk", "spread-blur"):
                    for metric in ("fss", "csi", "brier"):
                        self.assertIn(
                            "leave_one_out", full["comparisons"][pair][metric]
                        )
                        self.assertIsNone(
                            detail["comparisons"][pair][metric]["leave_one_out_range"]
                        )
                for method in ("lk", "rank", "combined", "still"):
                    self.assertEqual(
                        detail["sensitivity"]["active"][method],
                        {k: detail["scores"][method][k] for k in report.METRICS},
                    )
                choice = frozen["leads"][lead]
                selected = choice["name"]
                self.assertEqual(
                    next(lines).split(),
                    [block, lead, selected, "maximum", choice["maximum"]],
                )
                for method in replay.NAMES:
                    name, *values = next(lines).split()
                    self.assertEqual(name, method)
                    metrics = ("fss", "central_csi", "core_csi", "brier")
                    for key, shown in zip(metrics, values, strict=True):
                        score = detail["scores"][method][key]
                        if score is None:
                            self.assertEqual(shown, "-")
                        else:
                            self.assertAlmostEqual(float(shown), score, places=5)
                if block == "selection":
                    self.assertAlmostEqual(
                        detail["scores"]["still"]["brier"], 0.6 * step / 256
                    )
                else:
                    self.assertNotEqual(
                        report.choose(detail["scores"])["name"], selected
                    )
                    self.assertIn(f"{selected}-still", detail["comparisons"])
                self.assertEqual(
                    times["scan_minutes"][str(step * 5)]["complete_origins"], 1
                )

        with (self.results / "selection.csv").open() as file:
            rows = list(csv.DictReader(file))
        for row in rows:
            if row["method"] == "still":
                self.assertAlmostEqual(
                    float(row["brier"]), 0.6 * int(row["minutes"]) / 5 / 256
                )
        self.assertCountEqual(
            [(row["method"], int(row["minutes"])) for row in rows],
            [(name, t) for name in replay.NAMES for t in range(5, 71, 5)],
        )

    def test_replay_signature_streams_ordered_binary_digests(self):
        modules = (
            "radar_run",
            "inventory",
            "splits",
            "replay",
            "fields",
            "transport",
            "compare",
            "report",
        )
        expected = sha256()
        for path in (
            *(radar_run.DIR / f"{name}.py" for name in modules),
            radar_run.ROOT / "research/models.py",
            radar_run.ROOT / "evaluate.py",
            radar_run.ROOT / "uv.lock",
            self.results / "inventory.json",
            self.out / "splits.json",
        ):
            expected.update(sha256(path.read_bytes()).digest())
        self.assertEqual(radar_run.signature(), expected.hexdigest())

    def test_changed_index_invalidates_split(self):
        report.dump(self.out / "index.json", {})
        with self.assertRaisesRegex(
            ValueError, "^Archive index changed after splitting$"
        ):
            radar_run.signature()

    def test_changed_split_invalidates_shard_and_lock(self):
        task = self.task("selection")
        replay.shard(task)
        with redirect_stdout(io.StringIO()):
            report.report("selection")
        path = self.out / "splits.json"
        parts = json.loads(path.read_text())
        parts["selection"][self.issues["selection"]] = "different-storm"
        report.dump(path, parts)
        with self.assertRaisesRegex(ValueError, "Stale shard"):
            replay.shard(self.task("selection"))
        with self.assertRaisesRegex(ValueError, "Unexpected shard"):
            report.collect("selection")
        with self.assertRaisesRegex(
            ValueError, "^Selection uses different sources or input data$"
        ):
            radar_run.locked_selection()
