"""Check both archive clocks and alignment before any fitting takes place."""

import binascii
import gzip
import json
import os
import time
import unittest
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import call, patch

import numpy as np
from test_transfer import t


class InputPanel(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(t, "R", self.root))
        (self.root / "32-maximum").mkdir()
        with gzip.open(self.root / "32-maximum/gauge.csv.gz", "wt") as f:
            f.write("target,mm\n1970-01-01T09:20:00Z,0.2\n1970-01-02T09:20:00Z,0.7\n")
        self.args = SimpleNamespace(
            data=self.root, evidence=self.root, panel=self.root / "coast.npz"
        )
        times = 2000 + 5 * np.arange(1894)
        times[1333:] += 445
        self.panel = {
            "issue": times,
            "split": np.array(["train"] * 1333 + ["eval"] * 561),
            "velocity": np.zeros((1894, 4, 2)),
        }
        self.past = np.zeros((2, 24))
        self.past[:, 0] = [2400, 2600]
        self.past[0, 1] = 5e-7
        self.recent = np.zeros((1, 24))
        self.recent[:, 0] = 13000
        self.gauge = np.zeros(10000)
        self.gauge[15] = 0.1
        self.gauge[times[-1] + 30 - 2000] = 0.2
        self.weights = np.array([3.0, 1.0])
        self.receipts = np.array([[13059.0, 0.4], [13060.0, 0.4], [13061.0, 0.0]])
        self.tracks = {
            "issues": np.array([2400, 2600, 13000]),
            "tracks": np.ones((3, 3, 4)),
        }
        self.enterContext(patch.object(t.np, "load", side_effect=self.read_panel))
        self.enterContext(
            patch.object(
                t.replay,
                "data",
                return_value=(
                    np.array([2400, 2600]),
                    np.zeros((2, 4, 3)),
                    self.weights,
                    self.gauge,
                    2000,
                ),
            )
        )
        self.enterContext(
            patch.object(t.replay, "reference_inputs", return_value={15: "reference"})
        )
        self.enterContext(
            patch.object(t.experiment, "benchmark_rows", return_value=(["benchmark"], None))
        )
        self.enterContext(
            patch.object(
                t.experiment,
                "archive",
                return_value={"issues": [[780000, [0.1, 0.2, 0.3]]]},
            )
        )
        self.enterContext(
            patch.object(
                t.coast_spatial,
                "motion_kernel",
                return_value=np.ones((1, 3, 25, 25)) / 625,
            )
        )
        truth = {
            (t.utc(k), h): int((k == times[0] and h == 15) or (k + h == times[-1] + 30))
            for k in times
            for h in (15, 30, 60)
        }
        first_eval = t.utc(times[1333])
        benchmark = SimpleNamespace(verified=lambda name: self.root / name)
        self.scorer = SimpleNamespace(
            benchmark=benchmark,
            truth={k: v for k, v in truth.items() if k[0] >= first_eval},
        )
        self.enterContext(patch.object(t, "Scorer", return_value=self.scorer))
        self.enterContext(
            patch.object(
                t,
                "read_values",
                return_value={k: v for k, v in truth.items() if k[0] < first_eval},
            )
        )

    def read_panel(self, path):
        if path.name == "coast.npz":
            n = len(self.panel["issue"])
            patches = np.broadcast_to(
                np.arange(12).reshape(4, 3, 1, 1), (4, 3, 25, 25)
            ).copy()
            patches[:, :, 12, 13] += 250
            patches[:, :, 13, 12] += 375
            local = np.zeros((2, 25, 25))
            local[:, 12, 12] = [13, 14]
            return nullcontext(
                {
                    **self.panel,
                    "patches": np.broadcast_to(patches, (n, *patches.shape)),
                    "local": np.broadcast_to(local, (n, *local.shape)),
                }
            )
        if path.name == "panel.npz":
            return nullcontext(
                {"past": self.past, "recent": self.recent, "minutes": self.receipts}
            )
        self.assertEqual(path.name, "tracks.npz")
        return nullcontext(self.tracks)

    def test_receipts_must_have_a_real_whole_minute_in_the_panel(self):
        for value in (559, 13060.25, 13063, np.nan, np.inf):
            self.receipts = np.array([[value, 0.4]])
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "^Invalid receipt gauge series$"),
            ):
                t.inputs(self.args)
        self.receipts = np.array([[560, 0.6], [13062, 0.9]])
        panel = t.inputs(self.args)
        np.testing.assert_array_equal(panel["mm"][[0, -1]], [0.6, 0.9])

    def test_reject_duplicate_issue_wrong_counts_and_embargo_equality(self):
        times = self.panel["issue"]
        split = self.panel["split"]
        duplicate = times.copy()
        duplicate[1] = duplicate[0]
        overlap = times.copy()
        overlap[1333] = times[1332] + 62 + 360 + 25
        for issues, groups in (
            (duplicate, split),
            (times[:-1], split[:-1]),
            (overlap, split),
            (times, split[:-1]),
        ):
            self.panel.update(issue=issues, split=groups)
            with self.assertRaisesRegex(ValueError, "^Unexpected v2 schedule$"):
                t.inputs(self.args)

        # Probe the first minute beyond the embargo on a synthetic minute grid.
        self.panel.update(issue=times, split=split)
        for row, issue in ((1333, overlap[1333] + 1), (1334, overlap[1333] + 2)):
            for h in (15, 30, 60):
                self.scorer.truth[t.utc(issue), h] = self.scorer.truth.pop(
                    (t.utc(times[row]), h)
                )
            times[row] = issue
        self.assertEqual(t.inputs(self.args)["test"].sum(), 561)

    def test_regional_issues_must_increase_across_panel_join(self):
        for issue in (13001, 13000):
            self.past[1, 0] = issue
            self.tracks["issues"][1] = issue
            t.replay.data.return_value[0][1] = issue
            with self.assertRaisesRegex(ValueError, "^Unexpected regional schedule$"):
                t.inputs(self.args)
        self.past[1, 0] = 12999
        self.tracks["issues"][1] = 12999
        t.replay.data.return_value[0][1] = 12999
        np.testing.assert_array_equal(
            t.inputs(self.args)["stamps"][:3], [2400, 12999, 13000]
        )

    def test_extra_unlabelled_benchmark_row_cannot_enter_coast(self):
        self.panel["issue"] = np.append(self.panel["issue"], 12000)
        self.panel["split"] = np.append(self.panel["split"], "extra")
        self.panel["velocity"] = np.zeros((1895, 4, 2))
        with self.assertRaises(ValueError):
            t.inputs(self.args)

    def test_alignment_and_complete_centered_outcomes(self):
        data = t.inputs(self.args)
        self.assertEqual(data["start"], 560)
        self.assertEqual(data["mm"][0], 0.2)
        self.assertEqual(data["mm"][1440], 0)
        self.assertEqual(data["mm"][-3], 0.4)
        np.testing.assert_array_equal(data["prior_tracks"], self.tracks["tracks"])
        t.Scorer.assert_called_once_with(self.root / "v2-centered")
        t.experiment.benchmark_rows.assert_called_once_with(self.root / "v2-centered")
        t.experiment.archive.assert_called_once_with(
            t.experiment.COAST, "coast", (15, 30, 60)
        )
        t.read_values.assert_called_once_with(self.root / "train.csv.gz", "rain")
        self.assertIs(data["archive"], t.experiment.archive.return_value)
        self.assertIs(data["scorer"], self.scorer)
        np.testing.assert_array_equal(
            data["regional"], np.vstack([self.past[:, 1:], self.recent[:, 1:]])
        )
        np.testing.assert_array_equal(
            t.coast_spatial.motion_kernel.call_args.args[0],
            self.panel["velocity"][:, 1:],
        )
        times, fields, mm, start = t.replay.reference_inputs.call_args.args
        np.testing.assert_array_equal(times, [2400, 2600])
        np.testing.assert_array_equal(fields, np.zeros((2, 4, 3)))
        self.assertIs(mm, self.gauge)
        self.assertEqual(start, 2000)
        self.assertTrue(np.isnan(data["mm"][-1]))
        np.testing.assert_array_equal(data["weights"], [3, 1, 1])
        self.assertTrue(np.issubdtype(data["weights"].dtype, np.integer))
        self.assertTrue(np.issubdtype(data["stamps"].dtype, np.integer))
        np.testing.assert_array_equal(data["stamps"][:4], [2400, 2600, 13000, 2000])
        np.testing.assert_array_equal(data["stamps"][3:], self.panel["issue"])
        self.assertEqual(data["coast"].shape, (1894, 23))
        np.testing.assert_allclose(
            data["coast"][0], [*range(12), 13, 14, *range(4, 13)]
        )
        self.assertEqual(data["n"], 2)
        self.assertEqual(data["motion"], {13000: [0.1, 0.2, 0.3]})
        self.assertIsInstance(next(iter(data["motion"])), int)
        self.assertEqual(data["refs"], {15: "reference"})
        self.assertEqual(data["rows"], ["benchmark"])
        self.assertEqual(data["train"].sum(), 1333)
        self.assertEqual(data["test"].sum(), 561)
        self.gauge[17] = np.nan
        with self.assertRaisesRegex(ValueError, "^Incomplete centered labels$"):
            t.inputs(self.args)

    def test_mismatched_benchmark_labels_and_historical_features(self):
        self.scorer.truth[t.utc(self.panel["issue"][-1]), 30] = 0
        with self.assertRaises(AssertionError):
            t.inputs(self.args)
        self.scorer.truth[t.utc(self.panel["issue"][-1]), 30] = 1
        self.past[0, 12] = 0.6
        with self.assertRaises(AssertionError):
            t.inputs(self.args)

    def test_overlapping_storm_support_or_track_time_mismatch(self):
        self.tracks["issues"][1] += 5
        with self.assertRaises(AssertionError):
            t.inputs(self.args)
        self.panel["issue"][1333:] -= 5
        with self.assertRaisesRegex(ValueError, "Unexpected v2 schedule"):
            t.inputs(self.args)

    def test_invalid_sample_weights_and_gauge_readings(self):
        for weight in (1.5, -1, 0):
            self.weights[0] = weight
            with self.assertRaisesRegex(
                ValueError, "^Invalid historical sampling weights$"
            ):
                t.inputs(self.args)
        self.weights[0] = 1
        self.receipts[0, 0] += 1
        with self.assertRaisesRegex(ValueError, "gauge"):
            t.inputs(self.args)
        self.receipts[0, 0] -= 1
        self.receipts[0, 1] = -0.1
        with self.assertRaisesRegex(ValueError, "gauge"):
            t.inputs(self.args)


class ForecastInputs(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.addCleanup(t.live.cv2.setNumThreads, t.live.cv2.getNumThreads())
        t.frame.cache_clear()
        self.addCleanup(t.frame.cache_clear)

    def test_utc_keys_ignore_local_timezone(self):
        try:
            with patch.dict(os.environ, TZ="EST5"):
                time.tzset()
                self.assertEqual(t.utc(60), "1970-01-01T01:00:00Z")
        finally:
            time.tzset()

    def test_archive_revision_selected_as_of_issue_minute(self):
        from base64 import b64encode
        from hashlib import sha256

        np.savez(self.root / "panel.npz", past=[[1000]], recent=[[2000]])
        ages = (25, 20, 15, 10)
        source = {t.live.scan_stamp(1000 - age): f"{age}.png" for age in ages}
        (self.root / "manifest.json").write_text(json.dumps(source))
        images = {}
        radar = {}
        for age in ages:
            revisions = []
            for offset in (-2, -1, 0, 1):
                raw = bytes([age, offset + 2])
                key = sha256(raw).hexdigest()
                images[key] = b64encode(raw).decode()
                revisions.append([2000 * 60 + offset, key])
            radar[str((2000 - age) * 60)] = revisions
        snap = "snapshots/180000.json.gz"
        (self.root / "snapshots").mkdir()
        record = {"issue_utc": "1970-01-03T02:00:00Z", "radar": ["a", "b", "c", "d"]}
        (self.root / snap).write_bytes(gzip.compress(json.dumps(record).encode()))
        bench = SimpleNamespace(
            manifest={"sha256": {snap: "abc", "train.csv.gz": "abc"}},
            verified=lambda key: self.root / key,
        )
        self.enterContext(patch.object(t, "Benchmark", return_value=bench))

        def jobs():
            archive = {"images": images, "radar": radar}
            (self.root / "recent.gz").write_bytes(
                gzip.compress(json.dumps(archive).encode())
            )
            return list(t.schedule(self.root, self.root, self.root))

        scheduled = jobs()
        t.Benchmark.assert_called_once_with(self.root / "v2-centered")
        self.assertIsInstance(scheduled[-1][0], int)
        self.assertEqual(
            scheduled,
            [
                (1000, ["25.png", "20.png", "15.png", "10.png"]),
                (2000, [bytes([age, 2]) for age in ages]),
                (3000, [str(self.root / k) for k in "abcd"]),
            ],
        )
        conflicting = {**record, "issue_utc": "1970-01-03T02:05:00Z"}
        (self.root / snap).write_bytes(gzip.compress(json.dumps(conflicting).encode()))
        with self.assertRaisesRegex(ValueError, "^Snapshot issue mismatch$"):
            jobs()
        (self.root / snap).write_bytes(gzip.compress(json.dumps(record).encode()))
        key = sha256(bytes([25, 2])).hexdigest()
        images[key] = "!" + images[key]
        with self.assertRaises(binascii.Error):
            jobs()
        images[key] = "AAAA"
        with self.assertRaisesRegex(ValueError, "^Corrupt receipt archive$"):
            jobs()

    def test_decode_and_cache_projections_by_issue_and_variant(self):
        from concurrent.futures import ThreadPoolExecutor
        from io import BytesIO

        from PIL import Image

        image = Image.new("P", (940, 940))
        image.putpalette([0, 0, 0, 1, 101, 239])
        x, y = t.live.pixel(*t.live.COAST)
        image.paste(1, (x, y, x + 1, y + 1))
        buf = BytesIO()
        image.save(buf, format="PNG", transparency=0)
        raw = buf.getvalue()
        path = self.root / "image.png"
        path.write_bytes(raw)
        np.testing.assert_array_equal(t.decode(path)[1], t.decode(raw)[1])
        with self.assertRaisesRegex(ValueError, "^Expected four scans$"):
            t.extract(([raw] * 3, "still", "pure"))
        import transport

        with (
            patch.object(
                t.live.cv2, "setNumThreads", wraps=t.live.cv2.setNumThreads
            ) as threads,
            patch.object(transport, "flows", wraps=transport.flows) as flows,
            patch.object(transport, "forecast", wraps=transport.forecast) as forecast,
        ):
            t.extract(([raw] * 4, "still", "pure"))
        threads.assert_called_once_with(1)
        self.assertEqual(flows.call_args.args[1], ["still"])
        self.assertEqual(forecast.call_args.args[2:], ((5, 8, 14), "pure"))
        jobs = [(2000, [raw] * 4), (2100, [str(path)] * 4)]
        args = SimpleNamespace(
            input=self.root / "input",
            evidence=self.root / "evidence",
            data=self.root / "data",
            output=self.root,
            flow="still",
            variant="pure,adaptive",
        )
        with (
            patch.object(t, "schedule", return_value=jobs) as schedule,
            patch.object(t, "ProcessPoolExecutor", ThreadPoolExecutor),
            redirect_stdout(StringIO()) as progress,
        ):
            t.cache(args)
        self.assertEqual(progress.getvalue(), "0 2\n")
        schedule.assert_called_once_with(args.data, args.evidence, args.input)
        with (
            np.load(self.root / "still_pure.npz") as pure,
            np.load(self.root / "still_adaptive.npz") as smooth,
        ):
            np.testing.assert_array_equal(pure["issue"], [2000, 2100])
            self.assertEqual(str(pure["inputs"]), t.fingerprint(jobs))
            self.assertEqual(str(pure["source"]), t.checksum(t.HERE / "transport.py"))
            self.assertEqual(pure["projected"].shape, (2, 3, 4))
            np.testing.assert_array_equal(
                pure["projected"][:, :, :2], np.ones((2, 3, 2))
            )
            np.testing.assert_allclose(pure["projected"][1, :, 2], t.WEIGHTS[:, 12, 12])
            central = smooth["projected"][0, :, 0]
            self.assertTrue(1 > central[0] > central[1] > central[2] > 0)

    def test_projection_inputs_require_complete_nonnegative_cubes(self):
        args = SimpleNamespace(output=self.root, consensus=False)
        method = {"flow": "lk", "variant": "pure"}
        for shape in ((3, 82, 81), (2, 82, 82)):
            with self.assertRaisesRegex(ValueError, "^Invalid transfer projection$"):
                t.summaries((np.zeros(shape), np.zeros(shape)))
        for values in (
            np.zeros((1, 3, 3)),
            np.full((1, 3, 4), -0.01),
            np.full((1, 3, 4), np.nan),
        ):
            t.save_projection(self.root, "lk_pure", [100], values, "source")
            with self.assertRaisesRegex(ValueError, "^Invalid tracker features$"):
                t.projected(args, method, [100])

    def test_cache_bounds_workers_and_reports_progress_at_batch_boundaries(self):
        args = SimpleNamespace(
            data=self.root,
            evidence=self.root,
            input=self.root,
            output=self.root,
            flow="lk",
            variant="pure",
        )
        jobs = [(i, [b"scan"] * 4) for i in range(514)]
        with (
            patch.object(t, "schedule", return_value=jobs),
            patch.object(t, "ProcessPoolExecutor") as executor,
            patch("builtins.print") as log,
        ):
            pool = executor.return_value.__enter__.return_value
            pool.map.return_value = np.zeros((len(jobs), 1, 3, 4))
            t.cache(args)
        executor.assert_called_once_with(max_workers=2)
        self.assertEqual(pool.map.call_args.kwargs, {"chunksize": 32})
        self.assertEqual(
            log.call_args_list, [call(0, 514, flush=True), call(512, 514, flush=True)]
        )
        with np.load(self.root / "lk_pure.npz") as cached:
            np.testing.assert_array_equal(cached["issue"], np.arange(514))

    def test_projection_write_failure_keeps_previous_bank(self):
        path = self.root / "lk_pure.npz"
        path.write_bytes(b"old")
        with (
            patch.object(
                t.np, "savez_compressed", side_effect=OSError("disk full")
            ) as write,
            self.assertRaisesRegex(OSError, "disk full"),
        ):
            t.save_projection(
                self.root, "lk_pure", [100], np.zeros((1, 3, 4)), "source"
            )
        self.assertEqual(path.read_bytes(), b"old")
        self.assertEqual(Path(write.call_args.args[0].name), self.root / "lk_pure.tmp")
        t.save_projection(self.root, "lk_pure", [100], np.zeros((1, 3, 4)), "source")
        self.assertEqual(list(self.root.iterdir()), [path])
        with np.load(path) as saved:
            np.testing.assert_array_equal(saved["issue"], [100])

    def test_named_variants_and_optional_consensus_share_one_source(self):
        names = {
            "pure": "lk_pure",
            "combined": "lk_combined",
            "rank": "rank_pure",
            "spread": "lk_spread",
            "adaptive": "lk_adaptive",
            "tracker": "guard_trend",
            "consensus": "consensus_pure",
        }
        args = SimpleNamespace(output=self.root, consensus=True)
        choice = {"flow": "guard", "variant": "trend"}
        rows = np.arange(24).reshape(2, 3, 4)
        for index, key in enumerate(names.values()):
            t.save_projection(self.root, key, [100, 105], rows + index, "paired")
        arrays, source = t.projected(args, choice, [100, 105])
        self.assertEqual(source, "paired")
        self.assertEqual(set(arrays), set(names))
        for index, name in enumerate(names):
            np.testing.assert_allclose(arrays[name], np.sqrt(rows + index))
        t.save_projection(self.root, "consensus_pure", [100, 105], rows, "other")
        with self.assertRaisesRegex(ValueError, "^Unpaired tracker inputs$"):
            t.projected(args, choice, [100, 105])
        args.consensus = False
        self.assertNotIn("consensus", t.projected(args, choice, [100, 105])[0])
        with (
            patch.object(t, "checksum", return_value="changed"),
            self.assertRaisesRegex(ValueError, "^Tracker changed since extraction$"),
        ):
            t.projected(args, choice, [100, 105])

    def test_receipt_alignment_and_gauge_context_at_both_edges(self):
        issues = [2000, 2005, 2010]
        availability = [
            [issue * 60, age] for issue, age in zip(issues, (10, 15, 10), strict=True)
        ]
        (self.root / "availability.json").write_text(json.dumps(availability))
        start, end = 2000 - 1440, 2010 + 1504
        minutes = [[60 * i, 0.0] for i in range(2028, 2043)]
        minutes.extend(
            [
                [60 * (start - 1), 0.9],
                [60 * start, 0.1],
                [60 * (end - 1), 0.2],
                [60 * end, 0.9],
            ]
        )
        features = np.arange(4 * 23).reshape(4, 23)
        data = {
            "motion": {issue: [0.1, 0.2, 0.3] for issue in issues},
            "regional": features,
            "n": 1,
            "stamps": np.array([1200, *issues, 4000]),
            "archive": {"minutes": minutes},
        }
        radar = {"tracker": t.wet_distribution(np.array([0.8, 0.4, 0.0]), 30)}
        with (
            patch.object(t.experiment, "COAST", self.root),
            patch.object(t, "summarize", wraps=t.summarize) as summarize,
        ):
            reports, p = t.receipt(data, 30, radar, {})
        self.assertEqual((reports["receipt"]["n"], reports["strict"]["n"]), (3, 2))
        np.testing.assert_allclose(p["tracker"], [0.35, 0.2, 0.15])
        full, fresh = summarize.call_args_list
        np.testing.assert_array_equal(full.args[0], issues)
        self.assertTrue(np.isnan(full.args[1][1]).all())
        np.testing.assert_array_equal(fresh.args[0], [2000, 2010])
        np.testing.assert_array_equal(fresh.args[1], features[[1, 3]])
        mm = full.args[2]
        self.assertEqual((full.args[3], len(mm)), (start, end - start))
        np.testing.assert_array_equal(mm[[0, -1]], [0.1, 0.2])
        self.assertTrue(np.isnan(mm[1]))

    def test_cli_extracts_only_on_explicit_flow(self):
        paths = {
            name: self.root / "run" / name
            for name in ("data", "evidence", "panel", "input", "output")
        }
        argv = ["transfer.py"]
        for name, path in paths.items():
            argv.extend(["--" + name, str(path)])
        with (
            patch.object(t, "evaluate") as evaluate,
            patch.object(t, "cache") as cache,
            patch("sys.argv", argv),
        ):
            t.main()
            self.assertTrue(paths["output"].is_dir())
            cache.assert_not_called()
            evaluate.assert_called_once()
            self.assertEqual(
                vars(evaluate.call_args.args[0]),
                {**paths, "flow": None, "variant": "pure", "consensus": False},
            )
            argv.extend(["--flow", "lk", "--variant", "combined,spread", "--consensus"])
            t.main()
            evaluate.assert_called_once()
            cache.assert_called_once()
            self.assertEqual(
                vars(cache.call_args.args[0]),
                {
                    **paths,
                    "flow": "lk",
                    "variant": "combined,spread",
                    "consensus": True,
                },
            )
