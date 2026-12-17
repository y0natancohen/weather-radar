"""End-to-end fixtures for scan caching, replay jobs and private scorecards."""

import gzip
import io
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import archive
import inventory
import numpy as np
import rain_charts
import replay
from fields import SIZE
from PIL import Image

atlas = import_module(f"research.{Path(__file__).parent.name}.atlas")


class RadarIO(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        for module in (inventory, archive, replay, atlas):
            self.enterContext(patch.object(module, "OUT", self.out))
        self.enterContext(patch.object(atlas, "RESULTS", self.out))
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_scan_and_manifest(self):
        source = self.out / "images"
        with self.assertRaisesRegex(FileNotFoundError, "^Expected the archive root$"):
            archive.build(source)
        source.mkdir()
        (source / "202602012025.png").write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "^No named radar images$"):
            archive.build(source)
        stamp = "202602011215"
        image = source / (stamp + ".png")
        frame = Image.new("P", (940, 940))
        frame.putpalette([0, 0, 0, 1, 101, 239])
        from research.models import CENTER

        x, y = CENTER
        frame.paste(1, (x - 1, y - 1, x + 2, y + 2))
        frame.save(image, transparency=0)
        for dirname in (".git", "__pycache__"):
            (source / dirname).mkdir()
            (source / dirname / "202602011500.png").write_bytes(image.read_bytes())
        with patch.object(archive, "digest", wraps=archive.digest) as digest:
            archive.build(source)
            archive.build(source)
            digest.assert_not_called()
        self.assertEqual(
            json.loads((self.out / "manifest.json").read_text()),
            {stamp: str(image.resolve())},
        )
        self.assertFalse((self.out / "manifest.tmp").exists())
        (source / "202602011220.png").write_bytes(image.read_bytes())
        with self.assertRaisesRegex(
            ValueError, r"^Archive changed\. 0 different paths, 1 different keys$"
        ):
            archive.build(source)
        (self.out / "decoded").mkdir()
        expected = sha256(image.read_bytes()).hexdigest()
        self.assertEqual(
            inventory.scan((stamp, image)),
            (
                stamp,
                {
                    "sha": expected,
                    "t": inventory.minute(stamp),
                    "active": True,
                    "area": 9,
                },
            ),
        )
        saved = self.out / "decoded" / (expected + ".bin")
        actual = np.fromfile(saved, np.uint8).reshape((328, 328))
        self.assertEqual(int(actual.sum()), 9)
        np.testing.assert_array_equal(actual, archive.supported(image))
        self.assertTrue(inventory.scan((stamp, image))[1]["active"])
        saved.write_bytes(bytes(328**2))
        with self.assertRaisesRegex(
            ValueError, "^Cached radar image disagrees with source$"
        ):
            inventory.scan((stamp, image))
        self.assertFalse(list(saved.parent.glob("*.tmp")))
        self.assertEqual(
            inventory.scan(("202602011216", image)),
            ("202602011216", {"error": "clock"}),
        )
        image.write_bytes(b"incomplete")
        self.assertIsNone(archive.supported(image))
        self.assertEqual(
            inventory.scan((stamp, image))[1],
            {
                "sha": sha256(b"incomplete").hexdigest(),
                "error": "UnidentifiedImageError",
            },
        )

    def test_archive_decodes_only_conflicting_copies_and_preserves_manifest(self):
        source = self.out / "scans"
        dest = self.out / "review" / "private"
        stamp = "202602011215"
        first, second = [source / name / f"{stamp}.png" for name in ("a", "b")]
        for file in (first, second):
            file.parent.mkdir(parents=True)
        Image.new("P", (940, 940)).save(first, transparency=0)
        second.write_bytes(first.read_bytes())
        with (
            patch.object(archive, "OUT", dest),
            patch.object(archive, "supported", wraps=archive.supported) as decode,
        ):
            archive.build(source)
            decode.assert_not_called()
            manifest = dest / "manifest.json"
            snapshot = manifest.read_bytes()
            self.assertEqual(json.loads(snapshot), {stamp: str(first.resolve())})
            Image.new("RGB", (10, 10)).save(first)
            self.assertEqual(
                dict(archive.inventory(source)), {stamp: str(second.resolve())}
            )
            with self.assertRaisesRegex(
                ValueError, "1 different paths, 0 different keys"
            ):
                archive.build(source)
            self.assertEqual(manifest.read_bytes(), snapshot)

    def test_only_truncated_image_errors_are_discarded(self):
        with patch.object(
            archive, "image_fields", side_effect=OSError("Truncated PNG")
        ):
            self.assertIsNone(archive.supported("broken.png"))
        with (
            patch.object(
                archive, "image_fields", side_effect=PermissionError("denied")
            ),
            self.assertRaises(PermissionError),
        ):
            archive.supported("unreadable.png")

    def test_activity_window_edges_and_connected_area(self):
        (self.out / "decoded").mkdir()
        image = self.out / "frame.png"
        image.write_bytes(b"scan")
        mask = np.zeros((328, 328), np.uint8)
        mask[99:102, 99:102] = mask[228:230, 228:230] = 1
        with patch.object(inventory, "image_fields", return_value=(mask, mask)):
            row = inventory.scan(("202602011215", image))[1]
        self.assertEqual(row["area"], 10)
        self.assertTrue(row["active"])
        image.write_bytes(b"another scan")
        mask[99, 99] = 0
        with patch.object(inventory, "image_fields", return_value=(mask, mask)):
            row = inventory.scan(("202602011220", image))[1]
        self.assertEqual(row["area"], 9)
        self.assertFalse(row["active"])

    def test_issue_aligns_current_and_future_cells_and_missing_truth(self):
        ranks = np.zeros((328, 328), np.uint8)
        points = tuple(123 + v for v in replay.LATTICE)
        ranks[points] = np.arange(9) % 2
        (self.out / "decoded").mkdir()
        ranks.tofile(self.out / "decoded/now.bin")
        np.zeros_like(ranks).tofile(self.out / "decoded/clear.bin")
        truth = np.zeros_like(ranks)
        truth[points] = 1 - ranks[points]
        truth.tofile(self.out / "decoded/target.bin")
        rows = {
            t: {"t": t, "sha": name}
            for t, name in zip(
                (0, 5, 10, 15, 40),
                ("clear", "clear", "clear", "now", "target"),
                strict=True,
            )
        }
        (self.out / "index.json").write_text(json.dumps(rows))
        for cache in (replay.read, replay.index):
            cache.cache_clear()
            self.addCleanup(cache.cache_clear)
        blank = np.zeros((2, 82, 82), np.float32)
        wet = blank.copy()
        wet[0] = 0.5
        flags = np.zeros(2)
        bank = [
            (blank, blank, flags),
            (wet, blank, flags),
            (blank, wet * 20, flags),
            (wet * 2, blank, flags),
            (blank, wet * 2, flags),
        ]
        with patch.object(replay, "predict", return_value=bank):
            stats, obs, lattice, _, _ = replay.issue(
                15, ("still", "rank", "lk", "combined", "spread"), (5, 8)
            )
        self.assertEqual(obs.dtype, np.int8)
        np.testing.assert_array_equal(obs, [ranks[points], truth[points], [-1] * 9])
        self.assertTrue(lattice[1, 0].all())
        self.assertFalse(lattice[1, 1].any())
        self.assertTrue(np.isnan(stats[:, 1]).all())
        for result, (p, r, _) in zip(stats, bank, strict=True):
            expected = replay.fields.score(
                p[0], r[0], truth[123:205, 123:205].astype(np.float32)
            )
            np.testing.assert_array_equal(result[0], expected)

    def test_prediction_routes_variants_and_groups_support_by_lead(self):
        def forecast(frames, flow, steps, variant, support):
            self.assertEqual(steps, (5, 8))
            support.extend([1, 0, 1, 1])
            return flow, variant

        with (
            patch.object(
                replay.tr, "flows", return_value={"lk": "sparse", "rank": "ranked"}
            ) as flows,
            patch.object(replay.tr, "forecast", side_effect=forecast),
        ):
            first, second = replay.predict("images", ("combined", "rank"), (5, 8))
        flows.assert_called_once_with("images", {"lk", "rank"})
        self.assertEqual(first[:2], ("sparse", "combined"))
        self.assertEqual(second[:2], ("ranked", "pure"))
        np.testing.assert_array_equal(first[2], [2, 1])
        np.testing.assert_array_equal(second[2], [2, 1])

    def test_replay_blocks_and_smoke(self):
        keys = [f"20260201{i // 12:02}{i % 12 * 5:02}" for i in range(65)]
        (self.out / "splits.json").write_text(
            json.dumps({"selection": keys, "confirmation": keys})
        )
        with (
            patch.object(
                replay, "ProcessPoolExecutor", wraps=ThreadPoolExecutor
            ) as pool,
            patch.object(replay, "signature", return_value="source"),
            patch.object(
                replay, "locked_selection", return_value={"signature": "locked"}
            ) as lock,
            patch.object(replay, "shard", return_value=1) as shard,
        ):
            replay.run(["selection"], 1, 2)
            lock.assert_not_called()
            self.assertEqual(shard.call_count, 1)
            job = shard.call_args.args[0]
            self.assertEqual(job[0], self.out / "smoke")
            self.assertEqual(job[1], [keys[0], keys[32]])
            self.assertEqual(job[-1], "source")
            replay.run(["selection"], 1, 100)
            self.assertEqual(shard.call_args.args[0][1], keys[:64])
            shard.reset_mock()
            with (
                patch.object(replay, "time") as clock,
                patch("builtins.print") as progress,
            ):
                clock.monotonic.side_effect = [100, 101.546, 102.239]
                shard.return_value = 1.126
                replay.run(["confirmation"], 1, None)
            pool.assert_called_once_with(max_workers=1)
            progress.assert_any_call(1, 2, 1.13, 1.55, flush=True)
            progress.assert_any_call(2, 2, 1.13, 2.24, flush=True)
            lock.assert_called_once_with()
            self.assertEqual(shard.call_count, 2)
            for call, part in zip(shard.call_args_list, [keys[:64], keys[64:]]):
                self.assertEqual(
                    call.args[0],
                    (
                        self.out / "confirmation",
                        part,
                        list(map(inventory.minute, part)),
                        replay.NAMES,
                        tuple(range(1, 15)),
                        "locked",
                    ),
                )

    def test_chart_rejects_mismatched_private_evidence(self):
        data = gzip.compress(b'{"example":[1,2,3]}')
        curves = self.out / "curves.json.gz"
        curves.write_bytes(data)
        report = {"curves": sha256(data).hexdigest()}
        (self.out / "transfer.json").write_text(json.dumps(report))
        rain_charts.generate(self.out, "library-marker")
        html = (self.out / "rain.html").read_text()
        for text in (
            json.dumps(report),
            gzip.decompress(data).decode(),
            "library-marker",
        ):
            self.assertIn(text, html)
        for token in ("__REPORT__", "__CURVES__", "__PLOTLY__"):
            self.assertNotIn(token, html)
        curves.write_bytes(b"broken")
        with self.assertRaisesRegex(
            ValueError, "^Curves and reported metrics come from different runs$"
        ):
            rain_charts.generate(self.out, "replacement")

    def test_atlas_selection_is_paired_and_skips_unsupported_cases(self):
        keys = ["202603010" + str(i) + "00" for i in range(5)]
        groups = dict(zip(keys, ["storm1", "storm2", "storm3", "day4", "storm5"]))
        (self.out / "splits.json").write_text(json.dumps({"selection": groups}))
        (self.out / "selection").mkdir()
        rows = np.zeros((5, len(replay.NAMES), 14, SIZE))
        for name in ("combined", "spread"):
            stats = rows[:, replay.NAMES.index(name), 13]
            stats[:, 0] = 16
            stats[:, [6, 15]] = 100
            stats[:, 5] = 50 if name == "combined" else [0, 100, 50, 0, 0]
        rows[4, :, 13, 0] = 15
        np.savez(self.out / "selection/shard.npz", stats=rows, keys=keys)
        self.assertEqual(
            atlas.pick("selection"),
            [
                ("Gain", keys[0], 0.7, 1.0),
                ("Loss", keys[1], 0.7, 0.4),
                ("Sample", keys[2], 0.7, 0.7),
            ],
        )
        (self.out / "selection.csv").write_text("method,fss\nrank,0.57\n")
        for suffix in ("", "-dense"):
            (self.out / "vectors.json").write_text(
                json.dumps({"selection" + suffix: {"by_scan_minute": {"15": 7}}})
            )
            self.assertEqual(
                atlas.scores("selection"),
                {
                    "rows": [{"method": "rank", "fss": "0.57"}],
                    "tracks": {"15": 7},
                    "dense": bool(suffix),
                },
            )

    def test_atlas_render_uses_issue_plus_sixty(self):
        flow = np.zeros((2, 328, 328))
        flow[:, 136, 136] = (1, -2)
        history = [(np.ones((328, 328)), np.full((328, 328), i + 2)) for i in range(4)]

        def forecast(frames, vectors, steps, name):
            self.assertIs(frames, history)
            self.assertIs(vectors, flow)
            self.assertEqual(steps, [14])
            return (np.full((1, 82, 82), {"combined": 0.324, "spread": 0.537}[name]),)

        with (
            patch.object(atlas, "quartet", return_value=history) as past,
            patch.object(atlas, "flows", return_value={"lk": flow}),
            patch.object(atlas, "read", return_value=history[0]) as target,
            patch.object(atlas, "forecast", forecast),
        ):
            item = atlas.render("selection", ("Loss", "202602031115", 0.7, 0.3))
        t = inventory.minute("202602031115")
        past.assert_called_once_with(t)
        target.assert_called_once_with(t + 70)
        self.assertEqual(item["arrows"], [[5, 5, 6.0, 3.0]])
        self.assertEqual(
            (item["label"], item["base"], item["path"]),
            ("Selection  /  Loss  /  03 Feb 2026  ·  11:15", 0.7, 0.3),
        )
        np.testing.assert_array_equal(
            item["maps"],
            np.broadcast_to(
                np.array([2, 5, 1, 0.32, 0.54, -0.46])[:, None, None], (6, 66, 66)
            ),
        )
