import json
import subprocess
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import tracker
import tracker_benchmark
from fields import score
from inventory import minute
from tracker_benchmark import LEADS, assess, mean_fss, standings

NAMES = ("rank", "combined", "still")
WINDOW = ["20270101", "20270201"]


def fixture():
    truth = np.full((82, 82), 12, np.float32)
    clear = np.zeros_like(truth)
    perfect = score(np.ones_like(truth), truth, truth)
    miss = score(clear, clear, truth)
    weak = score(np.ones_like(truth), clear, truth)
    return perfect, miss, weak


def storms(n=10):
    hit, miss, _ = fixture()
    block = np.repeat(np.stack([hit, miss, miss])[:, None], 3, axis=1)
    return {f"storm{i}": block.copy() for i in range(n)}


def compare(blocks):
    return assess(NAMES, blocks, [len(blocks)] * 3)


class Scores(unittest.TestCase):
    def test_fixed_horizons_equal_weights(self):
        rows = {
            h: {"fss": x, "origins": n}
            for h, x, n in zip(LEADS, [0.2, 0.7, 0.9], [7000, 10, 1])
        }
        self.assertEqual(LEADS, ("15", "30", "60"))
        self.assertEqual(tracker.STEPS, (5, 8, 14))
        self.assertAlmostEqual(mean_fss(rows), 0.6)
        rows["60"]["fss"] = None
        self.assertIsNone(mean_fss(rows))
        rows["60"]["fss"] = float("nan")
        with self.assertRaises(ValueError):
            mean_fss(rows)
        del rows["60"]
        with self.assertRaises(KeyError):
            mean_fss(rows)

    def test_fss_domain_includes_both_endpoints(self):
        for value in (0.0, 1.0):
            self.assertEqual(mean_fss({h: {"fss": value} for h in LEADS}), value)
        for invalid in (-0.001, 1.001, np.inf, -np.inf, np.nan):
            with self.assertRaisesRegex(ValueError, r"^FSS outside \[0, 1\]$"):
                mean_fss({h: {"fss": invalid} for h in LEADS})

    def test_published_scores(self):
        table = standings()
        self.assertEqual(len(table), 12)
        report = json.loads((tracker.DIR / "tracker_history.json").read_text())
        self.assertTrue(report["retrospective"])
        for method, scores in report["result"]["scores"].items():
            self.assertEqual(scores["mean_fss"], table[method]["mean_fss"])
        self.assertIn("insufficient observed storms", report["result"]["failures"])
        tracker.registry(tracker.REGISTRY.read_bytes())
        self.assertAlmostEqual(table["rank"]["mean_fss"], 0.4299414496950944)
        self.assertAlmostEqual(table["combined"]["mean_fss"], 0.360554237788333)

    def test_consistent_wins_and_ties(self):
        blocks = storms()
        result = compare(blocks)
        self.assertEqual(result["failures"], [])
        self.assertEqual(result["comparisons"]["combined"]["ci95"], [1.0, 1.0])
        for block in blocks.values():
            block[1] = block[0]
        self.assertIn(
            "combined: insufficient mean FSS gain", compare(blocks)["failures"]
        )

    def test_horizons_share_one_storm_draw(self):
        blocks = storms()
        _, miss, _ = fixture()
        for i, block in enumerate(blocks.values()):
            block[0, i % 3] = miss
            block[1] = np.roll(block[0], 1, axis=0)
        result = compare(blocks)
        self.assertAlmostEqual(
            result["scores"]["rank"]["mean_fss"], (12 / 16 + 14 / 17 + 14 / 17) / 3
        )
        pair = result["comparisons"]["combined"]
        self.assertAlmostEqual(pair["gain"], 0)
        np.testing.assert_allclose(pair["ci95"], [0, 0], atol=1e-14)

    def test_dry_days_and_undefined_draws_cannot_supply_support(self):
        blocks = storms(2)
        for i in range(100):
            blocks[f"day{i}"] = np.zeros_like(blocks["storm0"])
        result = compare(blocks)
        self.assertEqual(result["storms"], 2)
        self.assertIn("insufficient observed storms", result["failures"])
        self.assertIn("combined: uncertain gain", result["failures"])
        self.assertLess(result["comparisons"]["combined"]["valid_fraction"], 0.95)

    def test_one_influential_storm_cannot_qualify(self):
        blocks = storms()
        for block in list(blocks.values())[1:]:
            block[0] = block[1]
        result = compare(blocks)
        self.assertGreater(result["comparisons"]["combined"]["gain"], 0.01)
        self.assertIn("combined: unstable under group deletion", result["failures"])

    def test_horizon_and_core_guards(self):
        blocks = storms()
        hit, miss, weak = fixture()
        for block in blocks.values():
            block[0, 2] = miss
            block[1, 2] = hit
            block[0, 1] = weak
            block[2, 1] = hit
        result = compare(blocks)
        self.assertGreater(result["comparisons"]["combined"]["gain"], 0)
        for reason in (
            "combined: +60 fss",
            "combined: +60 central_csi",
            "still: +30 core_csi",
        ):
            self.assertIn(reason + " undefined or degraded", result["failures"])

    def test_observation_mismatch_and_no_targets(self):
        blocks = storms()
        with self.assertRaises(ValueError):
            assess(NAMES, blocks, [10, 10, 0])
        blocks["storm0"][1, 0] = 0
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            compare(blocks)


class Registry(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        out = Path(temp.name)
        self.enterContext(patch.object(tracker, "OUT", out))
        self.enterContext(
            patch.object(tracker, "REGISTRY", out / "tracker_champion.json")
        )
        (out / "decoded").mkdir()
        self.image = out / "decoded/scan.bin"
        self.image.write_bytes(bytes(328**2))
        self.index = out / "index.json"
        self.write_scans(range(0, 90, 5))
        self.state = {
            "metric": tracker.METRIC,
            "champion": "combined",
            "used_before": "20261218",
            "history": [],
            "pending": None,
        }
        self.state["pending"] = tracker.nomination(self.state, "rank", WINDOW)
        tracker.save(self.state)

    def write_scans(self, minutes, active=False):
        start = datetime(2027, 1, 1)
        keys = [(start + timedelta(minutes=m)).strftime("%Y%m%d%H%M") for m in minutes]
        scans = {
            k: {"t": minute(k), "sha": "scan", "active": active and k in keys}
            for k in ["202612312355", *keys, "202702010000"]
        }
        self.index.write_text(json.dumps(scans))

    def test_incomplete_schedule_cannot_lock_registry(self):
        for minutes in ([15], range(0, 85, 5)):
            self.write_scans(minutes)
            with self.assertRaisesRegex(ValueError, "eligible"):
                tracker.nomination(self.state, "rank", WINDOW)

    def test_replay_partial_calendar_and_retain(self):
        self.write_scans([m for m in range(0, 115, 5) if m != 100], active=True)
        rank = np.zeros((328, 328), np.uint8)
        rank[139:184, 139:184] = 12
        rank.tofile(self.image)
        self.state["pending"] = tracker.nomination(self.state, "rank", WINDOW)
        self.addCleanup(
            tracker.replay.cv2.setNumThreads, tracker.replay.cv2.getNumThreads()
        )
        for cached in (tracker.replay.index, tracker.replay.read):
            cached.cache_clear()
            self.addCleanup(cached.cache_clear)
        with (
            patch.object(tracker.replay, "OUT", self.image.parents[1]),
            patch.object(tracker_benchmark, "OUT", self.image.parents[1]),
            patch.object(tracker_benchmark, "ProcessPoolExecutor", ThreadPoolExecutor),
        ):
            decision = tracker.evaluate(self.state, 1)
        result = decision["result"]
        self.assertEqual(result["origins"], {"15": 14, "30": 11, "60": 5})
        self.assertEqual(result["scores"]["still"]["mean_fss"], 1.0)
        self.assertEqual(result["storms"], 1)
        self.assertEqual(decision["winner"], "combined")

    def decide(self, n):
        evidence = {"index": self.state["pending"]["index"]}
        with patch.object(
            tracker, "run_window", return_value=(storms(n), [n] * 3, evidence)
        ) as run:
            decision = tracker.evaluate(self.state, 1)
            run.assert_called_once_with(NAMES, WINDOW, 1)
        return decision

    def test_win_and_retain_both_consume_calendar(self):
        for n, winner in [(10, "rank"), (9, "combined")]:
            decision = self.decide(n)
            key = tracker.fingerprint(decision)
            new = tracker.record(self.state, decision, key)
            self.assertEqual(new["champion"], winner)
            self.assertEqual(new["history"], [decision])
            self.assertIsNone(new["pending"])
            with self.assertRaisesRegex(ValueError, "Reused"):
                tracker.validate_window(WINDOW, new["used_before"])
            with self.assertRaisesRegex(ValueError, "Stale"):
                tracker.record(new, decision, key)
            tracker.save(new)
            with patch.object(
                tracker.replay, "predict", return_value=iter(["maps"])
            ) as predict:
                self.assertEqual(tracker.champion_forecast("frames"), "maps")
                predict.assert_called_once_with("frames", (winner,), (5, 8, 14))

    def test_mismatched_approval_and_input_drift(self):
        decision = self.decide(10)
        with self.assertRaisesRegex(ValueError, "Approval"):
            tracker.record(self.state, decision, "old")
        self.image.write_bytes(bytes([1]) * 328**2)
        with self.assertRaisesRegex(
            ValueError, "^Nomination, source or archive changed$"
        ):
            tracker.evaluate(self.state, 1)

    def test_reject_reuse_and_duplicate_controls(self):
        for name in ("still", "combined", "unknown"):
            with self.assertRaisesRegex(
                ValueError, "^Expected one distinct radar challenger$"
            ):
                tracker.methods(name, "combined")
        self.assertEqual(
            tracker.methods("lk", "rank"), ("lk", "rank", "combined", "still")
        )
        with self.assertRaisesRegex(ValueError, "Reused"):
            tracker.validate_window(["20260301", "20261126"], "20261218")
        with self.assertRaisesRegex(ValueError, "bracket"):
            tracker.nomination(self.state, "rank", ["20270101", "20270301"])

    def test_registry_rejects_unearned_winner(self):
        decision = self.decide(9)
        new = tracker.record(self.state, decision, tracker.fingerprint(decision))
        new["champion"] = "rank"
        with self.assertRaisesRegex(
            ValueError, "^Tracker registry disagrees with decision history$"
        ):
            tracker.registry(json.dumps(new))
        new["history"][0]["winner"] = "rank"
        with self.assertRaisesRegex(
            ValueError, "^Winner disagrees with the evaluation$"
        ):
            tracker.registry(json.dumps(new))

    def test_uncommitted_nomination_cannot_open_archive(self):
        with (
            patch.object(tracker, "ROOT", tracker.REGISTRY.parent),
            patch("sys.argv", ["tracker.py", "evaluate"]),
            patch("tracker.subprocess.check_output", return_value=b"prior"),
            patch("tracker.run_window") as run,
            self.assertRaisesRegex(
                ValueError, "^Commit the nomination before evaluation$"
            ),
        ):
            tracker.main()
        run.assert_not_called()

    def test_evaluation_blocks_preexisting_source_changes(self):
        with (
            patch("sys.argv", ["tracker.py", "evaluate"]),
            patch.object(tracker, "ROOT", tracker.REGISTRY.parent),
            patch.object(tracker, "DIR", tracker.REGISTRY.parent / "study"),
            patch.object(
                tracker.subprocess,
                "check_output",
                side_effect=[tracker.REGISTRY.read_bytes(), b" M study/replay.py\n"],
            ) as git,
            patch.object(tracker, "evaluate") as evaluate,
            self.assertRaisesRegex(
                ValueError, "^Commit the nominated implementation before evaluation$"
            ),
        ):
            tracker.main()
        evaluate.assert_not_called()
        command = git.call_args.args[0]
        self.assertIn("--untracked-files=all", command[: command.index("--")])

    def test_source_guard_includes_ignored_modules_and_dependencies(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            study = root / "study"
            study.mkdir()
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            (root / ".gitignore").write_text("hidden.py\n")
            (study / "test_fields.py").touch()
            with (
                patch.object(tracker, "ROOT", root),
                patch.object(tracker, "DIR", study),
            ):
                tracker.require_committed_sources()
                for name in ("study/hidden.py", "study/replay.py", "uv.lock"):
                    path = root / name
                    path.touch()
                    with self.assertRaisesRegex(
                        ValueError, "Commit the nominated implementation"
                    ):
                        tracker.require_committed_sources()
                    path.unlink()

    def test_source_digest_covers_runtime_paths_and_excludes_tests(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            study = root / "study"
            paths = [
                "study/replay.py",
                "study/fields.py",
                "research/models.py",
                "evaluate.py",
                "rain.py",
                "serving/geometry.py",
                "uv.lock",
            ]
            for name in paths:
                (root / name).parent.mkdir(exist_ok=True)
                (root / name).write_text(name)
            (study / "test_fields.py").write_text("test")
            expected = {name: tracker.digest(name.encode()) for name in paths}
            with (
                patch.object(tracker, "ROOT", root),
                patch.object(tracker, "DIR", study),
            ):
                self.assertEqual(tracker.source_hash(), tracker.fingerprint(expected))

    def test_registry_rejects_nonfinite_data_before_replace(self):
        original = tracker.REGISTRY.read_text()
        self.assertEqual(original, json.dumps(self.state, indent=2) + "\n")
        with self.assertRaises(ValueError):
            tracker.save({**self.state, "history": [float("inf")]})
        self.assertEqual(tracker.REGISTRY.read_text(), original)

    def test_digest_requires_canonical_finite_json(self):
        self.assertEqual(
            tracker.fingerprint({"b": 1, "a": 2}),
            tracker.fingerprint({"a": 2, "b": 1}),
        )
        with self.assertRaises(ValueError):
            tracker.fingerprint({"mean_fss": float("nan")})

    def test_nomination_binds_half_open_calendar_and_excludes_errors(self):
        rows = json.loads(self.index.read_bytes())
        rows["202701010000"]["sha"] = "first"
        first = self.image.with_name("first.bin")
        first.write_bytes(bytes([4]) * 328**2)
        rows["202702010000"]["sha"] = "outside"
        rows["202701011530"] = {"error": "corrupt"}
        self.index.write_text(json.dumps(rows))
        expected = {
            "scan": tracker.digest(self.image.read_bytes()),
            "first": tracker.digest(first.read_bytes()),
        }
        locked = tracker.nomination(self.state, "rank", WINDOW)
        self.assertEqual(locked["decoded"], tracker.fingerprint(expected))
        del rows["202612312355"]
        for data in (rows, {}):
            self.index.write_text(json.dumps(data))
            with self.assertRaisesRegex(
                ValueError, "^Archive must bracket both evaluation boundaries$"
            ):
                tracker.nomination(self.state, "rank", WINDOW)

    def test_command_requires_action_known_method_and_approval(self):
        before = tracker.REGISTRY.read_bytes()
        with (
            patch("sys.argv", ["tracker.py", "--help"]),
            redirect_stdout(StringIO()) as help_text,
            self.assertRaises(SystemExit) as result,
        ):
            tracker.main()
        self.assertEqual(result.exception.code, 0)
        self.assertIn("Offline radar champion registry", help_text.getvalue())
        for args in ([], ["nominate", "bogus", *WINDOW], ["record"]):
            with (
                patch("sys.argv", ["tracker.py", *args]),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                tracker.main()
            self.assertEqual(error.exception.code, 2)
        self.assertEqual(tracker.REGISTRY.read_bytes(), before)

    def test_record_cannot_overwrite_intervening_change(self):
        decision = self.decide(10)
        original = tracker.REGISTRY.read_bytes()

        def concurrent_update(*args):
            tracker.save({**self.state, "pending": None})
            return decision

        with (
            patch.object(tracker, "ROOT", tracker.REGISTRY.parent),
            patch.object(tracker.subprocess, "check_output", return_value=original),
            patch.object(tracker, "require_committed_sources"),
            patch.object(tracker, "evaluate", side_effect=concurrent_update),
            patch(
                "sys.argv",
                ["tracker.py", "record", "--approve", tracker.fingerprint(decision)],
            ),
            redirect_stdout(StringIO()),
            self.assertRaisesRegex(ValueError, "^Registry changed during evaluation$"),
        ):
            tracker.main()
        self.assertIsNone(json.loads(tracker.REGISTRY.read_bytes())["pending"])

    def test_command_requires_exact_approval_and_preserves_history(self):
        def command(*args):
            stream = StringIO()
            with redirect_stdout(stream), patch("sys.argv", ["tracker.py", *args]):
                tracker.main()
            output = stream.getvalue()
            if output:
                self.assertEqual(
                    output,
                    json.dumps(json.loads(output), indent=2, allow_nan=False) + "\n",
                )
            return output

        original = tracker.REGISTRY.read_bytes()
        self.assertEqual(json.loads(command("standings")), standings())
        self.assertEqual(original, tracker.REGISTRY.read_bytes())
        with self.assertRaisesRegex(
            ValueError, "^Resolve the registered challenge first$"
        ):
            command("nominate", "lk", *WINDOW)
        tracker.save({**self.state, "pending": None})
        root = tracker.REGISTRY.parent
        evidence = {"index": self.state["pending"]["index"]}
        with (
            patch.object(tracker, "ROOT", root),
            patch.object(tracker, "require_committed_sources") as guard,
            patch.object(
                tracker, "source_hash", return_value=self.state["pending"]["source"]
            ),
            patch.object(
                tracker, "run_window", return_value=(storms(), [10] * 3, evidence)
            ) as run,
            patch.object(
                tracker.subprocess, "check_output", return_value=original
            ) as head,
        ):
            command("nominate", "rank", *WINDOW)
            self.assertEqual(tracker.REGISTRY.read_bytes(), original)
            result = json.loads(command("evaluate", "--workers", "2"))
            run.assert_called_once_with(NAMES, WINDOW, 2)
            guard.assert_called_once_with()
            head.assert_called_once_with(
                ["git", "show", "HEAD:tracker_champion.json"], cwd=root
            )
            self.assertEqual(tracker.REGISTRY.read_bytes(), original)
            self.assertEqual(result["decision"]["winner"], "rank")
            self.assertEqual(result["decision"]["evidence"], evidence)
            self.assertEqual(result["digest"], tracker.fingerprint(result["decision"]))
            with self.assertRaisesRegex(
                ValueError, "^Approval does not match the replayed decision$"
            ):
                command("record", "--approve", "old")
            self.assertEqual(tracker.REGISTRY.read_bytes(), original)
            self.assertEqual(
                json.loads(command("record", "--approve", result["digest"])), result
            )
            run.assert_called_with(NAMES, WINDOW, 4)
            self.assertEqual(run.call_count, 3)
            self.assertEqual(guard.call_count, 3)
            self.assertEqual(
                tracker.registry(tracker.REGISTRY.read_bytes()),
                {
                    "metric": "mean-fss9-v1",
                    "champion": "rank",
                    "pending": None,
                    "history": [result["decision"]],
                    "used_before": WINDOW[1],
                },
            )
            history = json.loads(command("historical"))
            run.assert_called_with(NAMES, ("20260301", "20261126"), 4)
            self.assertEqual(
                history,
                {
                    "retrospective": True,
                    "evidence": evidence,
                    "result": result["decision"]["result"],
                },
            )

    def test_calendar_bounds(self):
        tracker.validate_window(["20261218", "20261219"], "20261218")
        for window in (
            ["20261219", "20261219"],
            ["20261219", "20261218"],
            ["20261217", "20261225"],
        ):
            with self.assertRaisesRegex(
                ValueError, "^Reused or invalid evaluation window$"
            ):
                tracker.validate_window(window, "20261218")
        for bad in ("2026121", "202601010", "2026010X"):
            with self.assertRaisesRegex(ValueError, "^Expected YYYYMMDD$"):
                tracker.validate_window([bad, "20270401"], "20261218")
        for wrong in ("still", "invalid"):
            with self.assertRaisesRegex(ValueError, "^Unknown incumbent$"):
                tracker.methods("rank", wrong)

    def test_nomination_checks_decoded_size_and_rank(self):
        for size, rank in ((328**2 - 1, 0), (328**2 + 1, 0), (328**2, 17)):
            self.image.write_bytes(bytes([rank]) * size)
            with self.assertRaisesRegex(ValueError, "^Invalid decoded radar image$"):
                tracker.nomination(self.state, "rank", WINDOW)
        self.image.write_bytes(bytes([16]) * 328**2)
        locked = tracker.nomination(self.state, "rank", WINDOW)
        self.assertEqual(
            locked["decoded"],
            tracker.fingerprint({"scan": tracker.digest(self.image.read_bytes())}),
        )
        self.assertEqual(locked["index"], tracker.digest(self.index.read_bytes()))
        self.assertEqual(locked["candidate"], "rank")
        self.assertEqual(locked["incumbent"], "combined")

    def test_input_change_during_evaluation_cannot_be_approved(self):
        with (
            patch.object(
                tracker,
                "run_window",
                return_value=(storms(), [10] * 3, {"index": "wrong"}),
            ),
            self.assertRaisesRegex(ValueError, "^Inputs changed during evaluation$"),
        ):
            tracker.evaluate(self.state, 1)

        def replace_image(*args):
            self.image.write_bytes(bytes([1]) * 328**2)
            return storms(), [10] * 3, {"index": self.state["pending"]["index"]}

        with (
            patch.object(tracker, "run_window", side_effect=replace_image),
            self.assertRaisesRegex(ValueError, "^Inputs changed during evaluation$"),
        ):
            tracker.evaluate(self.state, 1)

    def test_history_requires_continuity(self):
        with self.assertRaisesRegex(
            ValueError, "^Commit a nomination before evaluation$"
        ):
            tracker.evaluate({**self.state, "pending": None}, 1)
        decision = self.decide(10)
        key = tracker.fingerprint(decision)
        stale = {**self.state, "used_before": "20261220"}
        with self.assertRaisesRegex(ValueError, "^Stale decision$"):
            tracker.record(stale, decision, key)
        new = tracker.record(self.state, decision, key)
        new["history"][0]["nomination"]["incumbent"] = "lk"
        with self.assertRaisesRegex(ValueError, "^Broken incumbent history$"):
            tracker.registry(json.dumps(new))
