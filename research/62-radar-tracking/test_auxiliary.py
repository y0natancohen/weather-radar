"""Synthetic checks for the supplemental radar experiments."""

import json
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import call, patch

import audit
import boundary
import consensus
import cv2
import latency
import lattice_check
import numpy as np
import replay
import stress
from fields import POINTS, SIZE, score
from inventory import minute


class ReplayThreadPool(ThreadPoolExecutor):
    """Keep worker limits explicit and catch batch sizes ignored by thread pools."""

    def __init__(self, max_workers, **kwargs):
        if max_workers is None:
            raise ValueError("Replay must not scale up to every available CPU")
        super().__init__(max_workers=max_workers, **kwargs)

    def map(self, fn, *iterables, timeout=None, chunksize=1):
        if not isinstance(chunksize, int) or chunksize < 1:
            raise ValueError("Process pool chunksize must be a positive integer")
        return super().map(fn, *iterables, timeout=timeout, chunksize=chunksize)


def frame():
    rank = np.zeros((328, 328), np.float32)
    rank[123:205, 123:205] = 12
    return (rank > 0).astype(np.uint8), rank


def stats(p):
    return score(*(np.full((82, 82), x, np.float32) for x in (p, p * 12, 12)))


class AuxiliaryTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(cv2.setNumThreads, cv2.getNumThreads())
        self.out = Path(self.enterContext(TemporaryDirectory()))
        self.groups = {
            "202603020015": "stormA",
            "202603020030": "stormA",
            "202603020100": "stormB",
        }
        self.lock = {
            "leads": {
                "15": {"name": "combined"},
                "30": {"name": "combined"},
                "60": {"name": "spread"},
            }
        }

    def archived(self, module):
        self.enterContext(
            patch.multiple(
                module,
                OUT=self.out,
                RESULTS=self.out,
                ProcessPoolExecutor=ReplayThreadPool,
            )
        )
        lock = self.enterContext(
            patch.object(module, "locked_selection", return_value=self.lock)
        )
        (self.out / "splits.json").write_text(json.dumps({"confirmation": self.groups}))
        folder = self.out / "confirmation"
        folder.mkdir()
        bank = np.full((len(self.groups), len(replay.NAMES), 14, SIZE), np.nan)
        for step in (5, 8, 14):
            bank[:, replay.NAMES.index("combined"), step - 1] = stats(0.25)
            bank[:, replay.NAMES.index("spread"), step - 1] = stats(0.75)
        np.savez(folder / "bank.npz", keys=list(self.groups), stats=bank)
        return lock

    def test_latency_holds_verification_time_fixed(self):
        lock = self.archived(latency)
        old = np.array([[stats(0)] * 3, [stats(1)] * 3])
        with patch.object(
            latency, "observed", return_value=(old, None, set())
        ) as observed:
            latency.run()
        lock.assert_called_once_with()
        observed.assert_called_once_with(
            (minute("202603020015"), ["combined", "spread"], (8, 11, 17))
        )
        report = json.loads((self.out / "latency.json").read_text())
        self.assertEqual(set(report), {"15", "30", "60"})
        for lead, item in report.items():
            long = lead == "60"
            self.assertEqual(item["forecast"], "spread" if long else "combined")
            self.assertEqual(set(item["scores"]), {"10", "25"})
            self.assertEqual(item["scores"]["10"]["origins"], 1)
            self.assertEqual(item["scores"]["25"]["brier"], 0 if long else 1)
            self.assertEqual(
                item["scores"]["10"]["brier"], (0.25 if long else 0.75) ** 2
            )
            self.assertEqual(
                item["gain_from_fresh"]["brier"]["gain"], -0.0625 if long else 0.4375
            )
            for metric in ("brier", "fss", "csi"):
                self.assertNotIn("leave_one_out", item["gain_from_fresh"][metric])

    def test_boundary_rechecks_only_observed_targets(self):
        key = "202603020015"
        t = minute(key)
        with (
            patch.object(cv2, "setNumThreads", wraps=cv2.setNumThreads) as threads,
            patch.object(boundary, "quartet", return_value=[frame()] * 4) as quartet,
            patch.object(boundary, "index", return_value={t + 25, t + 70}),
            patch.object(boundary, "read", return_value=frame()) as read,
            patch.object(
                boundary.features,
                "features",
                return_value={
                    "combined": [np.full((82, 82), p, np.float32) for p in (0, 0.5, 1)],
                    "rank": [np.full((82, 82), r, np.float32) for r in (0, 6, 12)],
                },
            ) as features,
        ):
            result = boundary.original(key)
        threads.assert_called_once_with(1)
        quartet.assert_called_once_with(t)
        self.assertEqual(features.call_args.args[1], (5, 8, 14))
        self.assertEqual([c.args[0] for c in read.call_args_list], [t + 25, t + 70])
        np.testing.assert_array_equal(result[[0, 2]], [stats(0), stats(1)])
        self.assertTrue(np.isnan(result[1]).all())

    def test_boundary_compares_spread_with_original(self):
        lock = self.archived(boundary)
        original = np.stack([stats(0), stats(1), stats(0.75)])
        partial = original.copy()
        partial[2] = np.nan
        with patch.object(
            boundary,
            "original",
            side_effect=lambda key: partial if key.endswith("0100") else original,
        ):
            boundary.main()
        lock.assert_called_once_with()
        result = json.loads((self.out / "boundary.json").read_text())
        self.assertEqual(set(result), {"15", "30", "60"})
        for lead, p, changed, n in [
            ("15", 0, 0, 3),
            ("30", 1, 3, 3),
            ("60", 0.75, 2, 2),
        ]:
            row = result[lead]
            self.assertEqual(row["changed_coverage_stats"], changed)
            self.assertEqual(row["scores"]["original"]["origins"], n)
            self.assertEqual(row["scores"]["extended"]["brier"], 0.5625)
            self.assertEqual(row["scores"]["spread"]["brier"], 0.0625)
            self.assertEqual(row["spread_vs_original"]["groups"], 2 if n == 3 else 1)
            self.assertEqual(
                row["spread_vs_original"]["brier"]["gain"], (1 - p) ** 2 - 0.0625
            )

    def test_stress_counts_each_warning_once_per_issue(self):
        def issue(t, names, steps):
            for message in ("edge", "edge", "missing"):
                warnings.warn(message, UserWarning, stacklevel=2)
            return t, names, None, steps, None

        with (
            patch.object(cv2, "setNumThreads", wraps=cv2.setNumThreads) as threads,
            patch.object(stress, "issue", side_effect=issue),
        ):
            observed = stress.observed((900, ("lk",), (5, 8, 14)))
        threads.assert_called_once_with(1)
        self.assertEqual(observed, (900, (5, 8, 14), {"edge", "missing"}))

    def test_stress_varying_age_and_day_gap(self):
        cases = {**self.groups, "202611252300": "late"}
        (self.out / "index.json").write_text("{}")
        self.enterContext(
            patch.multiple(
                stress,
                OUT=self.out,
                RESULTS=self.out,
                ProcessPoolExecutor=ReplayThreadPool,
            )
        )
        self.enterContext(
            patch.object(stress, "locked_selection", return_value=self.lock)
        )
        steps = (5, 6, 7, 8, 9, 10, 11, 14, 15, 16, 17)
        names = ["still", "combined", "lk", "rank", "spread"]
        bank = np.stack(
            [
                [stats(0 if name == "combined" else step / 32) for step in steps]
                for name in names
            ]
        )
        flags = np.zeros(bank.shape[:2])
        flags[4, -1] = 3
        with (
            patch.object(
                stress,
                "split",
                return_value=({"confirmation": cases}, {"confirmation": {"storms": 3}}),
            ) as split,
            patch.object(
                stress, "observed", return_value=(bank, flags, {"limit"})
            ) as observed,
        ):
            stress.run()
        split.assert_called_once_with({}, gap=1440)
        self.assertEqual(
            sorted(c.args[0] for c in observed.call_args_list),
            [(minute(k), names, steps) for k in ("202603020030", "202603020100")],
        )
        report = json.loads((self.out / "stress.json").read_text())
        self.assertEqual(report["counts"], {"storms": 3})
        self.assertEqual(report["sample"], 2)
        self.assertEqual(report["issues_with_warning"], {"limit": 2})
        self.assertEqual(set(report["leads"]), {"15", "30", "60"})
        for h, ages in report["leads"].items():
            self.assertEqual(set(ages), {"10", "15", "20", "25"})
            for age, result in ages.items():
                error = (1 - (int(h) + int(age)) / 160) ** 2
                scores = result["scores"]
                self.assertEqual(list(scores), names)
                self.assertEqual(
                    scores["spread"]["edge"], 2 if h == "60" and age == "25" else 0
                )
                self.assertEqual(scores["spread"]["brier"], error)
                self.assertEqual(
                    result["against_combined"]["brier"]["gain"],
                    1 - error if h == "60" else 0,
                )

    def test_consensus_sample_blends_probabilities_and_ranks(self):
        maps = []
        for p in (0, 0.25, 0.5, 1):
            data = np.full((3, 82, 82), p, np.float32)
            maps.append((data, data * 12, None))
        weights = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0.5, 0, 0, 0.5]])
        with (
            patch.object(cv2, "setNumThreads", wraps=cv2.setNumThreads) as threads,
            patch.object(consensus, "quartet", return_value=[frame()] * 4),
            patch.object(consensus, "predict", return_value=maps) as predict,
            patch.object(consensus, "index", return_value={1025, 1070}),
            patch.object(consensus, "read", return_value=frame()),
        ):
            grams = consensus.sample((1000, None))
            reports = consensus.sample((1000, weights))
        self.assertEqual(threads.call_args_list, [call(1), call(1)])
        self.assertEqual(
            predict.call_args.args[1:],
            (("lk", "rank", "combined", "spread"), (5, 8, 14)),
        )
        self.assertIsNone(grams[1])
        self.assertIsNone(reports[1])
        expected = [0, 0.25, 0.5, 1, 1]
        for h, p in ((0, 0.25), (2, 0.5)):
            np.testing.assert_allclose(grams[h], np.outer(expected, expected))
            np.testing.assert_array_equal(
                reports[h], [stats(x) for x in [0, 0.25, 0.5, 1, p]]
            )

    def test_consensus_training_embargo_uses_last_observation_in_group(self):
        groups = {
            "202501010000": "early",
            "202503312200": "late",
            "202503312220": "late",
            "202506302230": "last",
            "202509302200": "autumn",
        }
        gram = np.eye(5)
        with (
            ReplayThreadPool(1) as pool,
            patch.object(
                consensus,
                "sample",
                side_effect=lambda job: [
                    gram,
                    None if job[0] == minute("202503312200") else gram,
                    gram,
                ],
            ) as sample,
        ):
            model = consensus.train(pool, {"development": groups})
        self.assertEqual(
            [c.args[0] for c in sample.call_args_list],
            [(minute(k), None) for k in groups if not k.endswith("20")],
        )
        self.assertEqual(model["arms"], ("lk", "rank", "combined", "spread"))
        self.assertEqual(
            model["transport"],
            sha256((Path(__file__).parent / "transport.py").read_bytes()).hexdigest(),
        )
        self.assertEqual(
            {cut: r["counts"] for cut, r in model["cuts"].items()},
            {
                "20250401": [1, 1, 1],
                "20250701": [2, 1, 2],
                "20251001": [4, 3, 4],
                "20260101": [4, 3, 4],
            },
        )
        for fit in model["cuts"].values():
            np.testing.assert_allclose(fit["weights"], np.full((3, 4), 0.25))

    def test_consensus_evaluation_uses_latest_cut_and_eligible_origins(self):
        w = np.eye(4)[:3]
        model = {"cuts": {"20260101": {"weights": w}}}
        rows = [stats(p) for p in (0.5, 0.75, 0, 0.25, 1)]
        groups = {**self.groups, "202603020105": "skip"}
        with (
            ReplayThreadPool(1) as pool,
            patch.object(
                consensus,
                "sample",
                side_effect=lambda job: [
                    rows,
                    rows,
                    None if job[0] == minute("202603020100") else rows,
                ],
            ) as sample,
            patch.object(consensus, "locked_selection") as lock,
        ):
            report = consensus.evaluate(
                pool, {"confirmation": groups}, "confirmation", model
            )
        lock.assert_called_once_with()
        self.assertEqual(
            [call.args[0][0] for call in sample.call_args_list],
            list(map(minute, self.groups)),
        )
        np.testing.assert_array_equal(sample.call_args.args[0][1], w)
        self.assertEqual(set(report), {"15", "30", "60"})
        for h, item in report.items():
            self.assertEqual(
                item["summary"]["consensus"]["origins"], 2 if h == "60" else 3
            )
            self.assertEqual(item["summary"]["consensus"]["brier"], 0)
            self.assertEqual(item["against_combined"]["brier"]["gain"], 1)
            self.assertEqual(item["against_combined"]["groups"], 1 if h == "60" else 2)
            for metric in ("brier", "fss", "csi"):
                self.assertNotIn("leave_one_out", item["against_combined"][metric])

    def test_export_weights_begin_at_cut_and_archives_must_match(self):
        self.enterContext(patch.object(consensus, "OUT", self.out))
        folder = self.out / "transfer"
        folder.mkdir()
        stamps = np.array([minute(cut + "0000") for cut in consensus.CUTS])
        stamps = np.r_[stamps[0] - 5, stamps]
        model = {"transport": "source", "cuts": {}}
        for i, name in enumerate(("lk_pure", "rank_pure", "lk_combined", "lk_spread")):
            model["cuts"][consensus.CUTS[i]] = {
                "weights": np.roll(np.eye(4), i, axis=1)[:3]
            }
            path = folder / f"{name}.npz"
            data = np.full((len(stamps), 3, 2), i)
            np.savez(
                path, source="source", issue=stamps, inputs="input", projected=data
            )
        consensus.export(model)
        with np.load(folder / "consensus_pure.npz") as z:
            self.assertEqual(str(z["inputs"]), "input")
            self.assertEqual(str(z["source"]), "source")
            np.testing.assert_array_equal(z["issue"], stamps)
            expected = [[1.5] * 3, [0, 1, 2], [1, 2, 3], [2, 3, 0], [3, 0, 1]]
            np.testing.assert_array_equal(
                z["projected"], np.repeat(np.array(expected)[:, :, None], 2, axis=2)
            )
        for field, value in [
            ("issue", stamps + 5),
            ("inputs", "corrupt"),
            ("source", "other"),
        ]:
            args = {
                "source": "source",
                "issue": stamps,
                "inputs": "input",
                "projected": data,
            }
            np.savez(path, **{**args, field: value})
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                consensus.export(model)

    def test_lattice_requires_matching_reference_counts_per_point(self):
        counts = np.zeros((4, 9, 3), dtype=int)
        counts[0, 0] = [1, 2, 3]
        counts[1, 1] = [2, 3, 1]
        reference = {
            f"grid_{x}_{y}": {
                name: {"n": 7, "hit": 0, "fp": 0, "fn": 0}
                for name in ("repeat", "advect")
            }
            for x, y in POINTS
        }
        reference["grid_1_1"]["advect"]["n"] = 6
        result = lattice_check.summarize(counts, 7, reference)
        self.assertEqual(
            result["repeat"],
            {
                "n": 63,
                "hit": 1,
                "fp": 2,
                "fn": 3,
                "csi": 1 / 6,
                "different_points": ["grid_-1_-1"],
            },
        )
        self.assertEqual(
            result["advect"]["different_points"], ["grid_-1_0", "grid_1_1"]
        )
        self.assertEqual(result["advect"]["csi"], 1 / 3)
        for name in ("lk", "lk_sigma2"):
            self.assertEqual(
                result[name], {"n": 63, "hit": 0, "fp": 0, "fn": 0, "csi": None}
            )

    def test_lattice_prediction_separates_smoothed_returns(self):
        maps = np.zeros((3, 82, 82), np.float32)
        maps[0][lattice_check.PIXELS] = 0.5
        maps[1] = 0.49
        maps[2] = 1
        with (
            patch.object(
                lattice_check, "features", return_value={"live": np.zeros((3, 66, 66))}
            ),
            patch.object(lattice_check.transport, "flows", return_value={"lk": None}),
            patch.object(
                lattice_check.transport, "forecast", return_value=(maps, None)
            ),
        ):
            predictions = lattice_check.predict([frame()] * 4)
        self.assertEqual(predictions.shape, (4, 3, 9))
        np.testing.assert_array_equal(
            predictions.sum(axis=-1), [[9, 9, 9], [0, 0, 0], [9, 0, 9], [0, 0, 9]]
        )

    def test_lattice_scores_only_targets_inside_calendar(self):
        t = minute("202611230000")
        times = {t + k for k in [-85, -80, -75, -70, -25, -20, -15, -10, 0, 15, 30, 60]}
        p = np.zeros((4, 3, 9), bool)
        p[0] = True
        p[2, :, :4] = True
        p[3, :, 0] = True
        with (
            patch.object(cv2, "setNumThreads", wraps=cv2.setNumThreads) as threads,
            patch.object(lattice_check, "index", return_value=times),
            patch.object(lattice_check, "read", return_value=frame()),
            patch.object(lattice_check, "quartet", return_value=[frame()] * 4),
            patch.object(lattice_check, "predict", return_value=p),
            patch.object(lattice_check, "locked_selection") as lock,
        ):
            result = lattice_check.run("confirmation")
        threads.assert_called_once_with(1)
        lock.assert_called_once_with()
        for h, origins in [
            ("15", [t - 10]),
            ("30", [t - 10]),
            ("60", [t - 70, t - 10]),
        ]:
            row = result[h]
            self.assertEqual(
                row["epoch_minute_digest"],
                sha256(json.dumps(origins).encode()).hexdigest(),
            )
            self.assertEqual(row["repeat"]["csi"], 1)
            self.assertEqual(row["advect"]["fn"], 9 * len(origins))
            self.assertEqual(row["lk"]["csi"], 4 / 9)
            self.assertEqual(row["lk_disagreements"], 4 * len(origins))
            self.assertEqual(row["lk_sigma2_disagreements"], len(origins))

    def test_audit_recovery_and_forecast_hash(self):
        self.enterContext(patch.object(audit, "OUT", self.out))
        folder = self.out / "selection"
        folder.mkdir()
        with (
            patch.object(cv2, "setNumThreads", wraps=cv2.setNumThreads) as threads,
            self.assertRaisesRegex(ValueError, "^Incomplete selection$"),
        ):
            audit.verify()
        threads.assert_called_once_with(1)
        keys = [f"202501{i // 12 + 1:02}00{i % 12 * 5:02}" for i in range(150)]
        (self.out / "splits.json").write_text(json.dumps({"selection": keys}))
        forecast = (
            np.array([1.0, 2.0, np.nan]),
            np.array([1]),
            np.array([1]),
            np.array([1]),
            "digest",
        )

        def save(path, stamps, names=replay.NAMES, steps=replay.STEPS):
            np.savez(
                path,
                keys=stamps,
                names=names,
                steps=steps,
                stats=[forecast[0]] * len(stamps),
                hashes=[forecast[-1]] * len(stamps),
                signature="locked",
            )

        for i, key in enumerate(keys):
            path = folder / f"{key}.npz"
            if i % 15 == 0:
                save(path, keys[i : i + 4])
            else:
                path.touch()
        first = folder / f"{keys[0]}.npz"
        for bad in ({"names": replay.NAMES[1:]}, {"steps": replay.STEPS[:-1]}):
            save(first, keys[:4], **bad)
            with self.assertRaisesRegex(ValueError, "^Wrong study$"):
                audit.verify()
        save(first, keys[:4])
        self.enterContext(
            patch.object(
                audit,
                "index",
                return_value={
                    minute(k): {"active": i >= 4} for i, k in enumerate(keys)
                },
            )
        )
        history = self.enterContext(
            patch.object(audit, "quartet", side_effect=lambda t: [t])
        )
        rerun = self.enterContext(patch.object(replay, "issue", return_value=forecast))
        with (
            patch.object(audit, "issue", return_value=(*forecast[:-1], "changed")),
            self.assertRaisesRegex(ValueError, "^Different forecast hash$"),
        ):
            audit.verify()
        with (
            patch.object(
                audit, "issue", return_value=(forecast[0] + 1e-9, *forecast[1:])
            ),
            self.assertRaises(AssertionError),
        ):
            audit.verify()
        flow = {
            name: np.array([-10 if i == 1 else i])
            for i, name in enumerate(replay.NAMES[:7])
        }
        with (
            patch.object(
                audit, "issue", return_value=(forecast[0] + 1.5e-12, *forecast[1:])
            ) as issue,
            patch.object(audit, "shard", wraps=replay.shard) as shard,
            patch.object(audit, "flows", return_value=flow) as flows,
            patch.object(audit, "time") as clock,
        ):
            clock.perf_counter.side_effect = [
                v for i in range(100) for v in (200, 201 + i)
            ]
            result = audit.verify()
        self.assertEqual(shard.call_args_list[0].args[0][-1], "locked")
        expected = [keys[0], *keys[17::15]]
        self.assertEqual(
            [row.args for row in issue.call_args_list],
            [(minute(k), replay.NAMES, replay.STEPS) for k in expected],
        )
        rerun.assert_called_once_with(minute(keys[0]), replay.NAMES, replay.STEPS)
        sample = np.random.default_rng(62).choice(keys, 100, replace=False)
        self.assertEqual(
            [row.args for row in history.call_args_list], [(minute(k),) for k in sample]
        )
        self.assertEqual(
            [row.args for row in flows.call_args_list], [([minute(k)],) for k in sample]
        )
        np.testing.assert_allclose(result["seven_flows_ms_p50_p90"], [50500, 90100])
        self.assertEqual(result["repeated_identical"], 10)
        self.assertTrue(result["resumed"])
        self.assertTrue(result["stale_rejected"])
        self.assertEqual(result["timing_sample"], 100)
        self.assertEqual(result["counts"]["still"], {"stationary": 100, "at_limit": 0})
        self.assertEqual(result["counts"]["shift"], {"stationary": 0, "at_limit": 100})
        self.assertEqual(result["counts"]["lk"], {"stationary": 0, "at_limit": 0})
        with (
            patch.object(audit, "issue", return_value=forecast),
            patch.object(audit, "flows", return_value={"lk": np.array([np.nan])}),
            self.assertRaisesRegex(ValueError, "^Nonfinite vector$"),
        ):
            audit.verify()
        with (
            patch.object(audit, "issue", return_value=forecast),
            patch.object(replay, "issue", return_value=(*forecast[:-1], "mismatch")),
            self.assertRaisesRegex(ValueError, "^Interrupted shard mismatch$"),
        ):
            audit.verify()
        real_shard = replay.shard
        for resume, error, message in (
            (1, ValueError, "^Expected resume to reuse identical shard$"),
            (0, AssertionError, "^Reused stale shard$"),
        ):

            def broken_resume(job, resume=resume):
                return (
                    resume
                    if (job[0] / f"{job[1][0]}.npz").exists()
                    else real_shard(job)
                )

            with (
                patch.object(audit, "issue", return_value=forecast),
                patch.object(audit, "shard", side_effect=broken_resume),
                self.assertRaisesRegex(error, message),
            ):
                audit.verify()
