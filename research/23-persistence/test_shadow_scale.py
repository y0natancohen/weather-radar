"""Check three generations of half-hour receipts and the frozen radar replay."""
from datetime import datetime
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "16-forward"))
import shadow
from verify_shadow import verify_issue
from predictors import index_images, RADAR_FOLDERS, ENRICHED


class ScaleShadowTest(unittest.TestCase):
    def test_selection_examples_reproduce_frozen_scale(self):
        point = HERE.parent / "07-point"
        index = index_images((*RADAR_FOLDERS, *ENRICHED, point/"cache/radar"))
        scores = json.loads((shadow.SCALE/"scale-scores.json").read_text())["selection"]["30"]
        self.assertEqual(shadow.LONG_LOCKS[shadow.SCALE/"scale-lock.json"],
                         shadow.forecast.digest(shadow.SCALE/"scale-lock.json"))
        for case in scores["largest_changes"]:
            scan = case["scan"]
            paths = [index[k] for k in shadow.forecast.winter.input_stamps(scan)]
            issue = shadow.forecast.storm.g.issue_time(scan)
            p = shadow.point_predictions(issue, scan, paths, {})
            self.assertEqual([h for h in p if "scale_decay" in p[h]], [30])
            self.assertAlmostEqual(p[30]["scale_decay"], case["candidate"], places=7)
            self.assertAlmostEqual(p[30]["growth"], case["anchor"], places=7)

    def test_wide_archive_and_fixed_model_cutoff(self):
        issue = datetime.fromisoformat("2026-12-08T05:25:00+02:00")
        with TemporaryDirectory() as tmp, patch.object(shadow,"collect",return_value={}) as collect:
            folder = Path(tmp)
            shadow.capture(issue, folder/"issue.json", folder)
            gauge = next(url for key,url,_ in collect.call_args.args[0] if key == "gauge")
            self.assertIn("/202612080325/202612080505/", gauge)
        scan = "202612080515"
        rows = [dict(scan=scan,horizon=15,live=.4,growth=.3,lag5=.2)]
        original = {issue-i*shadow.MIN:float(i%2) for i in range(20,80)}
        wider = {issue-i*shadow.MIN:100.0 for i in (*range(20),*range(80,121))}
        matrix = shadow.forecast.storm.dep.matrix
        first, known = matrix(rows, original, 20)
        second, known_wide = matrix(rows, original | wider, 20)
        self.assertTrue(known[0] and known_wide[0])
        self.assertEqual(first.tolist(),second.tolist())
        del original[issue-20*shadow.MIN]
        _, missing = matrix(rows, original | wider, 20)
        self.assertFalse(missing[0])

    def test_verification_uses_only_issued_probabilities(self):
        issue = datetime.fromisoformat("2026-12-08T05:10:00+02:00")
        target = issue + 30*shadow.MIN
        def fetch(url, body):
            body.write_text(json.dumps(dict(data=dict(records=[
                dict(sid="299",orig_winter_date=target.isoformat(),Rain_1_min=.1)]))))
            return dict(ok=True,http="200",error="")
        for extras in ({}, {"neighborhood":.5}, {"neighborhood":.5, "scale_decay":.3}):
            with TemporaryDirectory() as tmp:
                source = Path(tmp)/"issue.json"
                dest = Path(tmp)/"labels.json"
                probabilities = dict(growth=.21,live=.15,**extras)
                source.write_text(json.dumps(dict(status="recorded before issue",issue=issue.isoformat(),
                    recorded_at=(issue-shadow.MIN).isoformat(),predictions={"30":dict(target=target.isoformat(),**probabilities)})))
                verify_issue(source,dest,target,fetch)
                self.assertEqual(json.loads(dest.read_text())["labels"]["30"]["brier"],
                                 {k:(1-v)**2 for k,v in probabilities.items()})


if __name__=="__main__":
    unittest.main()
