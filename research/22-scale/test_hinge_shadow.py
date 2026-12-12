"""Verify upper-tail compression on archived frames and historical receipt schemas."""
from datetime import datetime
import json
from math import exp, log
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"16-forward"))
import shadow
from verify_shadow import verify_issue
from predictors import index_images, RADAR_FOLDERS, ENRICHED


class HingeShadowTest(unittest.TestCase):
    def test_frozen_forecasts_on_either_side_of_pivot(self):
        lock = HERE / "hinge-lock.json"
        self.assertEqual(shadow.LONG_LOCKS[lock], shadow.forecast.digest(lock))
        beta, = json.loads(lock.read_text())["coefficients"]
        self.assertEqual(json.loads(lock.read_text())["family"], "above_10pct")
        point = HERE.parent / "07-point"
        files = index_images((*RADAR_FOLDERS,*ENRICHED,point/"cache/radar"))
        case = json.loads((HERE.parent/"21-long/path-scores.json").read_text())["selection"]["60"]["cases"]["largest_gain"]
        field = HERE.parent/"16-forward/cache/shadow/20261208T0225Z"
        receipt = json.loads((field.parents[2]/"shadow"/(field.name+".json")).read_text())
        low = receipt["predictions"]["60"]["path_peak"]
        self.assertLess(low,.1)
        self.assertGreater(case["challenger"],.1)
        for scan, expected, index in [(case["scan"],case["challenger"],files),(receipt["scan"],low,index_images([field]))]:
            issue = shadow.forecast.storm.g.issue_time(scan)
            paths = [index[k] for k in shadow.forecast.winter.input_stamps(scan)]
            p = shadow.point_predictions(issue,scan,paths,{})
            self.assertAlmostEqual(p[60]["path_peak"],expected,places=7)
            odds = log(expected/(1-expected))
            new = 1/(1+exp(-odds-beta*max(0, odds-log(.1/.9))))
            self.assertAlmostEqual(p[60]["path_hinge"],new,places=7)
            self.assertEqual([h for h in p if "path_hinge" in p[h]],[60])

    def test_verifies_only_issued_candidates(self):
        issue = datetime.fromisoformat("2026-12-08T04:25:00+02:00")
        target = issue + 60*shadow.MIN
        def fetch(url,body):
            row = dict(sid="299",orig_winter_date=target.isoformat(),Rain_1_min=0)
            body.write_text(json.dumps(dict(data=dict(records=[row]))))
            return dict(ok=True,http="200",error="")
        for extra in ({},{"path_peak":.4},{"path_peak":.4,"path_hinge":.26}):
            with TemporaryDirectory() as tmp:
                source=Path(tmp)/"issue.json"
                dest=Path(tmp)/"labels.json"
                p=dict(growth=.3,live=.35,**extra)
                source.write_text(json.dumps(dict(status="recorded before issue",issue=issue.isoformat(),
                        recorded_at=(issue-shadow.MIN).isoformat(),predictions={"60":dict(target=target.isoformat(),**p)})))
                verify_issue(source,dest,target,fetch)
                self.assertEqual(json.loads(dest.read_text())["labels"]["60"]["brier"],{k:v**2 for k,v in p.items()})


if __name__=="__main__":
    unittest.main()
