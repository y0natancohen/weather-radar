"""Compare prospective candidate inference with archived scores and exact issued schemas."""
from datetime import datetime
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"16-forward"))
import shadow
from verify_shadow import verify_issue
from predictors import index_images,RADAR_FOLDERS,ENRICHED


class ShadowLongTest(unittest.TestCase):
    def test_archived_cases_reproduce_both_candidates(self):
        point=HERE.parent/"07-point"
        files=index_images((*RADAR_FOLDERS,*ENRICHED,point/"cache/radar"))
        for h,name,scores in [(30,"neighborhood","neighborhood"),(60,"path_peak","path")]:
            panel=json.loads((HERE/(scores+"-scores.json")).read_text())["selection"][str(h)]
            for case in panel["cases"].values():
                scan=case["scan"]
                issue=shadow.forecast.storm.g.issue_time(scan)
                inputs=[files[k] for k in shadow.forecast.winter.input_stamps(scan)]
                p=shadow.point_predictions(issue,scan,inputs,{})
                self.assertAlmostEqual(p[h][name],case["challenger"],places=7)
                self.assertAlmostEqual(p[h]["growth"],case["growth"],places=7)
                for lead in p:
                    self.assertEqual("neighborhood" in p[lead],lead==30)
                    self.assertEqual("path_peak" in p[lead],lead==60)

    def test_issued_models_only(self):
        issue=datetime.fromisoformat("2026-12-08T04:15:00+02:00")
        for include_path in (False,True):
            with TemporaryDirectory() as tmp:
                p={h:dict(target=(issue+h*shadow.MIN).isoformat(),growth=.2,live=.1) for h in (30,60)}
                p[30]["neighborhood"]=.35
                if include_path:
                    p[60]["path_peak"]=.08
                record=dict(status="recorded before issue",issue=issue.isoformat(),
                            recorded_at=(issue-shadow.MIN).isoformat(),predictions=p)
                source=Path(tmp)/"issue.json"; dest=Path(tmp)/"labels.json"
                source.write_text(json.dumps(record))
                def fetch(url,body):
                    records=[dict(sid="299",orig_winter_date=pred["target"],Rain_1_min=0) for pred in p.values()]
                    body.write_text(json.dumps(dict(data=dict(records=records))))
                    return dict(ok=True,http="200",error="")
                verify_issue(source,dest,issue+60*shadow.MIN,fetch)
                scores=json.loads(dest.read_text())["labels"]
                for h in p:
                    self.assertEqual(scores[str(h)]["brier"],{k:v**2 for k,v in p[h].items() if k!="target"})

    def test_modified_candidate_aborts_capture(self):
        issue=datetime.fromisoformat("2026-12-08T04:15:00+02:00")
        with TemporaryDirectory() as tmp, patch.object(shadow,"collect",return_value={}), patch.dict(
            shadow.LONG_LOCKS,{shadow.LONG/"path-lock.json":"bad"}
        ):
            dest=Path(tmp)/"blocked.json"
            with self.assertRaisesRegex(ValueError,"Frozen model changed"):
                shadow.capture(issue,dest,Path(tmp))
            self.assertFalse(dest.exists())


if __name__=="__main__":
    unittest.main()
