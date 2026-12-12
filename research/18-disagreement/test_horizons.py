"""Verify prospective lead calibration and incremental verification without network access."""
import csv
from datetime import datetime
import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"16-forward"))
import shadow
from verify_shadow import verify_issue
from predictors import index_images, RADAR_FOLDERS, ENRICHED

class HorizonTests(unittest.TestCase):
    def test_archived_features_at_all_five_leads(self):
        point=shadow.forecast.RESEARCH/"07-point"
        with gzip.open(point/"selection-features.csv.gz","rt") as f:
            rows=list(csv.DictReader(f))
        scan=max((r for r in rows if r["scan_lead"]=="70"),key=lambda r:float(r["growth"]))["scan"]
        files=index_images((*RADAR_FOLDERS,*ENRICHED,point/"cache/radar"))
        issue=shadow.forecast.storm.g.issue_time(scan)
        pred=shadow.point_predictions(issue,scan,[files[t] for t in shadow.forecast.winter.input_stamps(scan)],{})
        for h in (5,10,15,30,60):
            source=next(r for r in rows if r["scan"]==scan and int(r["scan_lead"])==10+h)
            inputs=[dict(horizon=h,growth=float(source["growth"]),live=float(source["live"]))]
            for model,name in (("growth","finalist"),("live","reference")):
                self.assertAlmostEqual(pred[h][model],shadow.forecast.storm.g.base(inputs,name)[0],places=7)
            self.assertEqual(datetime.fromisoformat(pred[h]["target"]),issue+h*shadow.MIN)
            self.assertEqual("challenger" in pred[h],h in (5,15))

    def test_matches_preexisting_wet_radar_forecast(self):
        path=shadow.HERE/"shadow/20261208T0045Z.json"
        record=json.loads(path.read_text())
        issue=datetime.fromisoformat(record["issue"])
        folder=shadow.HERE/"cache/shadow"/path.stem
        paths=[folder/(key+".png") for key in shadow.forecast.winter.input_stamps(record["scan"])]
        pred=shadow.point_predictions(issue,record["scan"],paths,shadow.forecast.winter.load_minutes(cache=folder))
        for h in (5,15):
            for model in ("growth","live","challenger"):
                self.assertAlmostEqual(pred[h][model],record["predictions"][str(h)][model],places=7)

    def test_incremental_and_legacy(self):
        issue=datetime.fromisoformat("2026-12-08T02:45:00+02:00")
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"issue.json"
            dest=Path(tmp)/"score.json"
            preds={}
            for h in (5,10,15,30,60):
                pred=dict(growth=.1,live=.2,target=(issue+h*shadow.MIN).isoformat())
                if h in (5,15):
                    pred["challenger"]=.3
                preds[h]=pred
            path.write_text(json.dumps(dict(issue=issue.isoformat(),recorded_at=(issue-shadow.MIN).isoformat(),
                status="recorded before issue",predictions=preds)))
            original=path.read_bytes()
            reported=[5]
            def fetch(url,body):
                rec=[dict(sid="299",orig_winter_date=preds[h]["target"],Rain_1_min=.2) for h in reported]
                body.write_text(json.dumps(dict(data=dict(records=rec))))
                return dict(ok=True,http="200",error="",batch=list(reported))
            verify_issue(path,dest,issue+10*shadow.MIN,fetch)
            early=json.loads(dest.read_text())["labels"]
            self.assertEqual(set(early),{"5"})
            reported[:]=[10,15,30,60]
            verify_issue(path,dest,issue+31*shadow.MIN,fetch)
            later=json.loads(dest.read_text())["labels"]
            self.assertEqual(set(later),{"5","10","15","30"})
            self.assertEqual(later["5"],early["5"])
            self.assertEqual(set(later["10"]["brier"]),{"growth","live"})
            verify_issue(path,dest,issue+60*shadow.MIN,fetch)
            self.assertEqual(len(json.loads(dest.read_text())["labels"]),5)
            self.assertEqual(original,path.read_bytes())
            old=shadow.HERE/"shadow/20261207T2350Z.json"
            dest.write_bytes((shadow.HERE/"shadow-verification"/old.name).read_bytes())
            previous=dest.read_bytes()
            verify_issue(old,dest,issue,lambda *_: self.fail("Fetched complete legacy issue"))
            self.assertEqual(dest.read_bytes(),previous)

if __name__=="__main__":
    unittest.main()
