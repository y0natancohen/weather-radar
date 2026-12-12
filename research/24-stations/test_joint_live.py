from datetime import datetime,timezone,timedelta
import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.special import expit,logit
import climate
import joint_live as live

class JointLive(unittest.TestCase):
    def test_archived_fields_match_frozen_probabilities(self):
        year="2024";m,cm,_=live.frozen();v=climate.panel(year)
        raw=climate.j.n.coastal(year);south,_=climate.j.south.retrieve(year);dagan,_=climate.j.n.parse_station(year)
        t=np.arange(110,len(raw),10);e=t-50;known=np.r_[0,np.cumsum(np.isfinite(raw))]
        t=t[(known[e+1]-known[e-59]==60)&np.isfinite(raw[t])]
        rows=[0]
        for condition in [v["z"]["south"][:,0],v["z"]["southeast"][:,0],v["rows"][:,2]>0]:
            rows.append(int(np.flatnonzero(condition & (t>4500))[0]))
        for i in rows:
            target=t[i];cut=target-50
            recent=raw[cut+1-np.arange(1,61)]
            prior=np.full(4320,np.nan);idx=cut-np.arange(60,4380);present=idx>=0;prior[present]=raw[idx[present]]
            j=target//10-7;ids=j-np.arange(6)
            values=lambda a:np.where(ids>=0,a[np.maximum(0,ids)],np.nan)
            coverage,feat,prob=live.predict(recent,prior,values(south),values(dagan[:,0]),dagan[j,1],dagan[j,2],(m,cm,live.frozen()[2]))
            p=v["x"][m["local"]][i]@m["coef"];r=v["z"][m["region"]][i]@m["rcoef"]
            adjust=climate.cov(v,cm["rate"],cm["selected"])[i]*cm["weight"]
            np.testing.assert_allclose([prob[k] for k in ("original","local","regional","recent_climate_local","recent_climate_regional")],
                                       [v["growth"][i],expit(p),expit(p+r),expit(p+adjust),expit(p+r+adjust)],rtol=1e-12)
            self.assertEqual(coverage["recent"],60)
    def test_missing_recent_and_unsent_inputs(self):
        models=live.frozen();last=np.zeros(60);older=np.full(4320,np.nan);s=np.full(6,np.nan)
        _,f,p=live.predict(last,older,s,s,np.nan,np.nan,models)
        self.assertEqual(f["climate_adjustment"],0)
        self.assertEqual(p["local"],p["recent_climate_regional"])
        last[50]=np.nan
        self.assertFalse(live.predict(last,older,s,s,np.nan,np.nan,models)[2])

    def test_missing_last_regional_report_closes_only_its_own_gate(self):
        models=live.frozen()
        coast=np.zeros(60);prior=np.zeros(4320)
        south=np.array([.1,0,0,0,0,0])
        east=south.copy()
        _,features,a=live.predict(coast,prior,south,east,140,3,models)
        self.assertTrue(features["ashdod_gate"] and features["bet_dagan_gate"])
        east[-1]=np.nan
        _,features,b=live.predict(coast,prior,south,east,140,3,models)
        self.assertTrue(features["ashdod_gate"])
        self.assertFalse(features["bet_dagan_gate"])
        self.assertGreater(a["regional"],b["regional"])
        self.assertGreater(b["regional"],b["local"])

    def test_regional_window_after_upstream_hour_rounding(self):
        issue = datetime(2026, 12, 8, 4, 15, tzinfo=timezone.utc)
        for source in ("ashdod", "dagan"):
            self.assertIn("/202612080430/202612080601/", live.source_url(issue, source))
            self.assertIn("/202612080510/202612080601/", live.source_url(issue + timedelta(minutes=40), source))
        records = [dict(date_for_sort=f"2026120805{minute}", sid="54", sname="Bet Dagan",
                        Rain=rain, WD=direction, WS=speed)
                   for minute, rain, direction, speed in [("20", 0, 315, 2), ("30", 5, 90, 8)]]
        values, wind = live.window(issue, "dagan", json.dumps({"data": {"records": records}}).encode(),
                                   issue - timedelta(minutes=1))
        self.assertEqual(np.isfinite(values).sum(), 1)
        self.assertEqual(values[0], 0)
        self.assertEqual(wind, (315, 2))

    def test_late_coastal_recovery_preserves_original_and_reuses_regions(self):
        issue = datetime.now(timezone.utc).replace(second=0, microsecond=0)
        issue += timedelta(minutes=(5-issue.minute) % 10 or 10)
        cutoff = issue - timedelta(minutes=55)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            attempts = {k: [] for k in ("ashdod", "dagan", "coast")}
            used = {}
            def store(source, rows):
                raw = json.dumps({"data": {"records": rows}}).encode()
                name = source + "-1.json"
                (folder / name).write_bytes(raw)
                attempts[source].append(dict(ok=True, file=name, sha256=sha256(raw).hexdigest(),
                                             receipt=datetime.now(timezone.utc).isoformat()))
                used[source] = name
            for source, sid, name in (("ashdod", "124", "Ashdod Port"), ("dagan", "54", "Bet Dagan")):
                store(source, [dict(sid=sid, sname=name, Rain=int(source=="ashdod"), WD=320, WS=7,
                                    date_for_sort=(cutoff-timedelta(minutes=x)).astimezone(live.STANDARD).strftime("%Y%m%d%H%M"))
                               for x in range(0, 60, 10)])
            cutoff = issue - timedelta(minutes=35)
            coast = [dict(sid="299", orig_winter_date=(cutoff-timedelta(minutes=x)).astimezone(live.STANDARD).isoformat(),
                          Rain_1_min=0) for x in range(60)]
            store("coast", coast[5:])
            first = dict(issue=issue.isoformat(), target=(issue+timedelta(minutes=15)).isoformat(),
                         attempts=attempts, used=used, probabilities={},
                         coverage=dict(recent=55, prior=0, bet_dagan=6, ashdod=6, wind=True))
            original = json.dumps(first).encode()
            (folder / "issue.json").write_bytes(original)
            def fetch(url, path, timeout):
                self.assertIn("Rain_1_min", url)
                raw = json.dumps({"data": {"records": coast}}).encode()
                path.write_bytes(raw)
                return dict(ok=True, sha256=sha256(raw).hexdigest(), receipt=datetime.now(timezone.utc).isoformat())
            with patch.object(live, "retrieve", side_effect=fetch) as requests:
                live._availability(issue, folder)
                live._availability(issue, folder)
            self.assertEqual(requests.call_count, 1)
            snapshot = json.loads((folder / "availability.json").read_text())
            self.assertEqual(snapshot["coverage"]["recent"], 60)
            self.assertEqual(snapshot["used"]["coast"], "coast-availability.json")
            self.assertTrue(snapshot["features"]["ashdod_gate"])
            self.assertGreater(snapshot["conditional_probabilities"]["regional"], snapshot["conditional_probabilities"]["local"])
            self.assertEqual((folder / "issue.json").read_bytes(), original)

    def test_late_forecast_scores_the_same_target_as_any_original_forecast(self):
        issue = datetime.now(timezone.utc).replace(second=0, microsecond=0) - timedelta(hours=1)
        target = issue + timedelta(minutes=15)
        available = {"trusted": True}
        for original_probs in ({}, {"local": .01}):
            with self.subTest(original_probs=original_probs), TemporaryDirectory() as tmp:
                root = Path(tmp)
                folder = root / "issues" / "test"
                folder.mkdir(parents=True)
                early_time = (issue-timedelta(minutes=5)).isoformat()
                late_time = (issue-timedelta(minutes=1)).isoformat()
                base = dict(issue=issue.isoformat(), target=target.isoformat(), recorded_at=early_time,
                            attempts={"coast": []}, probabilities=original_probs)
                body = json.dumps(base).encode()
                (folder / "issue.json").write_bytes(body)
                later = dict(issue=base["issue"], target=base["target"], recorded_at=late_time,
                             original_sha256=sha256(body).hexdigest(), receipts={},
                             conditional_probabilities={"local": .02})
                (folder / "availability.json").write_text(json.dumps(later))
                with patch.object(live, "DEST", folder.parent), patch.object(live, "HERE", root), \
                     patch.object(live, "known_evidence", return_value={target: (.1, available)}):
                    live.report()
                item, = json.loads((root/"joint-live.json").read_text())
                self.assertEqual(item["recorded_at"], early_time)
                self.assertEqual(item["availability_snapshot"]["recorded_at"], late_time)
                score = item["availability_snapshot"]["verified"]
                self.assertAlmostEqual(score["brier"]["local"], (.02-1)**2)
                self.assertEqual(score["mm"], .1)
                self.assertEqual(score["receipt"], available)
                if original_probs:
                    self.assertAlmostEqual(item["verified"]["brier"]["local"], (.01-1)**2)
                    self.assertEqual(item["verified"]["receipt"], score["receipt"])
                else:
                    self.assertNotIn("verified", item)

    def test_cutoff_excludes_later_weather(self):
        issue=datetime(2026,12,8,4,5,tzinfo=timezone.utc)
        rec=[dict(orig_winter_date=t,sid="299",Rain_1_min=mm) for t,mm in
             (("2026-12-08T05:30:00+02:00",0),("2026-12-08T05:31:00+02:00",1))]
        values,_=live.window(issue,"coast",json.dumps(dict(data=dict(records=rec))).encode(),issue-timedelta(minutes=3))
        self.assertEqual(np.sum(np.isfinite(values)),1)
        self.assertEqual(values[0],0)

if __name__=="__main__":unittest.main()
