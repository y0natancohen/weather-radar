import json
import sqlite3
import unittest

import score


class ForwardScoreTest(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
          CREATE TABLE gauge(minute INTEGER PRIMARY KEY, mm REAL);
          CREATE TABLE outcomes(target INTEGER PRIMARY KEY, label INTEGER, matched REAL);
          CREATE TABLE forecasts(slot INTEGER, site TEXT, target INTEGER, issued REAL,
                                 active INTEGER, champion TEXT, challenger TEXT);
        """)
        self.t = score.START
        self.db.executemany("INSERT INTO gauge VALUES (?,?)", ((t,0) for t in range(self.t-360,self.t+91)))

    def insert(self, slot, wet, active=True, site="coast"):
        target = slot + 15
        self.db.execute("UPDATE gauge SET mm=? WHERE minute=?", (.1 if wet else 0,target))
        if self.db.execute("SELECT 1 FROM outcomes WHERE target=?", (target,)).fetchone() is None:
            self.db.execute("INSERT INTO outcomes VALUES(?,?,?)", (target,int(wet), (target+5)*60))
        self.db.execute("INSERT INTO forecasts VALUES(?,?,?,?,?,?,?)",
                        (slot,site,target,slot*60+5,int(active),json.dumps([1.,0.,0.,0.,0.]),json.dumps([0.,1.,0.,0.,0.])))

    def test_forward_score_and_warmup(self):
        self.insert(self.t-5,False)
        self.insert(self.t,True)
        self.insert(self.t,True,site="home")
        self.insert(self.t+5,True,active=False)
        hidden = score.report(self.db,(self.t+60)*60)
        self.assertNotIn("scores", hidden["sites"]["coast"])
        seen = score.report(self.db,(self.t+60)*60,True)["sites"]
        self.assertEqual(seen["coast"]["warmup_logged"], 1)
        self.assertEqual(seen["coast"]["scores"]["active_rps"], {"champion":.25,"challenger":0.})
        self.assertEqual(seen["coast"]["scores"]["quiet_wet_count"],1)
        self.assertEqual(seen["home"]["scores"]["count"],1)
        self.assertEqual(seen["coast"]["scheduled"],13)

    def test_episode_crossing_boundary_excludes_spanning_wet_times(self):
        self.insert(self.t,True)
        self.db.execute("UPDATE gauge SET mm=1 WHERE minute=?",(self.t-5,))
        self.db.executemany("INSERT INTO gauge VALUES(?,0)", ((i,) for i in range(self.t+91,self.t+386)))
        self.insert(self.t+365,True)
        seen = score.report(self.db,(self.t+385)*60,True)
        self.assertTrue(seen["boundary_resolved"])
        self.assertEqual(seen["sites"]["coast"]["boundary_excluded"],1)
        self.assertEqual(seen["sites"]["coast"]["scores"]["wet_count"],1)

    def test_unresolved_boundary_withholds_uncertain_early_times(self):
        self.db.execute("DELETE FROM gauge WHERE minute=?",(self.t-5,))
        self.insert(self.t,True)
        seen = score.report(self.db,(self.t+60)*60,True)
        self.assertFalse(seen["boundary_resolved"])
        self.assertEqual(seen["sites"]["coast"]["scores"]["count"],0)

    def test_false_alarm_audit_requires_every_gauge_minute(self):
        gauge = {m:0 for m in range(self.t,self.t+1440)}
        self.assertEqual(len(score.dry_calendar_days(gauge)),1)
        del gauge[self.t+50]
        self.assertEqual(score.dry_calendar_days(gauge),set())

    def test_confirmed_missed_wet_targets_count_even_if_radar_unavailable(self):
        self.db.execute("UPDATE gauge SET mm=.1 WHERE minute=?",(self.t+15,))
        seen = score.report(self.db,(self.t+60)*60,True)["sites"]["home"]
        self.assertEqual(seen["verified_wet_grid_targets"],1)
        self.assertEqual(seen["verified_wet_grid_without_forecast"],1)

    def test_old_dry_label_with_wet_neighbor_is_rescored(self):
        self.insert(self.t,False)
        self.db.execute("UPDATE gauge SET mm=.1 WHERE minute=?",(self.t+13,))
        def result():
            return score.report(self.db,(self.t+60)*60,True)["sites"]["coast"]
        self.assertEqual(result()["scores"]["wet_count"],1)
        self.db.execute("DELETE FROM gauge WHERE minute=?",(self.t+17,))
        self.assertEqual(result()["matched"],0)

    def test_late_issue_is_rejected(self):
        self.insert(self.t,True)
        self.db.execute("UPDATE forecasts SET issued=target*60")
        with self.assertRaisesRegex(ValueError,"prospective clock"):
            score.report(self.db,(self.t+60)*60,True)


if __name__=="__main__":
    unittest.main()
