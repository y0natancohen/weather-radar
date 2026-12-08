import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import collector
import live_inputs


class ProspectiveStorage(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = collector.connect(Path(temp.name)/"test.sqlite3")
        self.addCleanup(self.db.close)
        self.slot = 30000000
        p = [0.80,0.05,0.05,0.08,0.02]
        row = dict(active=True,champion=p,challenger=p,features=[0.]*7)
        self.result = dict(sites=dict(home=row,coast=row),radar=[],lock_sha256="fixture")

    def issue(self):
        with patch.object(live_inputs,"predict",return_value=self.result), patch.object(
                collector.time,"time",return_value=self.slot*60+7):
            collector.record(self.db,self.slot)

    def test_replay_is_idempotent_and_immutable(self):
        self.issue()
        self.issue()
        self.assertEqual(self.db.execute("select count(*) from forecasts").fetchone()[0],2)
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("delete from forecasts")

    def test_deadline_applies_after_inference(self):
        with patch.object(live_inputs,"predict",return_value=self.result), patch.object(
                collector.time,"time",side_effect=[self.slot*60+5,self.slot*60+60]):
            with self.assertRaises(TimeoutError):
                collector.record(self.db,self.slot)
        self.assertEqual(self.db.execute("select count(*) from forecasts").fetchone()[0],0)

    def test_partial_pair_rolls_back(self):
        del self.result["sites"]["coast"]
        with self.assertRaises(ValueError):
            self.issue()
        self.assertEqual(self.db.execute("select count(*) from forecasts").fetchone()[0],0)

    def test_late_label_never_rewrites_issued_forecast(self):
        self.issue()
        old = self.db.execute("select * from forecasts").fetchall()
        t = self.slot+15
        values = {t-2:0.,t-1:0.,t:0.1,t+1:0.2}
        with patch.object(collector.live_gauge,"fetch",side_effect=[(values,{}),({t+2:0.}, {})]):
            collector.fetch_range(self.db,t-2,t+2)
            collector.match(self.db,t+3)
            self.assertEqual(self.db.execute("select count(*) from outcomes").fetchone()[0],0)
            collector.fetch_range(self.db,t+2,t+2)
        with patch.object(collector.time,"time",return_value=(t+60)*60):
            collector.match(self.db,t+60)
            collector.match(self.db,t+60)
        label, evidence = self.db.execute("select label,evidence from outcomes").fetchone()
        self.assertEqual(label,3)
        self.assertEqual(len(json.loads(evidence)["mm"]),5)
        self.assertEqual(old,self.db.execute("select * from forecasts").fetchall())


if __name__=="__main__":
    unittest.main()
