from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch

import ledger

SLOT = 1800000000


def forecast():
    return {
        "models":{"reference":"v1","candidate":"v2"},
        "receipts":{"archive":"fixture"},
        "leads":{str(h):{"reference":[1.,0.,0.,0.,0.],"candidate":[0.,1.,0.,0.,0.],"active":h!=30}
                 for h in ledger.LEADS},
        "echo60":{"repeat_last_echo":{k:False for k in ledger.GRID},
                  "full_advection":{k:True for k in ledger.GRID}}
    }


class LedgerTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/"ledger.sqlite3"
        self.db = ledger.connect(self.path)
        self.addCleanup(self.db.close)

    def record(self, slot=SLOT, payload=None):
        return ledger.record(self.db, slot, forecast() if payload is None else payload, slot+20)

    def test_deadline_atomicity_idempotency_and_immutability(self):
        p = forecast()
        for now in (SLOT-1, SLOT+60):
            with self.assertRaises(TimeoutError):
                ledger.record(self.db,SLOT,p,now)
        for invalid in ([1.,1.,0.,0.,0.],[float("nan"),0.,0.,0.,1.],[1,0]):
            bad = deepcopy(p)
            bad["leads"]["60"]["candidate"] = invalid
            with self.assertRaises(ValueError):
                self.record(payload=bad)
        self.assertFalse(ledger.issued(self.db,SLOT))
        with patch("ledger.time.time",return_value=SLOT+5):
            self.assertTrue(ledger.record(self.db,SLOT,p))
        second = ledger.connect(self.path)
        self.addCleanup(second.close)
        self.assertFalse(ledger.record(second,SLOT,p,SLOT+100))
        with self.assertRaises(sqlite3.IntegrityError):
            second.execute("UPDATE peak_issue SET has_echo=0")
        with self.assertRaises(sqlite3.IntegrityError):
            second.execute("DELETE FROM peak_issue")
        with self.assertRaises(sqlite3.IntegrityError):
            second.execute("INSERT OR REPLACE INTO peak_issue SELECT * FROM peak_issue")
        self.assertEqual(ledger.summary(second)["issues"],1)

    def test_concurrent_publishers_keep_exactly_one_pair(self):
        barrier = Barrier(2)
        def publish(candidate_id):
            db = ledger.connect(self.path)
            try:
                payload = forecast()
                payload["models"]["candidate"] = candidate_id
                barrier.wait(timeout=5)
                return ledger.record(db,SLOT,payload,SLOT+1)
            finally:
                db.close()
        with ThreadPoolExecutor(max_workers=2) as pool:
            writes=list(pool.map(publish, ["first","second"]))
        self.assertEqual(sorted(writes),[False, True])
        report=ledger.summary(self.db)
        self.assertEqual((report["issues"],len(report["comparisons"])),(1,1))
        self.assertTrue(all(row["issued"]==1 for row in report["comparisons"][0]["leads"].values()))

    def test_multi_issue_join_and_rps(self):
        self.record()
        self.record(SLOT+900)
        target = SLOT+1800
        self.assertEqual(ledger.pending(self.db).count(target),1)
        with self.assertRaises(ValueError):
            ledger.settle(self.db,target,1,{"source":"g"},target+359)
        with self.assertRaises(ValueError):
            ledger.settle(self.db,target+300,1,{"source":"g"},target+10000)
        self.assertTrue(ledger.settle(self.db,target,1,{"first_minute":target//60-4,"mm":[0,0,0,.1,0,0,0,0,0,0]},target+360))
        self.assertFalse(ledger.settle(self.db,target,1,{"source":"g2"},target+900))
        with self.assertRaisesRegex(ValueError,"conflicts"):
            ledger.settle(self.db,target,0,{"source":"g2"},target+900)
        seen = ledger.summary(self.db)
        self.assertNotIn(target,ledger.pending(self.db))
        self.assertEqual((seen["issues"],seen["settled_targets"],seen["pending_targets"]),(2,1,4))
        lead = seen["comparisons"][0]["leads"]
        self.assertEqual(lead["15"]["active_rps"],{"reference":.25,"candidate":0.})
        self.assertEqual((lead["30"]["matched"],lead["30"]["active"]),(1,0))
        self.assertIsNone(lead["30"]["active_rps"]["candidate"])
        self.assertIsNone(lead["15"]["paired_day_delta_ci95"])
        early = ledger.summary(self.db,end=SLOT+900)
        late = ledger.summary(self.db,start=SLOT+900)
        self.assertEqual(early["comparisons"][0]["leads"]["30"]["matched"],1)
        self.assertEqual(late["comparisons"][0]["leads"]["30"]["matched"],0)
        self.assertEqual(late["comparisons"][0]["leads"]["15"]["matched"],1)

    def test_historical_peak_outside_five_minutes_is_dry(self):
        self.record()
        target = SLOT+900
        receipt = {"first_minute":target//60-4, "mm":[.8,0,0,0,0,0,0,0,0,0]}
        ledger.settle(self.db,target,4,receipt,target+360)
        report = ledger.summary(self.db)
        self.assertEqual(report["target_id"], "rain_sum_m2_p2_v1")
        self.assertEqual(report["comparisons"][0]["leads"]["15"]["active_rps"]["reference"],0)

    def test_echo_validation_and_scoring(self):
        bad = forecast()
        del bad["echo60"]["full_advection"]["grid_0_0"]
        with self.assertRaises(ValueError):
            self.record(payload=bad)
        self.record()
        without = forecast()
        del without["echo60"]
        self.record(SLOT+300,without)
        target = SLOT+3600
        self.assertEqual(ledger.pending_echo(self.db),[target])
        actual = {k:k=="grid_0_0" for k in ledger.GRID}
        with self.assertRaises(ValueError):
            ledger.settle_echo(self.db,target,actual,{"radar":"scan"},target-1)
        self.assertTrue(ledger.settle_echo(self.db,target,actual,{"radar":"scan"},target+1))
        self.assertFalse(ledger.settle_echo(self.db,target,actual,{"radar":"scan2"},target+1))
        with self.assertRaisesRegex(ValueError,"conflicts"):
            ledger.settle_echo(self.db,target,{k:True for k in actual},{"radar":"scan2"},target+30)
        self.assertEqual(ledger.pending_echo(self.db),[])
        eco = ledger.summary(self.db)["echo60"]
        self.assertEqual(eco["total"]["full_advection"]["csi"],1/9)
        self.assertEqual(eco["total"]["repeat_last_echo"]["csi"],0.)
        self.assertEqual(ledger.summary(self.db,start=SLOT+300)["echo60"]["matched"],0)
        self.assertEqual(eco["by_cell"]["grid_0_0"]["full_advection"]["hits"],1)

    def test_motion_records_use_only_their_own_pairs(self):
        regular = forecast()
        self.record(payload=regular)
        motion = forecast()
        motion["motion60"] = {"speed_mix":{"probabilities":[0.,0.,1.,0.,0.],
                                           "echo":{k:k=="grid_0_0" for k in ledger.GRID}}}
        broken = deepcopy(motion)
        del broken["motion60"]["speed_mix"]["echo"]["grid_0_0"]
        with self.assertRaises(ValueError):
            self.record(SLOT+300,broken)
        self.record(SLOT+300,motion)
        for slot in (SLOT,SLOT+300):
            target=slot+3600
            ledger.settle(self.db,target,2,{"first_minute":target//60-2,"mm":[0,0,.2,0,0]},target+360)
            ledger.settle_echo(self.db,target,motion["motion60"]["speed_mix"]["echo"],{"r":"s"},target+100)
        result = ledger.summary(self.db)
        panel = result["comparisons"][0]
        self.assertEqual(panel["leads"]["60"]["matched"],2)
        m = panel["motion60"]["speed_mix"]
        self.assertEqual(m["matched"],1)
        self.assertEqual(m["active_rps"],{"reference":.5,"candidate":0.})
        echo = result["echo60"]["motion60"]["speed_mix"]
        self.assertEqual(echo["matched"],1)
        self.assertEqual(echo["total"]["speed_mix"]["csi"],1.)
        self.assertEqual(echo["total"]["repeat_last_echo"]["misses"],1)

    def test_daily_uncertainty_preserves_pairs(self):
        for day in range(3):
            slot = SLOT+day*86400
            self.record(slot)
            ledger.settle(self.db,slot+900,1,{"first_minute":slot//60+13,"mm":[.1,0,0,0,0]},slot+1800)
        lead = ledger.summary(self.db)["comparisons"][0]["leads"]["15"]
        self.assertEqual(lead["delta_rps"],-.25)
        self.assertEqual(lead["paired_day_delta_ci95"],[-.25,-.25])
