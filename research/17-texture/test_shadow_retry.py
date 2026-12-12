"""Exercise prospective collection with simulated publication times."""
from contextlib import ExitStack
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"16-forward"))
import shadow


class Clock:
    def __init__(self):
        self.time = datetime(2026,12,8,0,13,tzinfo=UTC)
        self.sleeps = []

    def now(self):
        return self.time

    def sleep(self,seconds):
        self.sleeps.append(seconds)
        self.time += timedelta(seconds=seconds)


class CollectionTests(unittest.TestCase):
    def run_responses(self, responses, available=90, key="scan"):
        clock = Clock()
        issue = clock.now()+timedelta(seconds=available)
        replies = iter(responses)
        def fetch(url,path,timeout):
            self.assertGreater(timeout,0)
            self.assertLessEqual((clock.now()+timedelta(seconds=timeout)),issue)
            code,exit_code = next(replies)
            stamp=clock.now().isoformat()
            return dict(http=code,exit_code=exit_code,ok=code=="200",request=stamp,receipt=stamp)
        history=shadow.collect([(key,"url",Path("unused"))],issue,clock=clock.now,sleep=clock.sleep,fetch=fetch)
        return history[key],clock

    def test_recovers_and_logs_each_attempt(self):
        events,clock=self.run_responses([("404",0),("000",28),("503",0),("200",0)])
        self.assertEqual([e["http"] for e in events],["404","000","503","200"])
        self.assertEqual(len(clock.sleeps),3)
        self.assertTrue(all(delay>=10 for delay in clock.sleeps))
        self.assertEqual(len({e["request"] for e in events}),4)

    def test_retry_count_bounded(self):
        events,_=self.run_responses([("404",0)]*4)
        self.assertEqual(len(events),4)

    def test_near_or_past_deadline(self):
        events,clock=self.run_responses([("404",0)],available=4)
        self.assertEqual(len(events),1)
        self.assertEqual(clock.sleeps,[])
        events,_=self.run_responses([],available=0)
        self.assertEqual(events,[])

    def test_permanent_errors_and_gauge_are_not_retried(self):
        for key,error in [("scan",("403",0)),("scan",("000",60)),("gauge",("404",0))]:
            with self.subTest(key=key,error=error):
                events,clock=self.run_responses([error],key=key)
                self.assertEqual(len(events),1)
                self.assertEqual(clock.sleeps,[])

    def test_computation_crossing_deadline_publishes_no_probabilities(self):
        issue=datetime(2026,12,8,0,15,tzinfo=UTC)
        before=issue-timedelta(seconds=1)
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            folder=Path(tmp)
            dest=folder/"result.json"
            stack.enter_context(patch.object(shadow,"datetime")).now.side_effect=[before,before,issue]
            stack.enter_context(patch.object(shadow.forecast.winter,"mask"))
            stack.enter_context(patch.object(shadow,"point_predictions",return_value={5:{},15:{}}))
            stack.enter_context(patch.object(shadow,"collect",side_effect=lambda jobs,_:{
                key:[dict(ok=key!="gauge")] for key,_,_ in jobs}))
            shadow.capture(issue,dest,folder)
            record=json.loads(dest.read_text())
            self.assertEqual(record["status"],"computation missed issue deadline")
            self.assertNotIn("predictions",record)
            self.assertEqual(record["recorded_at"],issue.isoformat())

    def test_existing_record_is_immutable(self):
        with TemporaryDirectory() as tmp, patch.object(shadow,"HERE",Path(tmp)), patch.object(shadow,"datetime") as dt:
            dt.now.return_value=datetime(2026,12,8,0,13,tzinfo=UTC)
            dest=Path(tmp)/"shadow/20261208T0015Z.json"
            dest.parent.mkdir()
            dest.write_text('{"existing":true}')
            with patch.object(shadow,"capture") as capture:
                shadow.run()
                capture.assert_not_called()
            self.assertEqual(dest.read_text(),'{"existing":true}')


if __name__=="__main__":
    unittest.main()
