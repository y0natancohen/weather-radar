import sqlite3
import unittest

from service import next_batch


class BatchTest(unittest.TestCase):
    def test_wait_for_complete_gauge_and_rotate_missing_targets(self):
        with sqlite3.connect(":memory:") as db:
            t=300_000
            self.assertEqual(next_batch(db,[t],"gauge",t+359),[])
            self.assertEqual(next_batch(db,[t],"gauge",t+360),[t])
            self.assertEqual(next_batch(db,[t],"gauge",t+361),[])
            targets=[t+300*i for i in range(30)]
            now=t+12*3600
            first=next_batch(db,targets,"gauge",now)
            second=next_batch(db,targets,"gauge",now+5)
            self.assertTrue(first and second)
            self.assertFalse(set(first)&set(second))

    def test_echo_waits_for_ims_publication(self):
        with sqlite3.connect(":memory:") as db:
            self.assertEqual(next_batch(db,[300],"echo",899),[])
            self.assertEqual(next_batch(db,[300],"echo",900),[300])
