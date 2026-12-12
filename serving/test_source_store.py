import tempfile
import unittest
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from source_store import SourceStore, Record


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = SourceStore(Path(tmp.name))

    def test_revisions_are_causal_and_idempotent(self):
        for receipt, value, changes in [(60, 0, 1), (65, 0, 0), (69, .1, 1), (70, 0, 1)]:
            self.assertEqual(self.store.put("gauge", [Record("a", 50, value)], received=receipt), changes)
        self.assertEqual([self.store.rows("gauge", 50, 50, t) for t in [59,60,69,70]],
                         [[], [Record("a",50,0)], [Record("a",50,.1)], [Record("a",50,0)]])

    def test_batch_rollback(self):
        with self.assertRaises(ValueError):
            self.store.put("gauge",[Record("a",0,1), Record("a",0,2)])
        self.assertEqual(self.store.rows("gauge",0,2,5), [])

    def test_atomic_tile_and_repair(self):
        digest=self.store.tile("radar","ims",0,b"tile",received=20)
        with self.assertRaises(FileNotFoundError):
            self.store.radar_tiles([0],19)
        path=self.store.tile_path(digest)
        path.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            self.store.radar_tiles([0],20)
        self.store.tile("radar","ims",0,b"tile",received=30)
        self.assertEqual(self.store.radar_tiles([0],20),[(path,digest)])

    def test_racing_issuers(self):
        with ThreadPoolExecutor(4) as pool:
            replies=list(pool.map(lambda n:self.store.save_issue("coast",0,dict(n=n)),range(10)))
        self.assertTrue(all(r == self.store.get_issue("coast",0) for r in replies))

    def test_slow_commit_cannot_appear_in_past_issue(self):
        from contextlib import closing
        from threading import Event
        from unittest.mock import patch
        store = self.store
        connected = store.connect
        inserting, finish = Event(), Event()
        clock = [100]
        def delayed_insert():
            inserting.set()
            self.assertTrue(finish.wait(5))
            return 0
        def connect():
            db = connected()
            db.create_function("delay_insert", 0, delayed_insert)
            return db
        with closing(connect()) as db:
            db.execute("CREATE TRIGGER slow BEFORE INSERT ON revision BEGIN SELECT delay_insert(); END")
        with patch.object(store, "connect", connect), patch("source_store.time.time", side_effect=lambda:clock[0]):
            with ThreadPoolExecutor(2) as pool:
                batch = pool.submit(store.put, "gauge", [Record("a",90,1)])
                self.assertTrue(inserting.wait(5))
                clock[0] = 101
                old_issue = pool.submit(store.rows, "gauge", 90, 90, 101)
                clock[0] = 101.2
                finish.set()
                self.assertEqual(batch.result(), 1)
                self.assertEqual(old_issue.result(), [])
            self.assertEqual(store.rows("gauge",90,90,101), [])
            self.assertEqual(store.rows("gauge",90,90,102), [Record("a",90,1)])
