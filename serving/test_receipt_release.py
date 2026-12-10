import tempfile
import unittest
from pathlib import Path

from receipt_release import operate


HERE = Path(__file__).resolve().parent


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        self.workspace = tempfile.TemporaryDirectory()
        self.addCleanup(self.workspace.cleanup)
        self.state = Path(self.workspace.name)
        self.original = ("# kept\nMAILTO=\"\"\n" + (HERE/"mobile.cron").read_text() +
                         (HERE/"coast-client.cron").read_text() + (HERE/"receipt-shadow.cron").read_text())
        self.table = self.original
        self.writes = 0

    def write(self, value):
        self.table = value
        self.writes += 1

    def do(self, action, product, read=None):
        return operate(action, product, self.state, read or (lambda: self.table), self.write)

    def test_each_product_switches_and_rolls_back_idempotently(self):
        for name in ("web", "grid", "coast"):
            self.assertEqual(self.do("status", name)["state"], "incumbent")
            self.assertTrue(self.do("switch", name)["changed"])
            self.assertFalse(self.do("switch", name)["changed"])
            self.assertEqual(self.do("status", name)["state"], "receipt")
            changed = [(a,b) for a,b in zip(self.original.splitlines(),self.table.splitlines()) if a != b]
            self.assertEqual(len(changed), 1)
            before, after = changed[0]
            self.assertEqual(before.split(".lock")[0], after.split(".lock")[0])
            self.assertNotIn("receipt-shadow", after)
            if name != "web":
                self.assertIn("--source-cache /data/sources", after)
            self.assertTrue(self.do("rollback", name)["changed"])
            self.assertFalse(self.do("rollback", name)["changed"])
            self.assertEqual(self.table, self.original)

    def test_rereads_an_unrelated_edit_and_preserves_it_at_rollback(self):
        n = [0]
        def read():
            n[0] += 1
            if n[0] == 2:
                self.table += "# concurrent edit\n"
            return self.table
        self.do("switch", "web", read)
        self.assertEqual(self.writes, 1)
        self.do("rollback", "web")
        self.assertEqual(self.table, self.original + "# concurrent edit\n")

    def test_duplicate_writer_and_independent_target_edit_fail_closed(self):
        self.table += "* * * * * unrelated --output /data/grid.json 2>&1\n"
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.do("switch", "grid")
        self.table = self.original
        self.do("switch", "coast")
        self.table = self.table.replace(" --source-cache /data/sources ", " --source-cache /data/alternate ")
        with self.assertRaisesRegex(ValueError, "independently"):
            self.do("rollback", "coast")
        self.assertEqual(self.writes, 1)

    def test_unsettled_unrelated_edits_never_write(self):
        def read():
            self.table += "# unrelated edit\n"
            return self.table
        with self.assertRaisesRegex(RuntimeError, "Concurrent"):
            self.do("switch", "web", read)
        self.assertEqual(self.writes, 0)


if __name__ == "__main__":
    unittest.main()
