import json
from datetime import UTC,datetime,timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import backup_shadow as backup


class BackupTest(unittest.TestCase):
    def test_receipt_available_only_after_arrival(self):
        time=datetime(2026,12,8,3,tzinfo=UTC)
        rows=[dict(orig_winter_date="2026-12-08T04:40:00+02:00",sid="299",Rain_1_min=.1)]
        with patch.object(backup,"receipts",return_value=[("a",time,"hash",rows)]):
            self.assertEqual(backup.gather(time),({},{}))
            obs,sources=backup.gather(time+timedelta(seconds=1))
        self.assertEqual(list(obs.values()),[(.1,"a")])
        self.assertEqual(sources["a"]["sha256"],"hash")

    def test_receipt_cannot_be_replaced_or_backdated(self):
        with TemporaryDirectory() as folder:
            dest=Path(folder)/"issue.json"
            future=datetime.now(UTC)+timedelta(minutes=5)
            backup.store_once(dest,dict(p=.1),future)
            with self.assertRaises(FileExistsError):
                backup.store_once(dest,dict(p=.9),future)
            self.assertEqual(json.loads(dest.read_text())["p"],.1)
            with self.assertRaisesRegex(ValueError,"Issue time passed"):
                backup.store_once(Path(folder)/"late.json",{},datetime.now(UTC)-timedelta(seconds=1))
            self.assertFalse((Path(folder)/"late.json").exists())

if __name__=="__main__":unittest.main()
