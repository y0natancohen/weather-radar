import base64
import hashlib
import unittest

import receipts


class ReceiptTest(unittest.TestCase):
    def test_start_after_earliest_verified_lead(self):
        self.assertEqual(receipts.LAST, 1797490500)
        self.assertEqual(receipts.last_verified(15), 1797491700)
        self.assertEqual(receipts.last_verified(30), 1797491700)
        self.assertEqual(receipts.last_verified(60), receipts.LAST)

    def test_four_scans_as_of_issue(self):
        t = receipts.LAST + 300
        raw = [bytes([k]) for k in range(4)]
        digests = [hashlib.sha256(body).hexdigest() for body in raw]
        images = {k: base64.b64encode(v) for k, v in zip(digests, raw, strict=True)}
        rows = [
            (t - age * 60, t, key)
            for age, key in zip((25, 20, 15, 10), digests, strict=True)
        ]
        data = {"until": t, "images": images, "radar": rows}
        self.assertEqual(list(receipts.jobs(data)), [(t, raw)])
        self.assertEqual(list(receipts.jobs(dict(data, until=t - 1))), [])
        for i in range(4):
            without = rows[:i] + rows[i + 1 :]
            self.assertEqual(list(receipts.jobs(dict(data, radar=without))), [])
            late = (rows[i][0], t + 1, digests[i])
            self.assertEqual(
                list(receipts.jobs(dict(data, radar=[*without, late]))), []
            )
        with self.assertRaisesRegex(ValueError, "Duplicate radar"):
            list(receipts.jobs(dict(data, radar=[*rows, rows[0]])))
        images[digests[0]] = images[digests[1]]
        with self.assertRaisesRegex(ValueError, "Invalid archived scan"):
            list(receipts.jobs(data))
