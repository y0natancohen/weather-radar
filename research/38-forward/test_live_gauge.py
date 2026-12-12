from datetime import UTC, datetime
import json
import unittest

import live_gauge as gauge


class TestGauge(unittest.TestCase):
    def test_publication_range_and_dst(self):
        time = datetime(2026, 6, 3, 6, 15, tzinfo=UTC)
        minute = int(time.timestamp()) // 60
        sample = dict(sid="299", orig_winter_date="2026-06-03T08:15:00+03:00", Rain_1_min=.1)
        def packet(rows):
            return json.dumps({"data":{"records":rows}}).encode()
        self.assertEqual(gauge._observations(packet([sample]), minute, minute, time), {minute: .1})
        self.assertEqual(gauge._observations(packet([dict(sample, Rain_1_min="-")]), minute, minute, time), {})
        with self.assertRaises(ValueError):
            gauge._observations(packet([sample, dict(sample, Rain_1_min=0)]), minute, minute, time)
        with self.assertRaises(ValueError):
            gauge._observations(packet([sample]), minute - 1, minute - 1, time)
        with self.assertRaises(ValueError):
            gauge._observations(packet([sample]), minute, minute, time.replace(hour=5))

    def test_precise_target_with_centered_context(self):
        values = dict.fromkeys(range(5), 0.)
        for mm, label in ((0., 0), (.1, 1), (.2, 2), (.3, 3), (.6, 3), (.7, 4)):
            self.assertEqual(gauge.label(values | {2: mm}, 2), label)
        self.assertEqual(gauge.label(values | {2:.1, 4:.1}, 2), 2)
        self.assertEqual(gauge.label(values | {3:.8}, 2), 0)
        del values[4]
        self.assertIsNone(gauge.label(values, 2))

    def test_delayed_gauge_hour(self):
        hour = dict.fromkeys(range(1,61), 0.)
        self.assertEqual(gauge.features(hour, 80), [0., 0., 61, 0.])
        hour.update({1:.2,46:.1,60:.1,61:.8})
        a,b,age,missing = gauge.features(hour, 80)
        self.assertAlmostEqual(a, .2)
        self.assertAlmostEqual(b, .4)
        self.assertEqual((age, missing), (0, 0.))
        del hour[24]
        self.assertEqual(gauge.features(hour, 80), [0., 0., 0., 1.])


if __name__ == "__main__":
    unittest.main()
