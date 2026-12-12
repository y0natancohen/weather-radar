import unittest

import numpy as np

import dataset


class HorizonDataTest(unittest.TestCase):
    def test_delayed_gauge_clock(self):
        mm = np.zeros(120)
        mm[60] = .1
        mm[74] = .2
        mm[80] = 10.
        np.testing.assert_allclose(dataset.gauge_features(mm, 0, 95), (.2, .3, 1, 0))
        mm[17] = np.nan
        self.assertEqual(dataset.gauge_features(mm, 0, 95), (0., 0., 0., 1.))

    def test_archive_alignment(self):
        batch = dataset.load()
        prior = dataset.study.load()
        for split, leads in batch.items():
            for old, new in zip(prior[split], leads[15], strict=True):
                np.testing.assert_array_equal(new, old)
            times, _, _, _, x15 = leads[15]
            for lead in (30, 60):
                target, labels, _, weights, features = leads[lead]
                match, idx15, idx_other = np.intersect1d(times-15, target-lead, return_indices=True)
                self.assertGreater(len(match), 0)
                np.testing.assert_array_equal(x15[idx15, 3:], features[idx_other, 3:])
                expected = [1 if y else 64*dataset.study.dry_control(t) for y, t in zip(labels, target, strict=True)]
                np.testing.assert_array_equal(weights, expected)


if __name__ == "__main__":
    unittest.main()
