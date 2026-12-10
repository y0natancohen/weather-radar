import unittest
from unittest.mock import patch

import numpy as np

import crosslead


class TrajectoryTests(unittest.TestCase):
    def test_only_physical_scan_changes_prediction(self):
        h = 30
        t = np.array([140, 145, 150, 155])
        x = np.zeros((4, 7))
        x[:3, 0] = .2
        panel = {100: np.array([1., 1., 1., .2, .7]),
                 105: np.array([0., np.nan, 0., .2, 1.]),
                 115: np.array([1., 1., 1., 0., 1.]),
                 140: np.ones(5)}
        with patch.object(crosslead, 'radar_panel', return_value=panel):
            base, change = crosslead.templates(h, t, x)
            self.assertEqual(crosslead.coverage(h, t, x), dict(rows=4, complete=2, active=3, active_complete=1))
            self.assertTrue(change[0].any())
            np.testing.assert_array_equal(change[1:], 0.)
            model = {'shared': [1, 0, 0, 0], 'specialized': {'30': [0, 0, 0, 0]}}
            pred = crosslead.predict(model, h, t, x)
            np.testing.assert_array_equal(pred['trajectory_specialized'], base)
            np.testing.assert_allclose(pred['trajectory_shared'].sum(1), 1.)
            np.testing.assert_array_equal(pred['trajectory_shared'][1:], base[1:])
            x[0, 0] = .8
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                crosslead.templates(h, t, x)


if __name__ == '__main__':
    unittest.main()
