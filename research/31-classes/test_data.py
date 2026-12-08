import unittest
from data import classify


class GaugeLabels(unittest.TestCase):
    def test_target_zero_even_during_surrounding_rain(self):
        minutes = [0.2] * 15
        minutes[7] = 0
        self.assertEqual(classify(minutes), (0, [0, 1]))

    def test_low_end_ambiguity(self):
        minutes = [0.] * 15
        minutes[7] = 0.1
        self.assertEqual(classify(minutes), (1, [1, 2]))
        minutes[0] = 0.1
        self.assertEqual(classify(minutes), (2, [1, 2]))
        minutes[5] = 0.1
        self.assertEqual(classify(minutes), (2, [2]))

    def test_measured_boundaries(self):
        for total, label in [(0.2, 2), (0.3, 3), (0.6, 3), (0.7, 4)]:
            minutes = [0.] * 15
            minutes[7] = total
            self.assertEqual(classify(minutes), (label, [label]))

    def test_invalid_windows(self):
        for values in ([0.] * 14, [0.01] * 15, [-0.1] * 15):
            with self.assertRaises(ValueError):
                classify(values)


if __name__ == "__main__":
    unittest.main()
