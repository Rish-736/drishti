"""Small, synthetic checks. No device or recorded logs required."""
import unittest
import numpy as np
from tools.bench_report import scatter, timing


class BenchReportTests(unittest.TestCase):
    def test_fix_filter_and_units(self):
        rows = np.array([[1, 1, 0, 0], [2, 3, 0, -.001], [3, 3, 0, .001]])
        stats = scatter(rows)
        self.assertEqual(stats['usable'], 2)
        self.assertAlmostEqual(stats['median_radius_m'], 111.32)

    def test_no_3d_fix(self):
        self.assertEqual(scatter(np.array([[0, 2, 0, 0]])), {'usable': 0})

    def test_gaps(self):
        self.assertEqual(timing(np.array([0., .1, .2, .6]))['intervals_over_twice_median'], 1)

    def test_reboot(self):
        with self.assertRaises(ValueError):
            timing(np.array([6., 7., 0.]))

    def test_ten_hz(self):
        self.assertAlmostEqual(timing(np.arange(6000)/10)['mean_hz'], 10)


if __name__ == '__main__':
    unittest.main()
