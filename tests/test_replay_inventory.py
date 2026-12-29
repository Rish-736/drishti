import unittest

from tools.log_inventory import classify, sample
from tools.offline_replay import Fix, experiment, step_gate, variant


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.control = tuple(Fix(i / 5, 0.0, 0.0) for i in range(400))

    def test_paired_step(self):
        report = experiment(self.control, 30)
        self.assertEqual(report["control"]["outcome"], "quiet")
        self.assertEqual(report["step"]["first_alert_s"], 30)
        self.assertEqual(report["ramp"]["outcome"], "missed")
        self.assertTrue(all(f.north == 0 for f in self.control))

    def test_replay_preserves_clock(self):
        fixes = tuple(Fix(i / 5, i / 5, 0) for i in range(400))
        changed = tuple(variant(fixes, "replay", 30))
        self.assertEqual(changed[:150], fixes[:150])
        self.assertEqual(changed[150], Fix(30, 5, 0))

    def test_gap_and_missing_history(self):
        self.assertEqual(list(step_gate([Fix(0, 0, 0), Fix(4, 55, 0)])), [None, None])
        self.assertIn("unavailable", experiment(self.control, 10)["replay"])

    def test_incomplete_screen(self):
        self.assertEqual(classify([sample([])]), "inconclusive")

    def test_shortlist_requires_coincident_evidence(self):
        window = dict(sample([]), powered=True, throttle=.35)
        self.assertEqual(classify([window]*3), "power or arming only")
        self.assertEqual(classify([dict(window, elevated=True)]*2), "flight candidate")
