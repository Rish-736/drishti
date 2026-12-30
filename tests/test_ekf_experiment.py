import unittest
from types import SimpleNamespace as Row

from tools.ekf_audit import summarize
from tools.score_stationary import stationary_alarm


class ExperimentTests(unittest.TestCase):
    def test_primary_and_boundaries(self):
        def sample(t, c):
            return Row(get_type=lambda: "XKF4", TimeUS=t, C=c, PI=1, SP=.3, SV=.2, TS=1)
        results = summarize([sample(0, 0), sample(0, 1), sample(1000000, 1)], [(0, 1)])
        self.assertEqual(results[0]["samples"], 1)
        self.assertEqual(results[0]["timeout"], 1)

    def test_separate_check_from_failsafe(self):
        errors = [Row(get_type=lambda: "ERR", TimeUS=10, Subsys=k, ECode=v)
                  for k, v in [(16, 2), (16, 0), (17, 1), (17, 0)]]
        row, = summarize(errors, [(0, 1)])
        self.assertEqual((row["check"], row["failsafe"]), (1, 1))

    def test_stationary_only(self):
        fixes = [Row(Status=3, Lat=0, Lng=x/111320, TimeUS=x*1000000)
                 for x in (0, 1, 4)]
        self.assertIsNone(stationary_alarm(fixes[:2]))
        self.assertEqual(stationary_alarm(fixes), 4)
        fixes[1].Status = 1
        self.assertIsNone(stationary_alarm(fixes))
