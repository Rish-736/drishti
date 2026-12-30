import unittest
from pathlib import Path
from unittest.mock import patch
from tools import fresh_flight as f


class FreshReportTests(unittest.TestCase):
    def run_report(self, windows):
        seg = dict(verdict="flight", arm_s=130, disarm_s=150)
        with patch.object(f, "inspect", return_value=dict(firmware="test", segments=[seg])), patch.object(f.v, "choose_receiver", return_value=1), patch.object(f, "analyze", return_value=windows):
            return f.evaluate_log(Path("sample.BIN"))["segments"][0]

    def test_exact_threshold_and_abstentions(self):
        row = self.run_report([{"clean_m_s": f.LIMIT, "ramp_m_s": 0.1}, {"unavailable": "gap"}])
        self.assertEqual((row["scored"], row["clean_alerts"], row["ramp_alerts"]), (1, 1, 0))

    def test_no_windows(self):
        self.assertIn("unavailable", self.run_report([]))
