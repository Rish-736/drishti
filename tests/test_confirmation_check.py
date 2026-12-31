import unittest
from tools.confirmation_check import first_warning, summarize


class ConfirmationTests(unittest.TestCase):
    def test_equality_counts_and_gap_breaks_streak(self):
        self.assertIsNone(first_warning([.3038, .1, .4], 2))
        self.assertEqual(first_warning([.1, .3038, .4], 2), 6)

    def test_incomplete_episodes_and_spacing(self):
        rows = [dict(clean_m_s=.1, ramp_m_s=.5) for _ in range(8)]
        rows[1]['clean_m_s'] = .5
        rows[6] = {'unavailable': 'missing fix'}
        result = summarize(rows)
        self.assertEqual(result['episodes'], 1)
        self.assertEqual(result['incomplete'], 1)
        self.assertEqual(result['clean_m_s_single'], 1)
        self.assertEqual(result['clean_m_s_double'], 0)
        self.assertEqual(result['ramp_m_s_confirmed_at_4s'], 1)
