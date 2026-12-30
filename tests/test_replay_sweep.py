"""Synthetic checks for the cross-flight sweep. No recorded log required.

The sweep's job is to make flights comparable. The ways it could quietly fail
are choosing a dead receiver, placing the event where the replay variant has
no history, or reporting a distance that does not mean what the write-up says
it means.
"""
import math
import unittest

from tools.offline_replay import Fix
from tools.replay_sweep import (MIN_FIX_RATE_HZ, REPLAY_LAG_S, TAIL_MARGIN_S,
                                choose_onset, choose_receiver, displacement_at_onset,
                                displacement_over_lag, travel)


def receiver(records, rate_hz, fix_fraction, fix_3d=None):
    return dict(records=records, rate_hz=rate_hz, fix_fraction=fix_fraction,
                fix_3d=records if fix_3d is None else fix_3d)


def straight(duration=120.0, hz=5.0, speed=1.0):
    """A fix stream heading due north at a constant speed."""
    n = int(duration * hz)
    return tuple(Fix(i / hz, speed * i / hz, 0.0) for i in range(n))


class ReceiverChoiceTests(unittest.TestCase):
    def test_prefers_the_higher_fix_fraction(self):
        gnss = {"0": receiver(100, 5.0, 0.40), "1": receiver(100, 5.0, 1.00)}
        self.assertEqual(choose_receiver({"gnss": gnss}), 1)

    def test_breaks_ties_on_record_count(self):
        gnss = {"0": receiver(50, 5.0, 1.0), "1": receiver(400, 5.0, 1.0)}
        self.assertEqual(choose_receiver({"gnss": gnss}), 1)

    def test_rejects_a_receiver_below_the_rate_floor(self):
        gnss = {"0": receiver(20, MIN_FIX_RATE_HZ / 2, 1.0)}
        self.assertIsNone(choose_receiver({"gnss": gnss}))

    def test_rejects_a_channel_with_no_fixes(self):
        gnss = {"0": receiver(300, 5.0, 0.0, fix_3d=0)}
        self.assertIsNone(choose_receiver({"gnss": gnss}))

    def test_a_dead_instance_does_not_beat_a_working_one(self):
        # Mirrors logs 157 and 159, where GPS.0 is configured but never fixes.
        gnss = {"0": receiver(19, 0.2, 0.0, fix_3d=0), "1": receiver(369, 5.0, 1.0)}
        self.assertEqual(choose_receiver({"gnss": gnss}), 1)

    def test_no_receivers_at_all(self):
        self.assertIsNone(choose_receiver({"gnss": {}}))


class OnsetTests(unittest.TestCase):
    def test_long_window_puts_the_event_at_the_midpoint(self):
        onset, replay = choose_onset(200)
        self.assertEqual(onset, 100)
        self.assertTrue(replay)

    def test_event_is_pushed_past_the_lag_when_the_midpoint_is_too_early(self):
        onset, replay = choose_onset(60)
        self.assertGreater(onset, REPLAY_LAG_S)
        self.assertTrue(replay)

    def test_short_window_reports_replay_as_impossible(self):
        onset, replay = choose_onset(REPLAY_LAG_S)
        self.assertFalse(replay)
        self.assertGreater(onset, 0)

    def test_onset_always_leaves_room_to_alert(self):
        for duration in (12, 20, 36, 37, 60, 90, 433):
            onset, _ = choose_onset(duration)
            self.assertLess(onset, duration, duration)
            if duration > REPLAY_LAG_S + TAIL_MARGIN_S + 1:
                self.assertLessEqual(onset, duration - TAIL_MARGIN_S, duration)


class DistanceTests(unittest.TestCase):
    def test_path_length_and_extent_on_a_straight_run(self):
        fixes = straight(duration=100, hz=5, speed=2.0)
        distance, spread = travel(fixes)
        self.assertAlmostEqual(distance, 2.0 * (len(fixes) - 1) / 5, places=6)
        self.assertAlmostEqual(spread, distance, places=6)

    def test_a_closed_loop_travels_far_but_stays_bounded(self):
        # One full circle of radius 10 m. Path length is 2*pi*r. The second
        # value is the bounding-box diagonal, so it reads sqrt(2)*2r, not 2r.
        n = 2000
        fixes = tuple(Fix(i / 5, 10 * math.cos(2 * math.pi * i / n),
                          10 * math.sin(2 * math.pi * i / n)) for i in range(n))
        distance, spread = travel(fixes)
        self.assertAlmostEqual(distance, 2 * math.pi * 10, places=1)
        self.assertAlmostEqual(spread, math.sqrt(2) * 20.0, places=1)

    def test_displacement_over_lag_on_constant_speed(self):
        fixes = straight(duration=120, hz=5, speed=1.5)
        self.assertAlmostEqual(displacement_over_lag(fixes), 1.5 * REPLAY_LAG_S, places=2)

    def test_hover_has_no_displacement_over_lag(self):
        fixes = tuple(Fix(i / 5, 0.0, 0.0) for i in range(600))
        self.assertAlmostEqual(displacement_over_lag(fixes), 0.0, places=9)

    def test_too_short_for_the_lag_gives_no_measurement(self):
        self.assertIsNone(displacement_over_lag(straight(duration=10)))
        self.assertIsNone(displacement_at_onset(straight(duration=10), 5))

    def test_onset_jump_is_the_first_eligible_pair_after_onset(self):
        fixes = straight(duration=120, hz=5, speed=1.5)
        jump = displacement_at_onset(fixes, onset=60)
        self.assertAlmostEqual(jump, 1.5 * (REPLAY_LAG_S - 0.2), places=2)

    def test_a_small_onset_jump_can_precede_a_large_divergence(self):
        # Hover for 40 s, then fly north at 3 m/s. An event at t=30 s replays a
        # position from t=5 s, when the aircraft was in the same place, so the
        # jump is nil -- yet once it starts moving the replayed position falls
        # hundreds of metres behind. This is log 78's case, and it is why the
        # write-up must quote the onset jump and not the peak added error.
        hover = [Fix(i / 5, 0.0, 0.0) for i in range(200)]            # 0-40 s
        run = [Fix(40 + i / 5, 3.0 * i / 5, 0.0) for i in range(400)]  # 40-120 s
        fixes = tuple(hover + run)

        self.assertAlmostEqual(displacement_at_onset(fixes, onset=30), 0.0, places=9)
        self.assertGreater(displacement_over_lag(fixes), 10.0)
        # The gate sees the jump; the eventual separation is invisible to it.
        self.assertGreater(travel(fixes)[1], 200.0)


if __name__ == "__main__":
    unittest.main()
