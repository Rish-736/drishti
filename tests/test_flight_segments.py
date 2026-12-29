"""Synthetic checks for armed-segment detection. No recorded log required.

The decisions this module makes are the ones that would quietly spoil a later
result: calling a motor test a flight, missing a segment that was still armed
when power was cut, or reporting a GNSS rate from records that fall outside
the window being described.
"""
import unittest

from tools.flight_segments import (MIN_HEIGHT_M, MIN_POWERED_S, THROTTLE_FLOOR,
                                   arm_windows, describe)


def streams(ctun=(), gnss=None, imu=None, attitude=(), vibe=None, modes=(), events=()):
    return dict(ctun=list(ctun), gnss=dict(gnss or {}), imu=dict(imu or {}),
                attitude=list(attitude), vibe=dict(vibe or {}),
                modes=list(modes), events=list(events), arm=[], messages=[])


def hover(start, stop, throttle=0.3, height=5.0, hz=10):
    """CTUN rows for a powered climb: height starts at zero and rises."""
    n = int((stop - start) * hz)
    return [(start + i / hz, throttle, height * min(1.0, i / max(n / 4, 1)))
            for i in range(n)]


class ArmWindowTests(unittest.TestCase):
    def test_pairs_arm_and_disarm(self):
        self.assertEqual(arm_windows([(10, 1), (50, 0)], [], 60), [(10, 50)])

    def test_multiple_segments_in_one_log(self):
        arm = [(10, 1), (20, 0), (30, 1), (90, 0)]
        self.assertEqual(arm_windows(arm, [], 100), [(10, 20), (30, 90)])

    def test_still_armed_at_end_of_log_is_closed(self):
        self.assertEqual(arm_windows([(10, 1)], [], 75), [(10, 75)])

    def test_open_segment_needs_a_later_end(self):
        self.assertEqual(arm_windows([(10, 1)], [], 5), [])
        self.assertEqual(arm_windows([(10, 1)], [], None), [])

    def test_falls_back_to_events_when_arm_is_absent(self):
        self.assertEqual(arm_windows([], [(10, 10), (40, 11)], 60), [(10, 40)])

    def test_arm_is_preferred_over_events(self):
        self.assertEqual(arm_windows([(1, 1), (2, 0)], [(10, 10), (40, 11)], 60), [(1, 2)])

    def test_repeated_arm_does_not_restart_the_window(self):
        self.assertEqual(arm_windows([(10, 1), (12, 1), (50, 0)], [], 60), [(10, 50)])

    def test_disarm_without_arm_is_ignored(self):
        self.assertEqual(arm_windows([(5, 0), (10, 1), (50, 0)], [], 60), [(10, 50)])


class VerdictTests(unittest.TestCase):
    def test_powered_climb_is_a_flight(self):
        seg = describe(streams(ctun=hover(0, 60)), 0, 60)
        self.assertEqual(seg["verdict"], "flight")
        self.assertGreater(seg["height_rise_m"], MIN_HEIGHT_M)
        self.assertGreaterEqual(seg["powered_s"], MIN_POWERED_S)

    def test_throttle_without_height_is_a_ground_run(self):
        seg = describe(streams(ctun=hover(0, 60, height=0.4)), 0, 60)
        self.assertEqual(seg["verdict"], "ground run")

    def test_height_without_throttle_is_a_ground_run(self):
        seg = describe(streams(ctun=hover(0, 60, throttle=0.0)), 0, 60)
        self.assertEqual(seg["verdict"], "ground run")
        self.assertEqual(seg["powered_s"], 0.0)

    def test_brief_motor_burst_is_a_ground_run(self):
        seg = describe(streams(ctun=hover(0, MIN_POWERED_S - 1)), 0, 60)
        self.assertEqual(seg["verdict"], "ground run")

    def test_height_is_measured_as_a_rise_not_an_absolute(self):
        # The autopilot's height is relative to its arming origin and can start
        # well above zero. A constant offset must not read as a climb.
        level = [(t / 10, 0.3, 40.0) for t in range(600)]
        self.assertEqual(describe(streams(ctun=level), 0, 60)["height_rise_m"], 0.0)

    def test_throttle_floor_is_exclusive(self):
        flat = [(t / 10, THROTTLE_FLOOR, 9.0) for t in range(600)]
        self.assertEqual(describe(streams(ctun=flat), 0, 60)["powered_s"], 0.0)

    def test_empty_window_does_not_raise(self):
        seg = describe(streams(), 0, 60)
        self.assertEqual(seg["verdict"], "ground run")
        self.assertIsNone(seg["height_rise_m"])
        self.assertEqual(seg["gnss"], {})


class WindowingTests(unittest.TestCase):
    def setUp(self):
        # 5 Hz GNSS spanning 0-100 s; only 20-60 s is inside the segment.
        self.gnss = {1: [(i / 5, 3 if i % 10 else 1, 20) for i in range(500)]}
        self.imu = {0: [i / 25 for i in range(2500)]}
        self.vibe = {0: [(i / 10, i) for i in range(1000)]}

    def test_gnss_records_outside_the_window_are_excluded(self):
        seg = describe(streams(ctun=hover(20, 60), gnss=self.gnss), 20, 60)
        receiver = seg["gnss"][1]
        self.assertEqual(receiver["records"], 200)          # 40 s at 5 Hz
        self.assertAlmostEqual(receiver["rate_hz"], 5.0, places=2)
        self.assertAlmostEqual(receiver["fix_fraction"], 0.9, places=2)
        self.assertEqual(receiver["status_counts"], {"1": 20, "3": 180})

    def test_imu_rate_is_measured_inside_the_window(self):
        seg = describe(streams(ctun=hover(20, 60), imu=self.imu), 20, 60)
        self.assertAlmostEqual(seg["imu"]["IMU.0"]["rate_hz"], 25.0, places=2)

    def test_vibration_clipping_is_restricted_to_the_window(self):
        seg = describe(streams(ctun=hover(20, 60), vibe=self.vibe), 20, 60)
        self.assertEqual(seg["vibration_clip_increase"]["VIBE.0"], 399)

    def test_a_receiver_with_no_records_in_the_window_is_omitted(self):
        # self.gnss stops at 99.8 s, so this window contains none of it.
        seg = describe(streams(ctun=hover(150, 160), gnss=self.gnss), 150, 160)
        self.assertNotIn(1, seg["gnss"])

    def test_no_position_fields_are_reported(self):
        seg = describe(streams(ctun=hover(20, 60), gnss=self.gnss), 20, 60)
        flat = repr(seg).lower()
        for banned in ("lat", "lng", "lon"):
            self.assertNotIn(banned, flat)


if __name__ == "__main__":
    unittest.main()
