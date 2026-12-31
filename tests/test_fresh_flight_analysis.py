"""Tests for the independent-attitude scorer in `tools.fresh_flight`.

`analyze` is the only path in the repository that forms an attitude without
EKF3, and it carries its own AHRS, its own bias estimate and its own
integration loop rather than reusing `detector.strapdown3d`. The numbers in
`docs/navigation-warning-experiments.md` come from here, so the tests that
cover the dead-reckoning module cover none of it.

The existing `tests/test_fresh_flight.py` patches `analyze` out to check the
reporting wrapper. These drive it instead, on synthetic logs whose answer is
known by construction, so that the scorer's own arithmetic is what is being
checked and not the shape of the report around it.

Both the DataFlash reader and `read_bin` are replaced, because the point is to
exercise the scorer on a trajectory with a known answer, not to exercise
pymavlink. The messages carry the fields `analyze` actually reads, including
the instance numbers and health flags it filters on.
"""
import unittest
from unittest import mock

import numpy as np

from navcore.events import GnssFix
from navcore.frames import GRAVITY_NED
from tools import fresh_flight as f

G = GRAVITY_NED[2]
US = 1_000_000


class Message:
    """One DataFlash record, carrying only the fields `analyze` reads."""

    def __init__(self, kind, **fields):
        self._kind = kind
        self.__dict__.update(fields)

    def get_type(self):
        return self._kind


class Reader:
    """Stands in for `DFReader_binary`, and records that it was closed."""

    def __init__(self, messages):
        self._messages = list(messages)
        self._index = 0
        self.closed = False

    def recv_match(self, type=None):
        while self._index < len(self._messages):
            message = self._messages[self._index]
            self._index += 1
            if type is None or message.get_type() in type:
                return message
        return None

    def close(self):
        self.closed = True


class Recording:
    def __init__(self, events):
        self.events = tuple(events)


def synthetic(*, pre_s=15.0, armed_s=30.0, speed=4.0, imu_hz=25, mag_hz=10,
              gps_hz=5, rest_bias=(0.0, 0.0, 0.0), flight_bias=(0.0, 0.0, 0.0),
              gyro_bias=(0.0, 0.0, 0.0), declination=0.0, imu_instance=0,
              mag_instance=0, mag_health=1, imu_health=(1, 1), gps_instance=0,
              gap_at_s=None, speed_stride_s=None, field=(200.0, 0.0, 400.0)):
    """A level flight at constant velocity, with fixes that agree exactly.

    Level and unaccelerated, so the specific force is the reverse of gravity and
    the navigation acceleration is zero. A witness that integrates this
    correctly holds the velocity it was anchored with, and every residual
    against these fixes is the scorer's own.

    `rest_bias` is present throughout and is therefore visible to the pre-arm
    calibration. `flight_bias` is added only after arming, so the scorer cannot
    see it and must drift.
    """
    arm = int(pre_s * US)
    end = arm + int(armed_s * US)
    rest = np.asarray(rest_bias, dtype=float)
    flight = np.asarray(flight_bias, dtype=float)
    gyro = np.asarray(gyro_bias, dtype=float)
    messages = [Message("PARM", TimeUS=0, Name="COMPASS_DEC", Value=declination),
                Message("PARM", TimeUS=0, Name="COMPASS_OFS_X", Value=17.0)]

    for index in range(int((pre_s + armed_s) * imu_hz) + 1):
        t = int(index * US / imu_hz)
        if gap_at_s is not None and arm + gap_at_s * US <= t < arm + (gap_at_s + 1.0) * US:
            continue
        offset = rest + (flight if t >= arm else 0.0)
        messages.append(Message("IMU", TimeUS=t, I=imu_instance,
                                AH=imu_health[0], GH=imu_health[1],
                                AccX=offset[0], AccY=offset[1], AccZ=-G + offset[2],
                                GyrX=gyro[0], GyrY=gyro[1], GyrZ=gyro[2]))
    for index in range(int((pre_s + armed_s) * mag_hz) + 1):
        t = int(index * US / mag_hz)
        messages.append(Message("MAG", TimeUS=t, I=mag_instance, Health=mag_health,
                                MagX=field[0], MagY=field[1], MagZ=field[2]))

    fixes = []
    stride_us = int((speed_stride_s or 1.0 / gps_hz) * US)
    for index in range(int(armed_s * gps_hz) + 1):
        t = arm + int(index * US / gps_hz)
        if index * int(US / gps_hz) % stride_us == 0:
            messages.append(Message("GPS", TimeUS=t, I=gps_instance, Status=3,
                                    Spd=speed, GCrs=0.0))
        fixes.append(GnssFix(t, [speed * (t - arm) / US, 0.0, 0.0]))

    messages.sort(key=lambda m: (m.TimeUS, m.get_type()))
    segment = {"arm_s": arm / US, "disarm_s": end / US,
               "gnss": {"0": {"rate_hz": float(gps_hz), "fix_3d": len(fixes),
                              "fix_fraction": 1.0, "records": len(fixes)}}}
    return messages, fixes, segment


def run(messages, fixes, segment, floor=0, **options):
    reader = Reader(messages)
    with mock.patch.object(f.DFReader, "DFReader_binary", return_value=reader), \
            mock.patch.object(f, "read_bin", return_value=Recording(fixes)):
        try:
            return f.analyze("synthetic.BIN", segment, floor, **options), reader
        except ValueError as exc:
            return exc, reader


def scored(rows):
    return [row for row in rows if "clean_m_s" in row]


class TrajectoryTests(unittest.TestCase):
    """What the scorer reports on trajectories whose answer is arithmetic."""

    def test_constant_velocity_leaves_no_residual(self):
        rows, _ = run(*synthetic())
        windows = scored(rows)
        self.assertGreaterEqual(len(windows), 3)
        for window in windows:
            self.assertLess(window["clean_m_s"], 1e-6, window)

    def test_a_stationary_segment_leaves_no_residual(self):
        rows, _ = run(*synthetic(speed=0.0))
        windows = scored(rows)
        self.assertGreaterEqual(len(windows), 3)
        for window in windows:
            self.assertLess(window["clean_m_s"], 1e-6, window)

    def test_the_ramp_is_the_clean_slope_shifted_by_the_injected_rate(self):
        """One inertial trajectory serves both cases, so this must be a shift."""
        rows, _ = run(*synthetic())
        for window in scored(rows):
            self.assertAlmostEqual(window["ramp_m_s"], 0.5, places=6, msg=window)

    def test_a_clean_run_sits_below_the_published_threshold(self):
        rows, _ = run(*synthetic())
        for window in scored(rows):
            self.assertLess(window["clean_m_s"], f.LIMIT, window)

    def test_the_injected_ramp_clears_the_published_threshold(self):
        rows, _ = run(*synthetic())
        for window in scored(rows):
            self.assertGreaterEqual(window["ramp_m_s"], f.LIMIT, window)


class CalibrationTests(unittest.TestCase):
    """The pre-arm estimate is what keeps the bias out of the residual."""

    def test_a_bias_present_before_arming_is_removed(self):
        rows, _ = run(*synthetic(rest_bias=(0.25, -0.2, 0.05)))
        windows = scored(rows)
        self.assertGreaterEqual(len(windows), 3)
        for window in windows:
            self.assertLess(window["clean_m_s"], 1e-3, window)

    def test_a_gyro_bias_present_before_arming_is_removed(self):
        rows, _ = run(*synthetic(gyro_bias=(0.002, -0.003, 0.001)))
        for window in scored(rows):
            self.assertLess(window["clean_m_s"], 1e-3, window)

    def test_the_levelling_term_suppresses_most_of_a_new_horizontal_bias(self):
        """A property of the filter, not of the trajectory, so pin it.

        The accelerometer levelling correction tilts the attitude until the
        measured force looks like gravity again, which cancels most of a
        horizontal bias before it reaches the position. In the first window
        after the attitude anchor it removes 70.9 % of it, measured across an
        order of magnitude of bias. Without the correction the residual slope
        would be the full `a * T / 2`.

        This is why the scorer tolerates the 0.2 to 0.3 m/s^2 biases the real
        recordings carry. A change to the correction gain moves every count in
        `docs/navigation-warning-experiments.md`, so it should fail here first.
        """
        window_s = 2.0
        for bias in (0.2, 0.6, 2.0):
            with self.subTest(bias=bias):
                rows, _ = run(*synthetic(flight_bias=(bias, 0.0, 0.0)))
                measured = scored(rows)[0]["clean_m_s"]
                self.assertAlmostEqual(measured / (bias * window_s / 2), 0.291,
                                       places=2)

    def test_a_constant_bias_is_absorbed_entirely_within_one_stride(self):
        """The suppression above is a transient. After it, the bias is invisible.

        The filter does not merely damp a constant horizontal bias, it converges
        on an attitude that cancels it completely, so by the second window the
        residual is three orders of magnitude smaller than the first. That is
        the behaviour behind the low clean-alert counts, and it is bought with a
        permanently tilted attitude -- about `asin(a / g)`, some 3.5 degrees at
        0.6 m/s^2 -- which the scorer never reports.
        """
        for bias in (0.2, 0.6, 2.0):
            with self.subTest(bias=bias):
                rows, _ = run(*synthetic(flight_bias=(bias, 0.0, 0.0),
                                         armed_s=60.0))
                windows = scored(rows)
                self.assertGreaterEqual(len(windows), 5)
                self.assertLess(windows[1]["clean_m_s"],
                                windows[0]["clean_m_s"] / 100)
                for window in windows[2:]:
                    self.assertLess(window["clean_m_s"], 1e-3, window)

    def test_a_larger_new_bias_shows_a_larger_transient(self):
        small = scored(run(*synthetic(flight_bias=(0.3, 0.0, 0.0)))[0])
        large = scored(run(*synthetic(flight_bias=(0.6, 0.0, 0.0)))[0])
        self.assertGreater(large[0]["clean_m_s"], small[0]["clean_m_s"])

    def test_a_constant_bias_does_not_mask_the_injected_ramp(self):
        """The attack must still clear the threshold on a biased airframe."""
        rows, _ = run(*synthetic(flight_bias=(0.6, 0.0, 0.0), armed_s=60.0))
        for window in scored(rows)[2:]:
            self.assertGreaterEqual(window["ramp_m_s"], f.LIMIT, window)

    def test_an_unsettled_pre_arm_window_is_refused(self):
        messages, fixes, segment = synthetic()
        shake = np.random.default_rng(0).normal(0.0, 1.5, 400)
        index = 0
        for message in messages:
            if message.get_type() == "IMU" and message.TimeUS < segment["arm_s"] * US:
                message.AccX = float(shake[index % len(shake)])
                index += 1
        outcome, reader = run(messages, fixes, segment)
        self.assertIsInstance(outcome, ValueError)
        self.assertEqual(str(outcome), "pre-arm data")
        self.assertTrue(reader.closed)

    def test_too_little_pre_arm_data_is_refused(self):
        outcome, _ = run(*synthetic(pre_s=1.0))
        self.assertIsInstance(outcome, ValueError)
        self.assertEqual(str(outcome), "pre-arm data")


class HeadingTests(unittest.TestCase):
    """Heading comes from the compass, so the compass has to matter."""

    def test_declination_rotates_the_frame_without_breaking_the_fit(self):
        rows, _ = run(*synthetic(declination=0.0))
        turned, _ = run(*synthetic(declination=0.35))
        self.assertGreaterEqual(len(scored(rows)), 3)
        self.assertGreaterEqual(len(scored(turned)), 3)
        # The trajectory is expressed in the same frame as the fixes either way,
        # so a declination offset must not of itself create a residual.
        for window in scored(turned):
            self.assertLess(window["clean_m_s"], 1e-6, window)

    def test_a_missing_compass_is_refused(self):
        outcome, reader = run(*synthetic(mag_health=0))
        self.assertIsInstance(outcome, ValueError)
        self.assertEqual(str(outcome), "missing sensors")
        self.assertTrue(reader.closed)

    def test_a_zero_length_field_is_refused(self):
        outcome, _ = run(*synthetic(field=(0.0, 0.0, 0.0)))
        self.assertIsInstance(outcome, ValueError)
        self.assertEqual(str(outcome), "invalid orientation reference")


class InputSelectionTests(unittest.TestCase):
    """The scorer reads one inertial instance and one compass. Pin which."""

    def test_a_second_imu_instance_is_ignored(self):
        outcome, _ = run(*synthetic(imu_instance=1))
        self.assertIsInstance(outcome, ValueError)
        self.assertEqual(str(outcome), "missing sensors")

    def test_a_second_compass_instance_is_ignored(self):
        outcome, _ = run(*synthetic(mag_instance=1))
        self.assertIsInstance(outcome, ValueError)
        self.assertEqual(str(outcome), "missing sensors")

    def test_unhealthy_inertial_samples_are_ignored(self):
        outcome, _ = run(*synthetic(imu_health=(1, 0)))
        self.assertIsInstance(outcome, ValueError)
        self.assertEqual(str(outcome), "missing sensors")

    def test_an_inertial_gap_is_refused_rather_than_integrated_across(self):
        outcome, reader = run(*synthetic(gap_at_s=5.0))
        self.assertIsInstance(outcome, ValueError)
        self.assertEqual(str(outcome), "IMU gap")
        self.assertTrue(reader.closed)


class AbstentionTests(unittest.TestCase):
    """A window the scorer cannot judge must say so, not score zero."""

    def test_a_stale_receiver_velocity_abstains(self):
        """Velocity older than 400 ms is not the velocity at the anchor."""
        rows, _ = run(*synthetic(speed_stride_s=4.0))
        reasons = {row.get("unavailable") for row in rows}
        self.assertIn("stale receiver velocity", reasons)

    def test_an_abstaining_window_reports_no_score(self):
        rows, _ = run(*synthetic(speed_stride_s=4.0))
        for row in rows:
            if "unavailable" in row:
                self.assertNotIn("clean_m_s", row)
                self.assertNotIn("ramp_m_s", row)

    def test_too_few_fixes_is_refused(self):
        messages, fixes, segment = synthetic(armed_s=30.0)
        outcome, _ = run(messages, fixes[:3], segment)
        self.assertIsInstance(outcome, ValueError)
        self.assertEqual(str(outcome), "insufficient usable GPS fixes")

    def test_every_window_carries_the_time_it_refers_to(self):
        rows, _ = run(*synthetic())
        for row in rows:
            self.assertIn("boot_s", row)
        self.assertEqual(sorted(row["boot_s"] for row in rows),
                         [row["boot_s"] for row in rows])


class WindowingTests(unittest.TestCase):
    """Window placement decides what the published counts are counting."""

    def test_the_stride_sets_the_spacing_between_windows(self):
        messages, fixes, segment = synthetic(armed_s=40.0)
        rows, _ = run(messages, fixes, segment, stride_us=5 * US)
        offsets = [row["boot_s"] for row in rows]
        self.assertGreaterEqual(len(offsets), 4)
        for earlier, later in zip(offsets, offsets[1:]):
            self.assertAlmostEqual(later - earlier, 5.0, places=6)

    def test_a_segment_too_short_for_a_window_yields_nothing(self):
        rows, _ = run(*synthetic(armed_s=3.0))
        self.assertEqual(scored(rows), [])


if __name__ == "__main__":
    unittest.main()
