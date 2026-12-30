"""Tests for the velocity-residual experiment.

The measurement these back is a comparison between two propagations of the same
inertial data, so the things worth pinning are the ones that would quietly
corrupt that comparison: a calibration taken from a window the aircraft was not
still in, an anchor velocity fitted over the wrong fixes, a ramp applied to the
witness instead of the channel, and a summary that reports a slope from too few
points to have one.
"""
import math
import unittest

import numpy as np

from navcore.events import Attitude, AttitudeSource, GnssFix, ImuSample, merge
from navcore.frames import G_MPS2, IDENTITY_QUAT
from tools import velocity_residual as vr

MICROSECONDS = 1_000_000


def level_stream(duration_s, velocity, imu_hz=25, att_hz=10, gnss_hz=5, start_us=0):
    """Level flight at constant velocity, with fixes that agree exactly.

    Specific force at a level hover is the reverse of gravity, so navigation
    acceleration is zero and the witness should hold whatever velocity it was
    anchored with. Any residual against these fixes is the integrator's, not the
    trajectory's.
    """
    velocity = np.asarray(velocity, dtype=np.float64)
    force = np.array([0.0, 0.0, -G_MPS2])
    imus, atts, fixes = [], [], []
    for index in range(int(duration_s * imu_hz) + 1):
        t = start_us + index * MICROSECONDS // imu_hz
        imus.append(ImuSample(t, force, np.zeros(3)))
    for index in range(int(duration_s * att_hz) + 1):
        t = start_us + index * MICROSECONDS // att_hz
        atts.append(Attitude(t, IDENTITY_QUAT, AttitudeSource.GNSS_AIDED_FILTER))
    for index in range(int(duration_s * gnss_hz) + 1):
        t = start_us + index * MICROSECONDS // gnss_hz
        fixes.append(GnssFix(t, velocity * (t - start_us) / MICROSECONDS))
    return merge(fixes, atts, imus)


class QuietBlockTests(unittest.TestCase):
    """`_quietest_block` must find rest, and must refuse to invent it."""

    @staticmethod
    def rows(count, gyro, accel_noise=0.0, seed=0):
        rng = np.random.default_rng(seed)
        t = np.arange(count, dtype=np.float64) * 40_000
        force = np.tile([0.0, 0.0, -G_MPS2], (count, 1))
        force += rng.normal(0.0, accel_noise, force.shape) if accel_noise else 0.0
        rate = np.full((count, 3), gyro / math.sqrt(3))
        return np.column_stack([t, force, rate])

    def test_a_still_window_is_accepted(self):
        block = vr._quietest_block(self.rows(400, gyro=0.001))
        self.assertIsNotNone(block)
        self.assertGreaterEqual(len(block), vr.MIN_REST_SAMPLES)

    def test_a_rotating_window_is_refused(self):
        self.assertIsNone(vr._quietest_block(self.rows(400, gyro=0.5)))

    def test_a_shaking_window_is_refused(self):
        self.assertIsNone(vr._quietest_block(
            self.rows(400, gyro=0.001, accel_noise=0.4)))

    def test_too_few_samples_is_refused(self):
        self.assertIsNone(vr._quietest_block(self.rows(10, gyro=0.001)))

    def test_the_quiet_part_of_a_mixed_window_is_the_one_returned(self):
        noisy = self.rows(300, gyro=0.4)
        still = self.rows(300, gyro=0.0005)
        still[:, 0] += noisy[-1, 0] + 40_000
        block = vr._quietest_block(np.vstack([noisy, still]))
        self.assertIsNotNone(block)
        # A 90th-percentile score tolerates a tenth of the block, no more, so the
        # window lands almost entirely inside the still half.
        from_still = float((block[:, 0] >= still[0, 0]).mean())
        self.assertGreaterEqual(from_still, 0.9)


class AnchorVelocityTests(unittest.TestCase):
    """The anchor velocity is fitted from the fixes, so it must fit them."""

    def test_a_constant_velocity_track_is_recovered(self):
        times = np.arange(0, 20 * MICROSECONDS, MICROSECONDS // 5, dtype=np.float64)
        truth = np.array([3.0, -1.5, 0.25])
        points = np.outer(times / MICROSECONDS, truth)
        got = vr.anchor_velocity(times, points, 10 * MICROSECONDS)
        np.testing.assert_allclose(got, truth, atol=1e-9)

    def test_too_few_fixes_returns_none(self):
        times = np.array([0.0, MICROSECONDS], dtype=np.float64)
        points = np.zeros((2, 3))
        self.assertIsNone(vr.anchor_velocity(times, points, 0))


class SummaryTests(unittest.TestCase):
    """A slope needs points. Report nothing rather than a slope from two."""

    def test_too_few_rows_is_not_summarised(self):
        rows = [(i * MICROSECONDS, np.zeros(3)) for i in range(2)]
        self.assertIsNone(vr.summarise(rows, 0))

    def test_a_linear_residual_reports_its_own_rate(self):
        rows = [(i * MICROSECONDS, np.array([0.5 * i, -0.25 * i, 0.0]))
                for i in range(10)]
        out = vr.summarise(rows, 0)
        self.assertAlmostEqual(out["north_slope_m_s"], 0.5, places=6)
        self.assertAlmostEqual(out["east_slope_m_s"], -0.25, places=6)
        self.assertAlmostEqual(out["final_horizontal_m"],
                               math.hypot(4.5, 2.25), places=3)


class PropagationTests(unittest.TestCase):
    """What the experiment measures, on a trajectory whose answer is known."""

    def setUp(self):
        self.velocity = np.array([4.0, 0.0, 0.0])
        self.events = level_stream(20.0, self.velocity)

    def run_at(self, ramp, horizon_s=10.0, bias=None):
        rows, invalid = vr.propagate(
            self.events, 0, int(horizon_s * MICROSECONDS), np.zeros(3),
            self.velocity, np.zeros(3) if bias is None else bias, ramp)
        return vr.summarise(rows, 0), invalid

    def test_a_clean_run_leaves_only_the_sampling_lag(self):
        """One inertial interval of lag, which is an offset and not a slope."""
        out, invalid = self.run_at(0.0)
        self.assertEqual(invalid, 0)
        # 40 ms at 4 m/s. The separation is measured on the slope, which is zero.
        self.assertAlmostEqual(out["final_horizontal_m"], 4.0 / 25, places=3)
        self.assertAlmostEqual(out["north_slope_m_s"], 0.0, places=9)

    def test_the_ramp_appears_at_its_own_rate_and_only_in_north(self):
        out, _ = self.run_at(vr.RAMP_M_S)
        # The channel moves north, so the witness reads low by the same amount.
        self.assertAlmostEqual(out["north_slope_m_s"], -vr.RAMP_M_S, places=6)
        self.assertAlmostEqual(out["east_slope_m_s"], 0.0, places=9)

    def test_the_ramp_is_applied_to_the_channel_not_the_witness(self):
        """Both runs must share one inertial trajectory, or nothing is isolated."""
        clean, _ = self.run_at(0.0)
        ramp, _ = self.run_at(vr.RAMP_M_S)
        self.assertEqual(clean["fixes"], ramp["fixes"])
        difference = ramp["north_slope_m_s"] - clean["north_slope_m_s"]
        self.assertAlmostEqual(difference, -vr.RAMP_M_S, places=6)

    def test_an_uncorrected_bias_grows_as_the_square_of_the_interval(self):
        """The error that dominates the real recordings, on a known input.

        Measured at rest so the sampling lag contributes nothing and the growth
        is the bias alone.
        """
        at_rest = PropagationTests()
        at_rest.velocity = np.zeros(3)
        at_rest.events = level_stream(20.0, np.zeros(3))
        bias = np.array([0.2, 0.0, 0.0])
        short, _ = at_rest.run_at(0.0, horizon_s=5.0, bias=bias)
        long, _ = at_rest.run_at(0.0, horizon_s=10.0, bias=bias)
        # Feeding force minus a bias the data does not contain injects +0.2 m/s^2,
        # read one inertial interval before the fix that closes the horizon.
        lag = 1.0 / 25
        for outcome, horizon in ((short, 5.0), (long, 10.0)):
            self.assertAlmostEqual(outcome["final_horizontal_m"],
                                   0.5 * 0.2 * (horizon - lag) ** 2, places=3)
        # Still very close to fourfold: the lag is 0.8 % of the shorter horizon.
        self.assertAlmostEqual(long["final_horizontal_m"]
                               / short["final_horizontal_m"], 4.0, places=1)

    def test_the_horizon_bounds_the_propagation(self):
        short, _ = self.run_at(0.0, horizon_s=4.0)
        long, _ = self.run_at(0.0, horizon_s=12.0)
        self.assertLess(short["fixes"], long["fixes"])


class ReceiverChoiceTests(unittest.TestCase):
    """The working receiver is not the same instance across this card."""

    def test_the_better_fix_fraction_wins(self):
        segment = {"gnss": {"0": {"rate_hz": 5.0, "fix_3d": 100, "fix_fraction": 0.5,
                                  "records": 200},
                            "1": {"rate_hz": 5.0, "fix_3d": 100, "fix_fraction": 1.0,
                                  "records": 100}}}
        self.assertEqual(vr.choose_receiver(segment), 1)

    def test_a_dead_channel_is_not_chosen(self):
        segment = {"gnss": {"0": {"rate_hz": 0.2, "fix_3d": 0, "fix_fraction": 0.0,
                                  "records": 19},
                            "1": {"rate_hz": 5.0, "fix_3d": 300, "fix_fraction": 1.0,
                                  "records": 300}}}
        self.assertEqual(vr.choose_receiver(segment), 1)

    def test_no_usable_receiver_returns_none(self):
        segment = {"gnss": {"0": {"rate_hz": 0.2, "fix_3d": 0, "fix_fraction": 0.0,
                                  "records": 19}}}
        self.assertIsNone(vr.choose_receiver(segment))


if __name__ == "__main__":
    unittest.main()


class SeparationTests(unittest.TestCase):
    """The scoring step, on distributions whose answer is known by construction."""

    @staticmethod
    def report(clean_rates, shift, horizon=5.0, calibrated=True):
        return [{
            "calibrated": calibrated,
            "anchors": [{"horizon_s": horizon,
                         "clean": {"north_slope_m_s": rate, "east_slope_m_s": 0.0},
                         "ramp": {"north_slope_m_s": rate - shift,
                                  "east_slope_m_s": 0.0}}
                        for rate in clean_rates],
        }]

    def test_perfectly_separated_distributions_score_one(self):
        found = vr.separation(self.report([0.0] * 20, shift=0.5), 5.0)
        self.assertEqual(found["auc"], 1.0)
        points = {p["false_positive_rate"]: p for p in found["operating_points"]}
        self.assertEqual(points[0.01]["detection_rate"], 1.0)

    def test_identical_distributions_score_one_half(self):
        found = vr.separation(self.report([0.3] * 20, shift=0.0), 5.0)
        self.assertAlmostEqual(found["auc"], 0.5, places=6)

    def test_uncalibrated_flights_are_excluded_by_default(self):
        self.assertIsNone(vr.separation(
            self.report([0.0] * 20, shift=0.5, calibrated=False), 5.0))

    def test_another_horizon_is_not_mixed_in(self):
        self.assertIsNone(vr.separation(self.report([0.0] * 20, shift=0.5), 30.0))

    def test_the_injected_error_is_the_rate_times_the_horizon(self):
        found = vr.separation(self.report([0.0] * 20, shift=0.5), 5.0)
        self.assertAlmostEqual(found["injected_error_at_horizon_m"],
                               vr.RAMP_M_S * 5.0, places=6)

    def test_a_clean_tail_above_the_attack_costs_detection(self):
        """Half the clean anchors drift faster than the attack they must flag."""
        rates = [0.0] * 10 + [1.2] * 10
        found = vr.separation(self.report(rates, shift=0.5), 5.0)
        self.assertLess(found["auc"], 1.0)
        self.assertEqual(found["clean_rate_m_s"]["p100"], 1.2)

    def test_the_statistic_ignores_the_direction_of_the_attack(self):
        north = vr.separation(self.report([0.0] * 20, shift=0.5), 5.0)
        reversed_sign = vr.separation(self.report([0.0] * 20, shift=-0.5), 5.0)
        self.assertEqual(north["auc"], reversed_sign["auc"])
