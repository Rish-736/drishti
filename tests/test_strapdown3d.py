"""Numerical and behavioural checks on the inertial calculation.

The strapdown is the only part of this project that claims to know where the
aircraft is without asking GNSS. Everything the monitor later says rests on
it, so it is verified here in isolation, against trajectories whose exact
answer is known in closed form, before any detection logic is allowed near it.

Two classes of error are kept apart deliberately. Integration error is what
this module contributes, and it is measured against analytically generated
specific force. Differentiation error is what a test fixture contributes when
it derives specific force by differencing a sampled trajectory. Mixing the two
makes a perfectly good integrator look poor, or hides a bad one.
"""
import math
import unittest

import numpy as np

from navcore.events import (Attitude, AttitudeSource, Evaluation, GnssFix,
                            ImuSample, Quality, TruthLeak)
from navcore.frames import (G_MPS2, IDENTITY_QUAT, euler_to_quat,
                            nav_to_specific_force, quat_angle_between)
from detector.strapdown3d import (ATTITUDE_AHEAD_OF_IMU, ATTITUDE_RESET,
                                  DUPLICATE_SAMPLE, GNSS_AIDED_ATTITUDE,
                                  IMU_INVALID, INTERVAL_TOO_LONG, NO_ATTITUDE,
                                  NOT_INITIALISED, SINGLE_SIDED_STEP,
                                  STALE_ATTITUDE, AttitudeMode, Strapdown3D)

LEVEL_REST = np.array([0.0, 0.0, -G_MPS2])
STILL = np.zeros(3)


def step_us(hz):
    """Sample interval in whole microseconds, so no timestamp is rounded."""
    interval = 1_000_000 // hz
    if interval * hz != 1_000_000:
        raise ValueError(f"{hz} Hz does not divide a second in whole microseconds")
    return interval


def run_static(seconds, hz=100, attitude_hz=10, quaternion=None, monitor=None):
    """Feed a motionless level aircraft and return the final state."""
    quaternion = IDENTITY_QUAT if quaternion is None else quaternion
    monitor = monitor or Strapdown3D()
    interval = step_us(hz)
    attitude_interval = step_us(attitude_hz)
    monitor.apply_attitude(Attitude(0, quaternion, AttitudeSource.INERTIAL_ONLY))
    monitor.set_state(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    state = None
    for index in range(int(seconds * hz) + 1):
        t = index * interval
        if t % attitude_interval == 0 and t > 0:
            monitor.apply_attitude(Attitude(t, quaternion, AttitudeSource.INERTIAL_ONLY))
        state = monitor.apply_imu(ImuSample(t, LEVEL_REST, STILL))
    return state


class Helix:
    """A climbing circular path with a known position, velocity and attitude.

    The aircraft is held level and yaws with its heading, which is not a
    physically coordinated turn but is a perfectly well defined kinematic
    trajectory, and that is what the integrator is being tested against.
    """

    def __init__(self, radius_m=20.0, period_s=20.0, climb_rate_mps=1.0):
        self.radius_m = float(radius_m)
        self.rate_radps = 2.0 * math.pi / float(period_s)
        self.climb_rate_mps = float(climb_rate_mps)

    def position(self, t):
        w = self.rate_radps
        return np.array([self.radius_m * math.sin(w * t),
                         self.radius_m * (1.0 - math.cos(w * t)),
                         -self.climb_rate_mps * t])

    def velocity(self, t):
        w = self.rate_radps
        return np.array([self.radius_m * w * math.cos(w * t),
                         self.radius_m * w * math.sin(w * t),
                         -self.climb_rate_mps])

    def acceleration(self, t):
        w = self.rate_radps
        return np.array([-self.radius_m * w * w * math.sin(w * t),
                         self.radius_m * w * w * math.cos(w * t),
                         0.0])

    def attitude(self, t):
        return euler_to_quat(0.0, 0.0, self.rate_radps * t)

    def specific_force(self, t):
        return nav_to_specific_force(self.attitude(t), self.acceleration(t))

    def angular_rate(self, t):
        return np.array([0.0, 0.0, self.rate_radps])


def fly(path, seconds, hz, mode=AttitudeMode.MEASURED, difference=False):
    """Fly `path` and return the final position error against the exact answer.

    With `difference` the specific force is reconstructed from the sampled
    positions by a central difference instead of taken from the closed form.
    That measures the fixture's differentiation error, not the integrator's.
    """
    interval = step_us(hz)
    dt = interval / 1_000_000
    count = int(seconds * hz)
    monitor = Strapdown3D(mode)
    monitor.apply_attitude(Attitude(0, path.attitude(0.0), AttitudeSource.INERTIAL_ONLY))
    monitor.set_state(0, path.position(0.0), path.velocity(0.0))
    state = None
    for index in range(count + 1):
        t_s = index * dt
        t_us = index * interval
        if mode is AttitudeMode.MEASURED:
            monitor.apply_attitude(
                Attitude(t_us, path.attitude(t_s), AttitudeSource.INERTIAL_ONLY))
        if difference:
            before, after = path.position(t_s - dt), path.position(t_s + dt)
            acceleration = (after - 2.0 * path.position(t_s) + before) / (dt * dt)
            force = nav_to_specific_force(path.attitude(t_s), acceleration)
        else:
            force = path.specific_force(t_s)
        state = monitor.apply_imu(ImuSample(t_us, force, path.angular_rate(t_s)))
    assert state is not None and state.valid, "flight produced no valid state"
    return float(np.linalg.norm(state.position_ned_m - path.position(seconds))), state


class RestTests(unittest.TestCase):
    """A stationary aircraft must stay stationary. Nothing else is easier to
    get wrong, because every sign error in the gravity convention shows up
    here first and nowhere else as cleanly."""

    def test_a_level_aircraft_at_rest_reads_nine_point_eight_upward(self):
        # The accelerometer measures specific force, so at rest it reads the
        # reaction pushing the airframe up, not gravity pulling it down.
        state = run_static(1.0)
        np.testing.assert_allclose(state.acceleration_ned_mps2, np.zeros(3), atol=1e-12)

    def test_sixty_seconds_of_perfect_static_input_drifts_under_a_millimetre(self):
        state = run_static(60.0, hz=100)
        drift_m = float(np.linalg.norm(state.position_ned_m))
        self.assertLess(drift_m, 1e-3, f"drifted {drift_m * 1000:.4f} mm in 60 s")
        np.testing.assert_allclose(state.velocity_ned_m_s, np.zeros(3), atol=1e-9)

    def test_a_one_degree_tilt_error_leaks_gravity_into_horizontal_acceleration(self):
        # This is the quantity that governs how fast an inertial estimate goes
        # wrong: g*sin(1 deg) = 0.1711 m/s^2, which is 3 m of position in 6 s.
        tilted = euler_to_quat(0.0, math.radians(1.0), 0.0)
        state = run_static(0.1, quaternion=tilted)
        horizontal = float(np.linalg.norm(state.acceleration_ned_mps2[:2]))
        self.assertAlmostEqual(horizontal, G_MPS2 * math.sin(math.radians(1.0)), places=12)
        self.assertAlmostEqual(horizontal, 0.171150, places=6)

    def test_a_yaw_error_at_level_rest_leaks_nothing(self):
        # Yaw is a rotation about the gravity vector, so at level rest it
        # cannot move the gravity leak off zero however large it is.
        yawed = euler_to_quat(0.0, 0.0, math.radians(150.0))
        state = run_static(0.1, quaternion=yawed)
        np.testing.assert_allclose(state.acceleration_ned_mps2, np.zeros(3), atol=1e-12)

    def test_a_tilted_aircraft_at_rest_still_reads_zero_navigation_acceleration(self):
        # Tilted, but with the accelerometer reading that a genuinely tilted
        # stationary aircraft would produce, so the rotation and the reading
        # cancel exactly.
        tilted = euler_to_quat(math.radians(12.0), math.radians(-7.0), math.radians(40.0))
        force = nav_to_specific_force(tilted, np.zeros(3))
        monitor = Strapdown3D()
        monitor.apply_attitude(Attitude(0, tilted, AttitudeSource.INERTIAL_ONLY))
        monitor.set_state(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        state = None
        for index in range(201):
            t = index * step_us(100)
            monitor.apply_attitude(Attitude(t, tilted, AttitudeSource.INERTIAL_ONLY))
            state = monitor.apply_imu(ImuSample(t, force, STILL))
        np.testing.assert_allclose(state.acceleration_ned_mps2, np.zeros(3), atol=1e-12)
        self.assertLess(float(np.linalg.norm(state.position_ned_m)), 1e-9)

    def test_the_sign_of_the_quaternion_does_not_change_the_answer(self):
        # q and -q are the same rotation. The convention module fixes the sign
        # on construction; this proves nothing downstream depends on which one
        # a producer happened to emit.
        q = euler_to_quat(math.radians(5.0), math.radians(-9.0), math.radians(100.0))
        force = nav_to_specific_force(q, np.array([0.3, -0.2, 0.1]))
        results = []
        for signed in (q, -np.asarray(q)):
            monitor = Strapdown3D()
            monitor.apply_attitude(Attitude(0, signed, AttitudeSource.INERTIAL_ONLY))
            monitor.set_state(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
            state = None
            for index in range(101):
                t = index * step_us(100)
                monitor.apply_attitude(Attitude(t, signed, AttitudeSource.INERTIAL_ONLY))
                state = monitor.apply_imu(ImuSample(t, force, STILL))
            results.append(state.position_ned_m)
        np.testing.assert_allclose(results[0], results[1], atol=0.0)


class MotionTests(unittest.TestCase):
    """Closed-form motions, where the exact answer is known."""

    def test_constant_velocity_comes_from_the_initial_state_not_the_sensors(self):
        # The accelerometers read rest throughout. The whole of this motion is
        # carried by the initial velocity, which is why anchoring the state is
        # a separate, deliberate call.
        monitor = Strapdown3D()
        monitor.apply_attitude(Attitude(0, IDENTITY_QUAT, AttitudeSource.INERTIAL_ONLY))
        monitor.set_state(0, [0.0, 0.0, 0.0], [5.0, -2.0, 0.0])
        state = None
        for index in range(1001):
            t = index * step_us(100)
            monitor.apply_attitude(Attitude(t, IDENTITY_QUAT, AttitudeSource.INERTIAL_ONLY))
            state = monitor.apply_imu(ImuSample(t, LEVEL_REST, STILL))
        np.testing.assert_allclose(state.position_ned_m, [50.0, -20.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(state.velocity_ned_m_s, [5.0, -2.0, 0.0], atol=1e-12)

    def test_constant_acceleration_is_exact(self):
        # Acceleration is constant, so the straight line the integrator draws
        # across each interval is the truth and the result is exact to
        # rounding, not merely close.
        acceleration = np.array([2.0, -1.0, 0.0])
        force = nav_to_specific_force(IDENTITY_QUAT, acceleration)
        monitor = Strapdown3D()
        monitor.apply_attitude(Attitude(0, IDENTITY_QUAT, AttitudeSource.INERTIAL_ONLY))
        monitor.set_state(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        state = None
        for index in range(501):
            t = index * step_us(100)
            monitor.apply_attitude(Attitude(t, IDENTITY_QUAT, AttitudeSource.INERTIAL_ONLY))
            state = monitor.apply_imu(ImuSample(t, force, STILL))
        np.testing.assert_allclose(state.position_ned_m, 0.5 * acceleration * 25.0, atol=1e-9)
        np.testing.assert_allclose(state.velocity_ned_m_s, acceleration * 5.0, atol=1e-10)

    def test_a_climb_moves_down_negative(self):
        # Down is positive in NED, so climbing is a negative d coordinate.
        # Getting this backwards is survivable in a hover and catastrophic on
        # a descent, which is why both directions are pinned.
        force = nav_to_specific_force(IDENTITY_QUAT, np.array([0.0, 0.0, -2.0]))
        monitor = Strapdown3D()
        monitor.apply_attitude(Attitude(0, IDENTITY_QUAT, AttitudeSource.INERTIAL_ONLY))
        monitor.set_state(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        state = None
        for index in range(301):
            t = index * step_us(100)
            monitor.apply_attitude(Attitude(t, IDENTITY_QUAT, AttitudeSource.INERTIAL_ONLY))
            state = monitor.apply_imu(ImuSample(t, force, STILL))
        self.assertAlmostEqual(state.position_ned_m[2], -9.0, places=9)
        self.assertAlmostEqual(state.velocity_ned_m_s[2], -6.0, places=10)

    def test_a_descent_moves_down_positive(self):
        force = nav_to_specific_force(IDENTITY_QUAT, np.array([0.0, 0.0, 1.5]))
        monitor = Strapdown3D()
        monitor.apply_attitude(Attitude(0, IDENTITY_QUAT, AttitudeSource.INERTIAL_ONLY))
        monitor.set_state(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        state = None
        for index in range(201):
            t = index * step_us(100)
            monitor.apply_attitude(Attitude(t, IDENTITY_QUAT, AttitudeSource.INERTIAL_ONLY))
            state = monitor.apply_imu(ImuSample(t, force, STILL))
        self.assertAlmostEqual(state.position_ned_m[2], 0.75 * 4.0, places=9)

    def test_a_yawing_aircraft_in_a_turn_closes_its_circle(self):
        path = Helix(radius_m=20.0, period_s=20.0, climb_rate_mps=0.0)
        error_m, state = fly(path, seconds=20.0, hz=200)
        # One full revolution returns to the start.
        np.testing.assert_allclose(state.position_ned_m, np.zeros(3), atol=5e-3)
        self.assertLess(error_m, 5e-3)

    def test_the_gyroscope_can_carry_attitude_between_attitude_samples(self):
        # In this mode the attitude stream is used once, at the start, and the
        # gyroscope carries it through a full revolution. The yaw rate is
        # constant here, so the trapezoidal propagation is exact and the
        # result should match the mode that is handed a fresh attitude at
        # every sample.
        path = Helix(radius_m=20.0, period_s=20.0, climb_rate_mps=1.0)
        propagated, state = fly(path, seconds=20.0, hz=200,
                                mode=AttitudeMode.GYRO_PROPAGATED)
        measured, _ = fly(path, seconds=20.0, hz=200)
        self.assertLess(propagated, 1e-4,
                        f"gyro-propagated flight ended {propagated * 1000:.4f} mm out")
        self.assertAlmostEqual(propagated, measured, places=9)
        self.assertLess(state.quat_norm_error, 1e-12)

    def test_an_attitude_frozen_at_takeoff_would_be_badly_wrong(self):
        # The control for the test above. Without propagation the attitude
        # stays at the heading it had at the start while the aircraft turns
        # through 360 degrees, so the gravity vector is resolved into the
        # wrong axes and the position error is tens of metres. This is what
        # the propagation is preventing, and it is worth measuring rather
        # than assuming.
        path = Helix(radius_m=20.0, period_s=20.0, climb_rate_mps=1.0)
        monitor = Strapdown3D(max_attitude_age_us=60_000_000)
        monitor.apply_attitude(Attitude(0, path.attitude(0.0), AttitudeSource.INERTIAL_ONLY))
        monitor.set_state(0, path.position(0.0), path.velocity(0.0))
        interval = step_us(200)
        state = None
        for index in range(4001):
            t_s = index * interval / 1_000_000
            state = monitor.apply_imu(
                ImuSample(index * interval, path.specific_force(t_s), path.angular_rate(t_s)))
        error_m = float(np.linalg.norm(state.position_ned_m - path.position(20.0)))
        self.assertGreater(error_m, 10.0,
                           f"a frozen attitude only cost {error_m:.3f} m, so the "
                           "propagated case is not being tested against anything")


class ConvergenceTests(unittest.TestCase):
    """How the error behaves as the sample rate rises.

    An integrator that does not improve when given more samples is not
    integrating, it is averaging, and the distinction is invisible at any
    single rate.
    """

    def test_integration_error_falls_about_fourfold_per_doubling(self):
        path = Helix(radius_m=20.0, period_s=20.0, climb_rate_mps=1.0)
        errors = {hz: fly(path, seconds=20.0, hz=hz)[0] for hz in (50, 100, 200)}
        for coarse, fine in ((50, 100), (100, 200)):
            ratio = errors[coarse] / errors[fine]
            self.assertGreater(ratio, 3.5,
                               f"{coarse} Hz to {fine} Hz improved only {ratio:.2f} times "
                               f"({errors[coarse]:.6f} m then {errors[fine]:.6f} m)")
            self.assertLess(ratio, 4.5, f"{coarse} Hz to {fine} Hz improved {ratio:.2f} times, "
                                        "which is faster than second order")
        self.assertLess(errors[200], 0.02)

    def test_differentiating_the_trajectory_is_a_separate_error_source(self):
        # Same path, same rate, same integrator. The only change is that the
        # fixture reconstructs specific force by differencing positions, which
        # is a property of the fixture. Reporting the two together would
        # attribute the fixture's error to this module.
        path = Helix(radius_m=20.0, period_s=20.0, climb_rate_mps=1.0)
        analytic, _ = fly(path, seconds=20.0, hz=100)
        differenced, _ = fly(path, seconds=20.0, hz=100, difference=True)
        self.assertNotAlmostEqual(analytic, differenced, places=6)
        self.assertLess(abs(differenced - analytic), 1.0)


class AdmissibilityTests(unittest.TestCase):
    """When the calculation must refuse to run."""

    def test_without_an_attitude_nothing_is_integrated(self):
        monitor = Strapdown3D()
        monitor.set_state(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        state = monitor.apply_imu(ImuSample(0, LEVEL_REST, STILL))
        self.assertFalse(state.valid)
        self.assertIn(NO_ATTITUDE, state.reason_codes)

    def test_an_attitude_older_than_the_limit_stops_the_calculation(self):
        monitor = Strapdown3D()
        monitor.apply_attitude(Attitude(0, IDENTITY_QUAT, AttitudeSource.INERTIAL_ONLY))
        monitor.set_state(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        monitor.apply_imu(ImuSample(0, LEVEL_REST, STILL))
        state = monitor.apply_imu(ImuSample(300_000, LEVEL_REST, STILL))
        self.assertFalse(state.valid)
        self.assertIn(STALE_ATTITUDE, state.reason_codes)
        self.assertEqual(state.attitude_age_us, 300_000)

    def test_a_gnss_aided_attitude_is_refused_unless_asked_for_in_writing(self):
        # ArduPilot's EKF3 attitude was computed by fusing the same GNSS the
        # monitor is checking. Using it as the independent witness would be
        # circular, so it has to be requested explicitly.
        monitor = Strapdown3D()
        raised = monitor.apply_attitude(
            Attitude(0, IDENTITY_QUAT, AttitudeSource.GNSS_AIDED_FILTER))
        self.assertIn(GNSS_AIDED_ATTITUDE, raised)
        monitor.set_state(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        state = monitor.apply_imu(ImuSample(0, LEVEL_REST, STILL))
        self.assertFalse(state.valid)
        self.assertIn(GNSS_AIDED_ATTITUDE, state.reason_codes)

    def test_the_refusal_is_repeated_on_every_step_not_only_on_arrival(self):
        monitor = Strapdown3D()
        monitor.apply_attitude(Attitude(0, IDENTITY_QUAT, AttitudeSource.GNSS_AIDED_FILTER))
        monitor.set_state(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        for index in range(5):
            state = monitor.apply_imu(ImuSample(index * 10_000, LEVEL_REST, STILL))
            self.assertIn(GNSS_AIDED_ATTITUDE, state.reason_codes)

    def test_an_aided_attitude_runs_when_it_is_asked_for(self):
        monitor = Strapdown3D(allow_gnss_aided_attitude=True)
        self.assertEqual(
            monitor.apply_attitude(
                Attitude(0, IDENTITY_QUAT, AttitudeSource.GNSS_AIDED_FILTER)), ())
        monitor.set_state(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        state = monitor.apply_imu(ImuSample(0, LEVEL_REST, STILL))
        self.assertTrue(state.valid)
        self.assertEqual(state.attitude_source, AttitudeSource.GNSS_AIDED_FILTER)

    def test_an_unknown_attitude_source_is_treated_as_not_independent(self):
        monitor = Strapdown3D()
        self.assertIn(GNSS_AIDED_ATTITUDE,
                      monitor.apply_attitude(Attitude(0, IDENTITY_QUAT)))

    def test_an_invalid_inertial_sample_is_not_integrated(self):
        monitor = Strapdown3D()
        monitor.apply_attitude(Attitude(0, IDENTITY_QUAT, AttitudeSource.INERTIAL_ONLY))
        monitor.set_state(0, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
        monitor.apply_imu(ImuSample(0, LEVEL_REST, STILL))
        state = monitor.apply_imu(
            ImuSample(10_000, [99.0, 99.0, 99.0], STILL, quality=Quality.INVALID))
        self.assertFalse(state.valid)
        self.assertIn(IMU_INVALID, state.reason_codes)
        np.testing.assert_allclose(state.position_ned_m, np.zeros(3), atol=0.0)

    def test_before_the_state_is_anchored_the_sample_is_accepted_but_not_used(self):
        monitor = Strapdown3D()
        monitor.apply_attitude(Attitude(0, IDENTITY_QUAT, AttitudeSource.INERTIAL_ONLY))
        state = monitor.apply_imu(ImuSample(0, LEVEL_REST, STILL))
        self.assertFalse(state.valid)
        self.assertIn(NOT_INITIALISED, state.reason_codes)
        self.assertFalse(monitor.initialised)


class StreamTests(unittest.TestCase):
    def test_future_inputs_are_ineligible(self):
        for mode in AttitudeMode:
            monitor = Strapdown3D(mode)
            monitor.set_state(0, STILL, STILL)
            monitor.apply_attitude(Attitude(20, IDENTITY_QUAT, AttitudeSource.INERTIAL_ONLY))
            self.assertFalse(monitor.apply_imu(ImuSample(10, LEVEL_REST, STILL)).valid)
            monitor.set_state(40, STILL, STILL)
            self.assertFalse(monitor.apply_imu(ImuSample(30, LEVEL_REST, STILL)).valid)

    """Ordering, duplicates, gaps and resets."""

    def test_a_duplicate_sample_is_dropped_rather_than_integrated_twice(self):
        monitor = Strapdown3D()
        monitor.apply_attitude(Attitude(0, IDENTITY_QUAT, AttitudeSource.INERTIAL_ONLY))
        monitor.set_state(0, [0.0, 0.0, 0.0], [10.0, 0.0, 0.0])
        monitor.apply_imu(ImuSample(0, LEVEL_REST, STILL))
        first = monitor.apply_imu(ImuSample(100_000, LEVEL_REST, STILL))
        repeat = monitor.apply_imu(ImuSample(100_000, LEVEL_REST, STILL))
        self.assertFalse(repeat.valid)
        self.assertIn(DUPLICATE_SAMPLE, repeat.reason_codes)
        np.testing.assert_allclose(repeat.position_ned_m, first.position_ned_m, atol=0.0)
        self.assertAlmostEqual(float(first.position_ned_m[0]), 1.0, places=12)

    def test_an_out_of_order_sample_is_refused_loudly(self):
        # Silently sorting a backwards timestamp would splice two time origins
        # into one trajectory, which looks like a jump in position.
        monitor = Strapdown3D()
        monitor.apply_attitude(Attitude(0, IDENTITY_QUAT, AttitudeSource.INERTIAL_ONLY))
        monitor.set_state(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        monitor.apply_imu(ImuSample(100_000, LEVEL_REST, STILL))
        with self.assertRaises(ValueError):
            monitor.apply_imu(ImuSample(50_000, LEVEL_REST, STILL))

    def test_a_backwards_attitude_is_refused_loudly(self):
        monitor = Strapdown3D()
        monitor.apply_attitude(Attitude(100_000, IDENTITY_QUAT, AttitudeSource.INERTIAL_ONLY))
        with self.assertRaises(ValueError):
            monitor.apply_attitude(Attitude(50_000, IDENTITY_QUAT, AttitudeSource.INERTIAL_ONLY))

    def test_a_long_gap_withdraws_the_estimate_instead_of_guessing_across_it(self):
        monitor = Strapdown3D(max_interval_us=100_000)
        monitor.apply_attitude(Attitude(0, IDENTITY_QUAT, AttitudeSource.INERTIAL_ONLY))
        monitor.set_state(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        monitor.apply_imu(ImuSample(0, LEVEL_REST, STILL))
        monitor.apply_attitude(Attitude(500_000, IDENTITY_QUAT, AttitudeSource.INERTIAL_ONLY))
        state = monitor.apply_imu(ImuSample(500_000, LEVEL_REST, STILL))
        self.assertFalse(state.valid)
        self.assertIn(INTERVAL_TOO_LONG, state.reason_codes)
        self.assertFalse(monitor.initialised)

    def test_an_attitude_stamped_ahead_of_the_inertial_sample_is_not_propagated_backwards(self):
        monitor = Strapdown3D(AttitudeMode.GYRO_PROPAGATED)
        monitor.apply_attitude(Attitude(200_000, IDENTITY_QUAT, AttitudeSource.INERTIAL_ONLY))
        monitor.set_state(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        state = monitor.apply_imu(ImuSample(100_000, LEVEL_REST, [0.0, 0.0, 1.0]))
        self.assertIn(ATTITUDE_AHEAD_OF_IMU, state.reason_codes)

    def test_a_filter_reset_breaks_the_pair_of_accelerations_across_it(self):
        # The attitudes either side of a reset are not continuous, so the two
        # accelerations must not be joined by a straight line.
        monitor = Strapdown3D()
        monitor.apply_attitude(Attitude(0, IDENTITY_QUAT, AttitudeSource.INERTIAL_ONLY))
        monitor.set_state(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        monitor.apply_imu(ImuSample(0, LEVEL_REST, STILL))
        monitor.apply_attitude(
            Attitude(10_000, IDENTITY_QUAT, AttitudeSource.INERTIAL_ONLY, reset_count=1))
        state = monitor.apply_imu(ImuSample(10_000, LEVEL_REST, STILL))
        self.assertIn(ATTITUDE_RESET, state.reason_codes)
        self.assertFalse(state.valid)
        self.assertFalse(monitor.initialised)
        self.assertEqual(state.attitude_reset_count, 1)

    def test_the_first_step_after_anchoring_elsewhere_says_it_is_one_sided(self):
        monitor = Strapdown3D()
        monitor.apply_attitude(Attitude(0, IDENTITY_QUAT, AttitudeSource.INERTIAL_ONLY))
        monitor.apply_imu(ImuSample(0, LEVEL_REST, STILL))
        monitor.set_state(5_000, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        state = monitor.apply_imu(ImuSample(10_000, LEVEL_REST, STILL))
        self.assertTrue(state.valid)
        self.assertIn(SINGLE_SIDED_STEP, state.reason_codes)

    def test_reset_returns_the_object_to_its_initial_condition(self):
        monitor = Strapdown3D()
        monitor.apply_attitude(Attitude(0, IDENTITY_QUAT, AttitudeSource.INERTIAL_ONLY))
        monitor.set_state(0, [1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
        monitor.apply_imu(ImuSample(0, LEVEL_REST, STILL))
        monitor.reset()
        self.assertFalse(monitor.initialised)
        np.testing.assert_allclose(monitor.position_ned_m, np.zeros(3), atol=0.0)
        state = monitor.apply_imu(ImuSample(50_000, LEVEL_REST, STILL))
        self.assertIn(NO_ATTITUDE, state.reason_codes)


class BoundaryTests(unittest.TestCase):
    """No GNSS and no scoring-side truth may reach this module."""

    def test_a_gnss_fix_is_not_an_inertial_input(self):
        monitor = Strapdown3D()
        with self.assertRaises(TypeError):
            monitor.apply_imu(GnssFix(0, [1.0, 2.0, 3.0]))

    def test_an_evaluation_record_cannot_be_fed_to_the_calculation(self):
        monitor = Strapdown3D()
        with self.assertRaises(TruthLeak):
            monitor.apply_imu(Evaluation(run_id="r1", event_label="step"))
        with self.assertRaises(TruthLeak):
            monitor.apply_attitude(Evaluation(run_id="r1", event_label="step"))

    def test_the_reported_state_cannot_be_edited_in_place(self):
        # A later stage reads these arrays. If a consumer could write to one,
        # a monitor could rewrite the evidence it is judged on.
        state = run_static(0.1)
        for array in (state.position_ned_m, state.velocity_ned_m_s,
                      state.acceleration_ned_mps2, state.q_body_to_ned_wxyz):
            self.assertFalse(array.flags.writeable)
            self.assertIsNone(array.base)

    def test_the_attitude_actually_used_is_reported(self):
        q = euler_to_quat(0.0, math.radians(3.0), math.radians(45.0))
        state = run_static(0.1, quaternion=q)
        self.assertLess(quat_angle_between(state.q_body_to_ned_wxyz, q), 1e-12)
        self.assertEqual(state.attitude_source, AttitudeSource.INERTIAL_ONLY)


if __name__ == "__main__":
    unittest.main()
