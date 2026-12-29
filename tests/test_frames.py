"""Numerical checks on the frame and rotation conventions.

These are the conventions every later stage depends on. A sign error here
produces plausible output and a kilometre of position error a minute later,
so each convention is pinned against a value derived independently of the
implementation.
"""
import math
import unittest

import numpy as np

from navcore.frames import (G_MPS2, GRAVITY_NED, IDENTITY_QUAT, LocalTangent,
                            MAX_TANGENT_RANGE_M, as_vector, euler_to_quat,
                            nav_to_specific_force, quat_angle_between, quat_conjugate,
                            quat_integrate, quat_multiply, quat_normalize,
                            quat_to_euler, quat_to_rotation, rotation_to_quat,
                            specific_force_to_nav)


class ConventionTests(unittest.TestCase):
    def test_gravity_points_down_and_is_frozen(self):
        self.assertEqual(list(GRAVITY_NED), [0.0, 0.0, G_MPS2])
        with self.assertRaises(ValueError):
            GRAVITY_NED[0] = 1.0

    def test_level_rest_reads_minus_g_on_the_down_axis(self):
        f = nav_to_specific_force(IDENTITY_QUAT, [0, 0, 0])
        np.testing.assert_allclose(f, [0, 0, -G_MPS2], atol=1e-12)

    def test_specific_force_round_trip_is_zero_acceleration(self):
        a = specific_force_to_nav(IDENTITY_QUAT, [0, 0, -G_MPS2])
        np.testing.assert_allclose(a, [0, 0, 0], atol=1e-12)

    def test_a_one_degree_tilt_creates_the_expected_phantom_acceleration(self):
        # The plan's figure: a constant one-degree attitude error at rest
        # produces about 0.171 m/s^2 of horizontal acceleration.
        tilted = euler_to_quat(0.0, math.radians(1.0), 0.0)
        a = specific_force_to_nav(tilted, nav_to_specific_force(IDENTITY_QUAT, [0, 0, 0]))
        self.assertAlmostEqual(math.hypot(a[0], a[1]), G_MPS2 * math.sin(math.radians(1)), places=9)
        self.assertAlmostEqual(math.hypot(a[0], a[1]), 0.171, places=3)

    def test_yaw_error_at_level_rest_creates_none(self):
        yawed = euler_to_quat(0.0, 0.0, math.radians(30.0))
        a = specific_force_to_nav(yawed, nav_to_specific_force(IDENTITY_QUAT, [0, 0, 0]))
        np.testing.assert_allclose(a, [0, 0, 0], atol=1e-12)

    def test_climb_is_negative_down(self):
        # Accelerating upward at 1 m/s^2 means a_ned = [0, 0, -1].
        f = nav_to_specific_force(IDENTITY_QUAT, [0, 0, -1.0])
        self.assertAlmostEqual(f[2], -(G_MPS2 + 1.0), places=12)


class QuaternionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261229)
        self.samples = [quat_normalize(rng.normal(size=4)) for _ in range(64)]

    def test_normalisation_fixes_the_sign(self):
        q = quat_normalize([-1.0, 0.0, 0.0, 0.0])
        self.assertGreaterEqual(q[0], 0.0)

    def test_q_and_minus_q_are_the_same_rotation(self):
        for q in self.samples:
            np.testing.assert_allclose(quat_to_rotation(q), quat_to_rotation(-q), atol=1e-12)
            self.assertAlmostEqual(quat_angle_between(q, -q), 0.0, places=14)
            self.assertAlmostEqual(quat_angle_between(q, q), 0.0, places=14)

    def test_rotation_round_trip(self):
        for q in self.samples:
            np.testing.assert_allclose(rotation_to_quat(quat_to_rotation(q)), q, atol=1e-10)

    def test_rotation_matrices_are_orthonormal(self):
        for q in self.samples:
            R = quat_to_rotation(q)
            np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=12)

    def test_shepperd_branch_survives_a_half_turn(self):
        # The naive formula loses all precision here; this is why the branch exists.
        for axis in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]):
            unit = np.array(axis, float) / np.linalg.norm(axis)
            half = quat_normalize(np.concatenate(([math.cos(math.pi / 2)],
                                                  unit * math.sin(math.pi / 2))))
            np.testing.assert_allclose(rotation_to_quat(quat_to_rotation(half)),
                                       half, atol=1e-8)

    def test_conjugate_undoes_the_rotation(self):
        for q in self.samples[:8]:
            np.testing.assert_allclose(quat_multiply(q, quat_conjugate(q)),
                                       [1, 0, 0, 0], atol=1e-12)

    def test_integration_of_zero_rate_changes_nothing(self):
        q = self.samples[0]
        np.testing.assert_allclose(quat_integrate(q, [0, 0, 0], 1.0), q, atol=1e-15)

    def test_integration_matches_a_closed_form_rotation(self):
        # Spin about body z at 1 rad/s for pi/2 s: exactly 90 degrees of yaw.
        result = quat_integrate(IDENTITY_QUAT, [0, 0, 1.0], math.pi / 2)
        self.assertAlmostEqual(quat_to_euler(result)[2], math.pi / 2, places=12)

    def test_integration_stays_on_the_unit_sphere_over_many_steps(self):
        q = IDENTITY_QUAT
        for _ in range(20_000):
            q = quat_integrate(q, [0.3, -0.2, 0.5], 1 / 400)
        self.assertAlmostEqual(float(np.linalg.norm(q)), 1.0, places=12)

    def test_splitting_a_step_gives_the_same_attitude(self):
        whole = quat_integrate(IDENTITY_QUAT, [0.1, 0.2, -0.3], 0.5)
        half = quat_integrate(IDENTITY_QUAT, [0.1, 0.2, -0.3], 0.25)
        split = quat_integrate(half, [0.1, 0.2, -0.3], 0.25)
        self.assertLess(quat_angle_between(whole, split), 1e-12)

    def test_euler_round_trip(self):
        for roll, pitch, yaw in [(0.1, -0.2, 2.9), (-1.2, 0.8, -0.4), (0, 0, 0)]:
            back = quat_to_euler(euler_to_quat(roll, pitch, yaw))
            for produced, expected in zip(back, (roll, pitch, yaw)):
                self.assertAlmostEqual(produced, expected, places=10)

    def test_degenerate_quaternion_is_refused(self):
        for bad in ([0, 0, 0, 0], [1, 2, 3], [float("nan"), 0, 0, 0]):
            with self.assertRaises(ValueError):
                quat_normalize(bad)


class VectorTests(unittest.TestCase):
    def test_result_is_sealed_against_mutation_through_its_base(self):
        v = as_vector([1, 2, 3], 3, "v")
        self.assertFalse(v.flags.writeable)
        self.assertIsNone(v.base)          # nothing to reach through
        with self.assertRaises(ValueError):
            v[0] = 9

    def test_caller_array_is_copied_not_captured(self):
        source = np.array([1.0, 2.0, 3.0])
        v = as_vector(source, 3, "v")
        source[0] = 99.0
        self.assertEqual(v[0], 1.0)

    def test_wrong_length_and_non_finite_are_refused(self):
        with self.assertRaises(ValueError):
            as_vector([1, 2], 3, "v")
        with self.assertRaises(ValueError):
            as_vector([1, 2, float("inf")], 3, "v")


class TangentTests(unittest.TestCase):
    def setUp(self):
        self.plane = LocalTangent(12.9716, 79.1588, 220.0)   # Vellore, approximately

    def test_origin_maps_to_zero(self):
        np.testing.assert_allclose(self.plane.to_ned(12.9716, 79.1588, 220.0),
                                   [0, 0, 0], atol=1e-9)

    def test_north_and_east_have_the_right_sign(self):
        north = self.plane.to_ned(12.9816, 79.1588, 220.0)
        self.assertGreater(north[0], 0)
        self.assertAlmostEqual(north[1], 0.0, places=6)
        east = self.plane.to_ned(12.9716, 79.1688, 220.0)
        self.assertGreater(east[1], 0)

    def test_climbing_gives_negative_down(self):
        self.assertAlmostEqual(self.plane.to_ned(12.9716, 79.1588, 320.0)[2], -100.0, places=6)

    def test_scale_is_latitude_dependent(self):
        # A degree of longitude is much shorter near the pole than at Vellore.
        here = LocalTangent(12.9716, 79.1588).to_ned(12.9716, 79.2588)[1]
        far_north = LocalTangent(70.0, 79.1588).to_ned(70.0, 79.2588)[1]
        self.assertGreater(here, far_north * 2)

    def test_a_degree_of_latitude_is_about_111_km(self):
        north = LocalTangent(0.0, 0.0).to_ned(0.25, 0.0)[0]
        self.assertAlmostEqual(north / 0.25, 110574, delta=200)

    def test_longitude_wrap_is_handled(self):
        plane = LocalTangent(0.0, 179.99)
        east = plane.to_ned(0.0, -179.99)[1]
        self.assertAlmostEqual(east, 0.02 * 111319.49, delta=50)

    def test_far_points_are_refused_rather_than_approximated(self):
        with self.assertRaises(ValueError):
            self.plane.to_ned(12.9716 + 10.0, 79.1588)

    def test_range_limit_is_the_documented_one(self):
        self.assertEqual(MAX_TANGENT_RANGE_M, 50_000.0)

    def test_origin_cannot_drift(self):
        with self.assertRaises(AttributeError):
            self.plane.latitude_deg = 0.0

    def test_invalid_origin_is_refused(self):
        for bad in ((91.0, 0.0), (0.0, 181.0), (float("nan"), 0.0)):
            with self.assertRaises(ValueError):
                LocalTangent(*bad)


if __name__ == "__main__":
    unittest.main()
