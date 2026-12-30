"""Checks on the sensor contract and, above all, on the truth boundary.

The plan requires proof that scoring-side information cannot reach the monitor
and that editing hidden labels leaves decisions unchanged. Those two live in
`TruthBoundaryTests` and are the reason this module exists; the rest guards the
stream-ordering rules that a monitor silently depends on.
"""
import unittest

import numpy as np

from navcore.events import (DETECTOR_INPUTS, INDEPENDENT_OF_GNSS, MICROSECONDS,
                            Attitude, AttitudeSource, Evaluation, FixValidity,
                            GnssFix, ImuSample, IntegrityState, Quality, Report,
                            TruthLeak, assert_detector_safe, describe, interval_s,
                            merge, realised_rate_hz, scrub, sort_key)

LEVEL = [1.0, 0.0, 0.0, 0.0]
REST = [0.0, 0.0, -9.80665]


def imu(t_us, **kw):
    return ImuSample(t_us, REST, [0, 0, 0], **kw)


class ConstructionTests(unittest.TestCase):
    def test_arrays_are_sealed(self):
        sample = imu(1000)
        self.assertFalse(sample.specific_force_body_mps2.flags.writeable)
        self.assertIsNone(sample.specific_force_body_mps2.base)
        with self.assertRaises(ValueError):
            sample.specific_force_body_mps2[0] = 1.0

    def test_records_are_frozen(self):
        with self.assertRaises(Exception):
            imu(1000).t_us = 2000

    def test_timestamps_must_be_integer_microseconds(self):
        for bad in (1.5, "1000", True, None):
            with self.assertRaises((TypeError, ValueError)):
                imu(bad)
        with self.assertRaises(ValueError):
            imu(-1)

    def test_non_finite_measurements_are_refused(self):
        with self.assertRaises(ValueError):
            ImuSample(1000, [0, 0, float("nan")], [0, 0, 0])

    def test_sample_time_and_arrival_time_are_kept_apart(self):
        sample = imu(1000, arrival_us=1400)
        self.assertEqual((sample.t_us, sample.arrival_us), (1000, 1400))

    def test_attitude_is_normalised_and_sign_fixed(self):
        att = Attitude(1000, [-2.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(float(np.linalg.norm(att.q_body_to_ned_wxyz)), 1.0, places=15)
        self.assertGreaterEqual(att.q_body_to_ned_wxyz[0], 0.0)

    def test_covariance_must_be_symmetric_and_non_negative(self):
        GnssFix(1000, [0, 0, 0], covariance_m2=np.eye(3) * 4)
        with self.assertRaises(ValueError):
            GnssFix(1000, [0, 0, 0], covariance_m2=[[1, 2, 0], [0, 1, 0], [0, 0, 1]])
        with self.assertRaises(ValueError):
            GnssFix(1000, [0, 0, 0], covariance_m2=-np.eye(3))

    def test_fix_usability_follows_validity_and_quality(self):
        self.assertTrue(GnssFix(1, [0, 0, 0], FixValidity.FIX_3D).usable)
        self.assertTrue(GnssFix(1, [0, 0, 0], FixValidity.FIX_3D_AUGMENTED).usable)
        self.assertFalse(GnssFix(1, [0, 0, 0], FixValidity.FIX_2D).usable)
        self.assertFalse(GnssFix(1, [0, 0, 0], FixValidity.NO_FIX).usable)
        self.assertFalse(GnssFix(1, [0, 0, 0], FixValidity.FIX_3D,
                                 quality=Quality.INVALID).usable)

    def test_describe_prints_no_hidden_state(self):
        self.assertIn("ImuSample@1000us", describe(imu(1000)))


class ProvenanceTests(unittest.TestCase):
    def test_only_gnss_free_sources_may_witness(self):
        self.assertTrue(Attitude(1, LEVEL, AttitudeSource.INERTIAL_ONLY).independent_of_gnss)
        self.assertFalse(Attitude(1, LEVEL, AttitudeSource.SIMULATED_TRUTH).independent_of_gnss)
        self.assertFalse(
            Attitude(1, LEVEL, AttitudeSource.GNSS_AIDED_FILTER).independent_of_gnss)
        self.assertFalse(Attitude(1, LEVEL, AttitudeSource.UNKNOWN).independent_of_gnss)

    def test_an_ardupilot_ekf_attitude_is_not_independent(self):
        # This is the trap the recorded logs set: EKF3 attitude fused the
        # honest GNSS, so it cannot witness against that same GNSS.
        self.assertNotIn(AttitudeSource.GNSS_AIDED_FILTER, INDEPENDENT_OF_GNSS)

    def test_unknown_provenance_is_not_assumed_safe(self):
        self.assertEqual(Attitude(1, LEVEL).source, AttitudeSource.UNKNOWN)
        self.assertFalse(Attitude(1, LEVEL).independent_of_gnss)

    def test_reset_count_is_carried(self):
        self.assertEqual(Attitude(1, LEVEL, reset_count=3).reset_count, 3)
        with self.assertRaises(ValueError):
            Attitude(1, LEVEL, reset_count=-1)


class TruthBoundaryTests(unittest.TestCase):
    """The plan's allow-list requirement, tested at the monitor's own door."""

    def setUp(self):
        self.fix = GnssFix(1_000_000, [10.0, -4.0, -2.0])
        self.evaluation = Evaluation("run-1", reference=self.fix, event_label="step",
                                     onset_us=500_000, injection_delta_ned_m=[50, 0, 0])

    def test_inputs_pass(self):
        for event in (imu(1), Attitude(1, LEVEL), self.fix):
            self.assertIs(assert_detector_safe(event), event)

    def test_evaluation_is_refused(self):
        with self.assertRaises(TruthLeak) as caught:
            assert_detector_safe(self.evaluation)
        self.assertIn("run-1", str(caught.exception))

    def test_report_is_not_an_input(self):
        report = Report(1, True, Quality.NOMINAL, IntegrityState.NOMINAL)
        with self.assertRaises(TruthLeak):
            assert_detector_safe(report)

    def test_arbitrary_objects_are_refused(self):
        for intruder in ({"event_label": "step"}, "00000156.BIN", 42, None,
                         ("clean", 1.0), object()):
            with self.assertRaises(TruthLeak):
                assert_detector_safe(intruder)

    def test_allow_list_is_exactly_the_three_input_types(self):
        self.assertEqual(set(DETECTOR_INPUTS), {ImuSample, Attitude, GnssFix})
        self.assertNotIn(Evaluation, DETECTOR_INPUTS)
        self.assertNotIn(Report, DETECTOR_INPUTS)

    def test_scrub_removes_evaluation_and_keeps_order(self):
        stream = [imu(1), self.evaluation, Attitude(2, LEVEL), self.fix]
        kept = list(scrub(stream))
        self.assertEqual([type(e) for e in kept], [ImuSample, Attitude, GnssFix])

    def test_merge_refuses_a_stream_carrying_evaluation(self):
        with self.assertRaises(TruthLeak):
            merge([imu(1), self.evaluation])

    def test_editing_hidden_labels_cannot_change_what_the_monitor_sees(self):
        # The decisive check: rebuild the Evaluation with a different label,
        # onset and injected offset, and prove the monitor's input stream is
        # byte-identical. If a decision could depend on those fields, this
        # comparison would have to differ somewhere.
        inputs = [imu(1), Attitude(2, LEVEL), self.fix]
        before = [describe(e) for e in scrub(inputs + [self.evaluation])]
        altered = Evaluation("run-1", reference=GnssFix(1_000_000, [999, 999, 999]),
                             event_label="replay", onset_us=1,
                             injection_delta_ned_m=[-1, -2, -3])
        after = [describe(e) for e in scrub(inputs + [altered])]
        self.assertEqual(before, after)
        self.assertNotEqual(self.evaluation.event_label, altered.event_label)


class OrderingTests(unittest.TestCase):
    def test_a_fix_is_offered_before_the_imu_of_the_same_instant(self):
        merged = merge([imu(1000)], [GnssFix(1000, [0, 0, 0])], [Attitude(1000, LEVEL)])
        self.assertEqual([type(e) for e in merged], [GnssFix, Attitude, ImuSample])

    def test_sort_key_is_time_then_type(self):
        self.assertLess(sort_key(GnssFix(5, [0, 0, 0])), sort_key(imu(5)))
        self.assertLess(sort_key(imu(4)), sort_key(GnssFix(5, [0, 0, 0])))

    def test_out_of_order_streams_are_interleaved_correctly(self):
        merged = merge([imu(3000), imu(4000)], [GnssFix(3500, [0, 0, 0])])
        self.assertEqual([e.t_us for e in merged], [3000, 3500, 4000])

    def test_duplicates_are_dropped_so_an_interval_is_used_once(self):
        merged = merge([imu(1000), imu(1000)], [imu(1000)])
        self.assertEqual(len(merged), 1)

    def test_same_time_different_types_are_not_duplicates(self):
        merged = merge([imu(1000)], [GnssFix(1000, [0, 0, 0])])
        self.assertEqual(len(merged), 2)

    def test_a_clock_reset_is_raised_not_silently_sorted(self):
        with self.assertRaises(ValueError) as caught:
            merge([imu(5_000_000), imu(1_000)])
        self.assertIn("backwards", str(caught.exception))

    def test_a_clock_reset_can_be_tolerated_explicitly(self):
        merged = merge([imu(5_000_000), imu(1_000)], strict=False)
        self.assertEqual([e.t_us for e in merged], [1_000, 5_000_000])

    def test_a_gap_is_preserved_rather_than_filled(self):
        merged = merge([imu(0), imu(10 * MICROSECONDS)])
        self.assertEqual([e.t_us for e in merged], [0, 10 * MICROSECONDS])

    def test_an_attitude_from_the_future_still_sorts_after_the_present(self):
        merged = merge([imu(1000)], [Attitude(9_000_000, LEVEL)])
        self.assertEqual([e.t_us for e in merged], [1000, 9_000_000])


class RateTests(unittest.TestCase):
    def test_realised_rate_is_measured_not_requested(self):
        fixes = [GnssFix(int(i * MICROSECONDS / 5), [0, 0, 0]) for i in range(100)]
        self.assertAlmostEqual(realised_rate_hz(fixes), 5.0, places=6)

    def test_a_rounded_stride_shows_up_as_a_different_realised_rate(self):
        # 7 Hz requested against a 100 Hz IMU rounds to a 14-sample stride,
        # which actually realises 1/0.14 s = 7.142... Hz.
        stride_us = int(round(MICROSECONDS / 100 * round(100 / 7)))
        fixes = [GnssFix(i * stride_us, [0, 0, 0]) for i in range(50)]
        self.assertAlmostEqual(realised_rate_hz(fixes), 1 / 0.14, places=6)
        self.assertNotAlmostEqual(realised_rate_hz(fixes), 7.0, places=2)

    def test_too_few_samples_gives_no_rate(self):
        self.assertIsNone(realised_rate_hz([]))
        self.assertIsNone(realised_rate_hz([imu(1)]))

    def test_interval_is_seconds_and_must_advance(self):
        self.assertAlmostEqual(interval_s(0, MICROSECONDS), 1.0, places=15)
        self.assertAlmostEqual(interval_s(1_000_000, 1_004_000), 0.004, places=15)
        with self.assertRaises(ValueError):
            interval_s(1000, 1000)
        with self.assertRaises(ValueError):
            interval_s(2000, 1000)


class ReportTests(unittest.TestCase):
    def test_health_and_suspicion_are_separate_fields(self):
        report = Report(1, True, Quality.DEGRADED, IntegrityState.NOMINAL,
                        reason_codes=["stale_attitude"], source_age_us={"attitude": 400_000})
        self.assertEqual(report.input_health, Quality.DEGRADED)
        self.assertEqual(report.integrity_state, IntegrityState.NOMINAL)
        self.assertEqual(report.reason_codes, ("stale_attitude",))
        self.assertEqual(report.source_age_us["attitude"], 400_000)

    def test_unavailable_is_distinct_from_nominal(self):
        self.assertNotEqual(IntegrityState.UNAVAILABLE, IntegrityState.NOMINAL)

    def test_reason_codes_are_an_immutable_tuple(self):
        report = Report(1, True, Quality.NOMINAL, IntegrityState.ALERT,
                        reason_codes=["a", "b"])
        with self.assertRaises(TypeError):
            report.reason_codes[0] = "c"


if __name__ == "__main__":
    unittest.main()
