"""Tests for the receive-only live capture.

The property worth most here is the negative one. `AGENTS.md` requires that a
live telemetry path never transmits, and a test that merely checks the capture
does not call a send helper proves nothing about the helpers it does not know
about. So the seal is tested directly: every outbound path on a stand-in
connection must raise, including the ones `pymavlink` reaches through when a
caller uses the convenient `*_send` wrappers.

The rest covers what the report is for -- whether the inputs the offline scorer
needs are on the link, at what rate, and with what gap -- and the rule that
position never reaches the report.
"""
import json
import unittest

from tools import live_capture as lc


class Message:
    def __init__(self, kind, **fields):
        self._kind = kind
        self.__dict__.update(fields)

    def get_type(self):
        return self._kind

    def get_fieldnames(self):
        return [k for k in self.__dict__ if not k.startswith("_")]


class Mav:
    """Stands in for `link.mav`, whose `send` every `*_send` helper reaches."""

    def __init__(self, link):
        self._link = link

    def send(self, message):
        self._link.write(b"payload")

    def request_data_stream_send(self, *_args, **_kwargs):
        self.send(Message("REQUEST_DATA_STREAM"))

    def heartbeat_send(self, *_args, **_kwargs):
        self.send(Message("HEARTBEAT"))


class Transport:
    def __init__(self):
        self.written = []

    def write(self, payload):
        self.written.append(payload)

    def sendto(self, payload, _address):
        self.written.append(payload)


class Link:
    """A connection that yields a scripted sequence and records any send."""

    def __init__(self, script=()):
        self._script = list(script)
        self._index = 0
        self.port = Transport()
        self.mav = Mav(self)
        self.transmitted = []
        self.closed = False

    def write(self, payload):
        self.transmitted.append(payload)
        self.port.write(payload)

    def recv_match(self, blocking=False, timeout=None, type=None):
        if self._index >= len(self._script):
            return None
        item = self._script[self._index]
        self._index += 1
        return item

    def close(self):
        self.closed = True


class Clock:
    """Advances a fixed step per reading, so rates are exact.

    `capture` reads the clock twice per message, so the arrival spacing is twice
    the step and the measured rate is `1 / (2 * step)`.
    """

    def __init__(self, step=0.1):
        self.step = step
        self.now = 0.0

    def __call__(self):
        value = self.now
        self.now += self.step
        return value


def heartbeats(count, kind="HEARTBEAT", **fields):
    return [Message(kind, **fields) for _ in range(count)]


class SealTests(unittest.TestCase):
    """Nothing may leave. Every route out has to be closed, not just the first."""

    def setUp(self):
        self.link = lc.seal(Link())

    def test_a_direct_write_raises(self):
        with self.assertRaises(lc.TransmissionBlocked):
            self.link.write(b"x")

    def test_a_transport_write_raises(self):
        with self.assertRaises(lc.TransmissionBlocked):
            self.link.port.write(b"x")

    def test_a_datagram_send_raises(self):
        with self.assertRaises(lc.TransmissionBlocked):
            self.link.port.sendto(b"x", ("127.0.0.1", 14550))

    def test_a_mav_send_raises(self):
        with self.assertRaises(lc.TransmissionBlocked):
            self.link.mav.send(Message("HEARTBEAT"))

    def test_a_stream_request_helper_raises(self):
        """The usual way to start telemetry. It must not reach the vehicle."""
        with self.assertRaises(lc.TransmissionBlocked):
            self.link.mav.request_data_stream_send(1, 1, 0, 4, 1)

    def test_a_heartbeat_helper_raises(self):
        with self.assertRaises(lc.TransmissionBlocked):
            self.link.mav.heartbeat_send(2, 3, 0, 0, 0)

    def test_nothing_reached_the_transport(self):
        for attempt in (lambda: self.link.write(b"x"),
                        lambda: self.link.mav.heartbeat_send(2, 3, 0, 0, 0)):
            with self.assertRaises(lc.TransmissionBlocked):
                attempt()
        self.assertEqual(self.link.port.written, [])
        self.assertEqual(self.link.transmitted, [])

    def test_seal_returns_the_same_connection(self):
        link = Link()
        self.assertIs(lc.seal(link), link)

    def test_a_connection_without_a_transport_is_still_sealed(self):
        bare = Link()
        bare.port = None
        lc.seal(bare)
        with self.assertRaises(lc.TransmissionBlocked):
            bare.write(b"x")


class CaptureTests(unittest.TestCase):
    """What the report says about a link whose contents are known."""

    def test_capture_seals_the_link_it_is_given(self):
        link = Link(heartbeats(3))
        lc.capture(link, seconds=1.0, clock=Clock())
        with self.assertRaises(lc.TransmissionBlocked):
            link.write(b"x")

    def test_messages_and_types_are_counted(self):
        script = heartbeats(4) + [Message("SYS_STATUS", load=100)]
        report = lc.capture(Link(script), seconds=5.0, clock=Clock())
        self.assertEqual(report["messages"], 5)
        self.assertEqual(report["message_types"], 2)
        self.assertEqual(report["streams"]["HEARTBEAT"]["messages"], 4)

    def test_the_rate_is_measured_from_arrival_not_requested(self):
        """Two readings per message, so a 0.1 s step gives 0.2 s spacing: 5 Hz."""
        report = lc.capture(Link(heartbeats(11)), seconds=100.0, clock=Clock(0.1))
        self.assertAlmostEqual(report["streams"]["HEARTBEAT"]["rate_hz"], 5.0,
                               places=3)

    def test_a_single_message_reports_no_rate(self):
        report = lc.capture(Link(heartbeats(1)), seconds=5.0, clock=Clock())
        self.assertIsNone(report["streams"]["HEARTBEAT"]["rate_hz"])

    def test_bad_data_is_counted_and_not_treated_as_a_stream(self):
        script = [Message("BAD_DATA"), Message("BAD_DATA")] + heartbeats(2)
        report = lc.capture(Link(script), seconds=10.0, clock=Clock())
        self.assertEqual(report["streams"]["BAD_DATA"]["messages"], 2)
        self.assertNotIn("BAD_DATA", report["required_inputs"])

    def test_a_silent_link_ends_the_capture_rather_than_waiting(self):
        report = lc.capture(Link([]), seconds=1000.0, clock=Clock(1.0),
                            stall_timeout_s=3.0)
        self.assertEqual(report["messages"], 0)
        self.assertLess(report["seconds_listened"], 1000.0)

    def test_a_non_positive_duration_is_refused(self):
        with self.assertRaises(ValueError):
            lc.capture(Link(), seconds=0.0)


class ReadinessTests(unittest.TestCase):
    """Whether the live link carries what the offline scorer depends on."""

    def test_a_bare_heartbeat_link_is_not_ready(self):
        report = lc.capture(Link(heartbeats(5)), seconds=10.0, clock=Clock())
        self.assertFalse(report["ready"])
        for need in lc.REQUIRED_INPUTS:
            self.assertIsNone(report["required_inputs"][need]["satisfied_by"])

    @staticmethod
    def fast_link(count=80, gps="GPS_RAW_INT", imu="RAW_IMU"):
        script = []
        for _ in range(count):
            script.append(Message(gps, fix_type=3, satellites_visible=14,
                                  lat=123456789, lon=987654321, vel=400, cog=9000))
            script.append(Message(imu, xacc=1, yacc=2, zacc=-980,
                                  xgyro=0, ygyro=0, zgyro=0,
                                  xmag=200, ymag=0, zmag=400))
        return script

    def test_position_and_inertial_above_the_floor_are_ready(self):
        report = lc.capture(Link(self.fast_link()), seconds=30.0,
                            clock=Clock(0.005))
        self.assertTrue(report["ready"])
        self.assertEqual(report["required_inputs"]["position"]["satisfied_by"],
                         ["GPS_RAW_INT"])
        self.assertEqual(report["required_inputs"]["compass"]["satisfied_by"],
                         ["RAW_IMU"])

    def test_the_second_receiver_satisfies_position(self):
        """Which GPS instance a board streams is not stable across this card."""
        report = lc.capture(Link(self.fast_link(gps="GPS2_RAW")), seconds=30.0,
                            clock=Clock(0.005))
        self.assertEqual(report["required_inputs"]["position"]["satisfied_by"],
                         ["GPS2_RAW"])
        self.assertTrue(report["ready"])

    def test_an_alternative_inertial_message_satisfies_the_same_need(self):
        report = lc.capture(Link(self.fast_link(imu="SCALED_IMU2")), seconds=30.0,
                            clock=Clock(0.005))
        self.assertEqual(report["required_inputs"]["inertial"]["satisfied_by"],
                         ["SCALED_IMU2"])

    def test_fix_status_and_satellites_are_summarised(self):
        script = [Message("GPS_RAW_INT", fix_type=3, satellites_visible=12,
                          lat=1, lon=2) for _ in range(3)]
        script += [Message("GPS_RAW_INT", fix_type=2, satellites_visible=5,
                           lat=1, lon=2)]
        report = lc.capture(Link(script), seconds=30.0, clock=Clock())
        self.assertEqual(report["gnss"]["fix_type_counts"], {"2": 1, "3": 3})
        self.assertEqual(report["gnss"]["median_satellites"], 12)

    def test_fix_status_is_read_from_the_second_receiver_too(self):
        """The live board streams GPS2_RAW and no GPS_RAW_INT at all."""
        script = [Message("GPS2_RAW", fix_type=3, satellites_visible=18,
                          lat=1, lon=2) for _ in range(5)]
        report = lc.capture(Link(script), seconds=30.0, clock=Clock())
        self.assertEqual(report["gnss"]["fix_type_counts"], {"3": 5})
        self.assertEqual(report["gnss"]["median_satellites"], 18)


class ProvenanceTests(unittest.TestCase):
    """A filter that consumed the GNSS cannot be the witness against it."""

    @staticmethod
    def aided(count=80):
        script = []
        for _ in range(count):
            script.append(Message("GLOBAL_POSITION_INT", lat=1, lon=2,
                                  vx=100, vy=0, vz=0))
            script.append(Message("LOCAL_POSITION_NED", x=1.0, y=2.0, z=-3.0,
                                  vx=1.0, vy=0.0, vz=0.0))
        return script

    def test_a_filtered_position_does_not_satisfy_position(self):
        report = lc.capture(Link(self.aided()), seconds=30.0, clock=Clock(0.005))
        self.assertIsNone(report["required_inputs"]["position"]["satisfied_by"])
        self.assertIsNone(
            report["required_inputs"]["receiver_velocity"]["satisfied_by"])
        self.assertFalse(report["ready"])

    def test_a_filtered_stream_is_reported_as_present_and_refused(self):
        """Silence would leave a reader to notice the provenance themselves."""
        report = lc.capture(Link(self.aided()), seconds=30.0, clock=Clock(0.005))
        refused = report["present_but_inadmissible"]["streams"]
        self.assertIn("GLOBAL_POSITION_INT", refused)
        self.assertIn("LOCAL_POSITION_NED", refused)
        self.assertIn("consumed the GNSS under test",
                      report["present_but_inadmissible"]["reason"])

    def test_a_raw_receiver_is_not_listed_as_inadmissible(self):
        report = lc.capture(Link(ReadinessTests.fast_link()), seconds=30.0,
                            clock=Clock(0.005))
        self.assertNotIn("GPS_RAW_INT",
                         report["present_but_inadmissible"]["streams"])


class RateFloorTests(unittest.TestCase):
    """Presence is not readiness. A two-second window needs samples in it."""

    def test_a_stream_below_the_floor_is_not_ready(self):
        report = lc.capture(Link(ReadinessTests.fast_link()), seconds=300.0,
                            clock=Clock(0.25))
        self.assertFalse(report["ready"])
        entry = report["required_inputs"]["inertial"]
        self.assertIsNotNone(entry["satisfied_by"])
        self.assertFalse(entry["meets_rate_floor"])

    def test_the_shortfall_is_quantified(self):
        report = lc.capture(Link(ReadinessTests.fast_link()), seconds=300.0,
                            clock=Clock(0.25))
        entry = report["required_inputs"]["position"]
        # The script alternates two types, so consecutive fixes are four clock
        # readings apart: 4 * 0.25 s is 1 Hz against a 10 Hz floor.
        self.assertAlmostEqual(entry["rate_hz"], 1.0, places=2)
        self.assertAlmostEqual(entry["shortfall_factor"], 10.0, places=1)

    def test_no_shortfall_is_reported_when_the_floor_is_met(self):
        report = lc.capture(Link(ReadinessTests.fast_link()), seconds=30.0,
                            clock=Clock(0.005))
        self.assertIsNone(
            report["required_inputs"]["position"]["shortfall_factor"])

    def test_a_burst_inside_one_second_reports_no_rate(self):
        """Six frames in a tenth of a second is a burst, not a 60 Hz stream."""
        report = lc.capture(Link(heartbeats(6)), seconds=30.0, clock=Clock(0.005))
        self.assertIsNone(report["streams"]["HEARTBEAT"]["rate_hz"])

    def test_identity_is_taken_from_the_heartbeat(self):
        script = [Message("HEARTBEAT", autopilot=3, type=2)] + heartbeats(2)
        report = lc.capture(Link(script), seconds=10.0, clock=Clock())
        self.assertEqual(report["identity"]["autopilot"], 3)
        self.assertEqual(report["identity"]["vehicle_type"], 2)


class PrivacyTests(unittest.TestCase):
    """Position describes where the aircraft is. The report does not carry it."""

    def setUp(self):
        self.script = [Message("GPS_RAW_INT", fix_type=3, satellites_visible=14,
                               lat=123456789, lon=987654321, alt=55000,
                               vel=400, cog=9000) for _ in range(4)]

    def test_no_coordinate_appears_anywhere_in_the_report(self):
        report = lc.capture(Link(self.script), seconds=30.0, clock=Clock())
        text = json.dumps(report)
        for value in ("123456789", "987654321", "55000"):
            self.assertNotIn(value, text)
        # Field names, matched as keys rather than as substrings: "lon" occurs
        # inside "longest_gap_s", which is not a coordinate.
        def keys(node):
            if isinstance(node, dict):
                for key, value in node.items():
                    yield key
                    yield from keys(value)
            elif isinstance(node, list):
                for value in node:
                    yield from keys(value)
        for key in keys(report):
            self.assertNotIn(key, lc.WITHHELD_FIELDS)

    def test_the_raw_record_also_withholds_position(self):
        rows = []
        lc.capture(Link(self.script), seconds=30.0, clock=Clock(), raw=rows.append)
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertNotIn("lat", row)
            self.assertNotIn("lon", row)
            self.assertNotIn("alt", row)
            # The fields a monitor needs are still there.
            self.assertEqual(row["fix_type"], 3)
            self.assertEqual(row["vel"], 400)

    def test_the_raw_record_carries_arrival_and_type(self):
        rows = []
        lc.capture(Link(self.script), seconds=30.0, clock=Clock(), raw=rows.append)
        self.assertEqual(rows[0]["type"], "GPS_RAW_INT")
        self.assertGreaterEqual(rows[1]["arrival_s"], rows[0]["arrival_s"])


class RecordingPathTests(unittest.TestCase):
    """A session recording carries position, so it goes somewhere untracked."""

    def test_a_record_outside_the_private_tree_is_refused(self):
        with self.assertRaises(SystemExit):
            lc.main(["COM10", "--record", "artifacts/session.jsonl"])

    def test_a_record_under_the_private_tree_is_accepted_by_the_parser(self):
        """Rejected later for the device, not for the path."""
        with self.assertRaises(Exception) as caught:
            lc.main(["definitely-not-a-port", "--seconds", "1",
                     "--record", "data/private/live/session.jsonl"])
        self.assertNotIsInstance(caught.exception, SystemExit)


if __name__ == "__main__":
    unittest.main()
