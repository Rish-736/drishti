"""Synthetic checks for the MAVFTP log reader. No autopilot or serial port needed.

The transport is replaced by a stub that serves bytes from memory, so these
tests cover the parts that can silently corrupt a retrieved log: the resume
path, the destination naming and the refusal to send anything but a read.
"""
import tempfile
import unittest
from pathlib import Path

from tools.log_fetch import (ARMED_FLAG, HEADER, LOG_NAME, MAX_PAYLOAD,
                             OP_OPEN_RO, OP_READ, OP_TERMINATE, Link, fetch)

BLOB = bytes((i * 37 + 11) % 256 for i in range(50000))


class StubLink:
    """Serves BLOB over the same interface `fetch` uses, and counts bytes read."""

    def __init__(self, fail_after=None):
        self.opened = []
        self.terminated = 0
        self.bytes_read = 0
        self.fail_after = fail_after

    def open_log(self, name, expected_size):
        if not LOG_NAME.fullmatch(name):
            raise ValueError(name)
        self.opened.append(name)
        return expected_size

    def read(self, start, count):
        if self.fail_after is not None and self.bytes_read >= self.fail_after:
            raise TimeoutError("stub link stalled")
        self.bytes_read += count
        return BLOB[start:start + count]

    def request(self, opcode, *_, **__):
        assert opcode == OP_TERMINATE
        self.terminated += 1


class StubConnection:
    def __init__(self):
        self.sent = []
        self.mav = self

    def file_transfer_protocol_send(self, network, target, component, payload):
        self.sent.append(bytes(payload))


class NamingTests(unittest.TestCase):
    def test_only_numbered_dataflash_names(self):
        self.assertTrue(LOG_NAME.fullmatch("00000156.BIN"))
        self.assertIsNone(LOG_NAME.fullmatch("../../etc/passwd"))
        self.assertIsNone(LOG_NAME.fullmatch("LASTLOG.TXT"))
        self.assertIsNone(LOG_NAME.fullmatch("156.BIN"))


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.link = Link.__new__(Link)
        self.link.conn = StubConnection()
        self.link.session = 7
        self.link.seq = 0

    def test_write_opcodes_are_refused(self):
        for opcode in (2, 3, 6, 7, 8, 9, 10, 11, 12, 13):   # create, write, remove, rename...
            with self.assertRaises(ValueError):
                self.link._send(opcode)
        self.assertEqual(self.link.conn.sent, [])

    def test_read_requests_are_framed_and_sequenced(self):
        expected = self.link._send(OP_READ, 4096, 239)
        frame = self.link.conn.sent[0]
        seq, session, opcode, size, _, _, _, offset = HEADER.unpack_from(frame)
        self.assertEqual((session, opcode, size, offset), (7, OP_READ, 239, 4096))
        self.assertEqual(expected, (seq + 1) & 0xFFFF)
        self.assertEqual(len(frame), 251)

    def test_open_is_read_only(self):
        self.link._send(OP_OPEN_RO, 0, 5, b"/APM/")
        self.assertEqual(HEADER.unpack_from(self.link.conn.sent[0])[2], OP_OPEN_RO)

    def test_armed_flag_matches_mavlink(self):
        self.assertEqual(ARMED_FLAG, 128)
        self.assertEqual(MAX_PAYLOAD, 239)
        self.assertEqual(HEADER.size, 12)
        self.assertEqual(HEADER.size + MAX_PAYLOAD, 251)


class FetchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dest = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_full_file_is_byte_exact(self):
        link = StubLink()
        path = fetch(link, self.dest, "00000156.BIN", len(BLOB))
        self.assertEqual(path.read_bytes(), BLOB)
        self.assertEqual(link.terminated, 1)
        self.assertFalse(list(self.dest.glob("*.partial")))

    def test_window_keeps_its_own_name(self):
        path = fetch(StubLink(), self.dest, "00000156.BIN", len(BLOB), (4096, 5000))
        self.assertEqual(path.name, "00000156.BIN.4096.part")
        self.assertEqual(path.read_bytes(), BLOB[4096:9096])

    def test_window_is_clipped_to_the_file(self):
        path = fetch(StubLink(), self.dest, "00000156.BIN", len(BLOB), (49000, 5000))
        self.assertEqual(path.stat().st_size, 1000)

    def test_interrupted_transfer_resumes_without_refetching(self):
        stalled = StubLink(fail_after=2 * 64 * MAX_PAYLOAD)
        with self.assertRaises(TimeoutError):
            fetch(stalled, self.dest, "00000156.BIN", len(BLOB))
        partial = self.dest / "00000156.BIN.partial"
        self.assertTrue(partial.is_file())
        self.assertEqual(stalled.terminated, 1)     # the session is closed even on failure

        resumed = StubLink()
        path = fetch(resumed, self.dest, "00000156.BIN", len(BLOB))
        self.assertEqual(path.read_bytes(), BLOB)
        self.assertLess(resumed.bytes_read, len(BLOB))
        self.assertEqual(resumed.bytes_read + stalled.bytes_read, len(BLOB))

    def test_completed_file_is_not_fetched_again(self):
        fetch(StubLink(), self.dest, "00000156.BIN", len(BLOB))
        again = StubLink()
        fetch(again, self.dest, "00000156.BIN", len(BLOB))
        self.assertEqual(again.bytes_read, 0)
        self.assertEqual(again.opened, [])

    def test_oversized_partial_is_discarded(self):
        (self.dest / "00000156.BIN.partial").write_bytes(b"x" * (len(BLOB) + 10))
        path = fetch(StubLink(), self.dest, "00000156.BIN", len(BLOB))
        self.assertEqual(path.read_bytes(), BLOB)

    def test_refuses_a_name_outside_the_log_directory(self):
        with self.assertRaises(ValueError):
            fetch(StubLink(), self.dest, "../secret.BIN", 100)


if __name__ == "__main__":
    unittest.main()
