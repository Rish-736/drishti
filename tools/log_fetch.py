"""Copy ArduPilot DataFlash logs off the flight controller's SD card over MAVFTP.

This tool is read-only with respect to the vehicle. It issues exactly three
MAVFTP opcodes -- OpenFileRO, ReadFile and TerminateSession -- so it cannot
create, modify or delete anything on the card, and it never writes a parameter,
a mission item or a mode change. It refuses to run unless the autopilot is
reporting a disarmed heartbeat, and it aborts if the vehicle arms mid-transfer.

Reading is pipelined: several ReadFile requests are kept in flight at once,
because a strictly serial request/acknowledge loop is limited by link latency
rather than by bandwidth. Completed windows are appended to a `.partial` file in
order, so a transfer that is interrupted can be resumed instead of restarted.
That matters here because individual logs on this card reach 254 MB.

Logs are private flight data. The destination directory is expected to be
outside version control; see .gitignore.

Examples:
    python tools/log_fetch.py --list data/private/survey
    python tools/log_fetch.py --window 0 17500 data/private/survey 156
    python tools/log_fetch.py --full data/private/survey 156 157 159
"""
import argparse
import json
import re
import struct
import sys
import time
from pathlib import Path

from pymavlink import mavutil
from serial.tools import list_ports

# MAVFTP opcodes. Only these three are ever sent; see the module docstring.
OP_TERMINATE = 1
OP_OPEN_RO = 4
OP_READ = 5
OP_ACK = 128

# MAV_MODE_FLAG_SAFETY_ARMED. Named here so this module does not depend on the
# dialect that happens to be loaded into pymavlink at import time.
ARMED_FLAG = 128

# Sequence number, session, opcode, payload size, request opcode, burst flag,
# padding, file offset. The remainder of the 251-byte payload is file data.
HEADER = struct.Struct("<HBBBBBBI")
MAX_PAYLOAD = 251 - HEADER.size          # 239 bytes of file data per reply
WINDOW_PACKETS = 64                      # ~15 KB written per resumable step
IN_FLIGHT = 2                            # concurrent outstanding ReadFile calls

LOG_DIR = "/APM/LOGS"
LOG_NAME = re.compile(r"\d{8}\.BIN", re.IGNORECASE)

# This project addresses the autopilot as a ground station. 254/190 is the
# conventional identity for a secondary GCS and avoids clashing with Mission
# Planner, which uses 255.
SOURCE_SYSTEM = 254
SOURCE_COMPONENT = 190
TARGET_SYSTEM = 1
TARGET_COMPONENT = 1


class Aborted(RuntimeError):
    """Raised when the vehicle arms or the link stops behaving."""


class Link:
    """A MAVFTP read session against one autopilot."""

    def __init__(self, port, baud=115200):
        self.conn = mavutil.mavlink_connection(
            port, baud=baud, source_system=SOURCE_SYSTEM,
            source_component=SOURCE_COMPONENT)
        self.session = 0
        self.seq = 0

    def close(self):
        self.conn.close()

    def wait_disarmed(self, timeout=6.0):
        beat = self.conn.wait_heartbeat(timeout=timeout)
        if beat is None or beat.get_srcSystem() != TARGET_SYSTEM:
            raise Aborted("No heartbeat from the autopilot on this port")
        if beat.base_mode & ARMED_FLAG:
            raise Aborted("Vehicle is armed. Disarm before reading logs.")

    def _send(self, opcode, offset=0, size=0, data=b""):
        """Queue one request and return the sequence number of its reply."""
        if opcode not in (OP_TERMINATE, OP_OPEN_RO, OP_READ):
            raise ValueError(f"Refusing to send opcode {opcode}")
        self.seq = (self.seq + 2) & 0xFFFF
        frame = HEADER.pack(self.seq, self.session, opcode, size, 0, 0, 0, offset)
        self.conn.mav.file_transfer_protocol_send(
            0, TARGET_SYSTEM, TARGET_COMPONENT, (frame + data).ljust(251, b"\0"))
        return (self.seq + 1) & 0xFFFF

    def _recv(self, timeout=0.08):
        """Return one decoded reply, or None if nothing addressed to us arrived."""
        msg = self.conn.recv_match(
            type=["FILE_TRANSFER_PROTOCOL", "HEARTBEAT"], blocking=True, timeout=timeout)
        if msg is None:
            return None
        if msg.get_type() == "HEARTBEAT":
            if msg.base_mode & ARMED_FLAG:
                raise Aborted("Vehicle armed during transfer")
            return None
        if msg.get_srcSystem() != TARGET_SYSTEM or msg.target_system != SOURCE_SYSTEM:
            return None
        raw = bytes(msg.payload)
        seq, session, ack, size, _, _, _, offset = HEADER.unpack_from(raw)
        return seq, session, ack, offset, raw[HEADER.size:HEADER.size + size]

    def request(self, opcode, data=b"", attempts=3, patience=0.8):
        """Send a one-shot request and wait for its acknowledgement."""
        for _ in range(attempts):
            expected = self._send(opcode, 0, len(data), data)
            deadline = time.monotonic() + patience
            while time.monotonic() < deadline:
                reply = self._recv()
                if reply and reply[0] == expected:
                    if reply[2] != OP_ACK:
                        raise Aborted(f"Autopilot refused opcode {opcode}: {reply!r}")
                    return reply
        raise TimeoutError(f"No reply to opcode {opcode}")

    def open_log(self, name, expected_size):
        """Open a log for reading and verify it has not changed since inventory."""
        if not LOG_NAME.fullmatch(name):
            raise ValueError(f"Not a numbered DataFlash log: {name!r}")
        self.session = 0
        reply = self.request(OP_OPEN_RO, f"{LOG_DIR}/{name}".encode())
        self.session = reply[1]
        size = struct.unpack("<I", reply[4])[0]
        if expected_size is not None and size != expected_size:
            self.request(OP_TERMINATE)
            raise Aborted(
                f"{name} is {size} bytes, inventory said {expected_size}. Re-run --list.")
        return size

    def read(self, start, count):
        """Read `count` bytes from `start`, pipelining requests over the link."""
        buffer = bytearray(count)
        pending = {}
        position = start
        stalls = 0
        while pending or position < start + count:
            while len(pending) < IN_FLIGHT and position < start + count:
                length = min(MAX_PAYLOAD, start + count - position)
                pending[self._send(OP_READ, position, length)] = (position, length)
                position += length
            reply = self._recv()
            if reply and reply[0] in pending:
                offset, length = pending.pop(reply[0])
                if (reply[2] != OP_ACK or reply[1] != self.session
                        or reply[3] != offset or len(reply[4]) != length):
                    raise Aborted(f"Unexpected read reply at offset {offset}: {reply[:4]!r}")
                buffer[offset - start:offset - start + length] = reply[4]
                stalls = 0
            elif reply is None and not self.conn.port.in_waiting:
                stalls += 1
                if stalls > 5:
                    raise TimeoutError(f"Link stalled reading offset {position}")
                for seq in list(pending):            # resend the whole in-flight set
                    offset, length = pending.pop(seq)
                    pending[self._send(OP_READ, offset, length)] = (offset, length)
        return bytes(buffer)


def find_port(hint=None):
    """Locate the autopilot's USB serial port."""
    ports = [p for p in list_ports.comports()
             if "ArduPilot" in (p.description or "") or "MAVLink" in (p.description or "")]
    if hint:
        ports = [p for p in ports if p.device == hint] or [
            p for p in list_ports.comports() if p.device == hint]
    if not ports:
        raise Aborted("No ArduPilot MAVLink serial port found. Pass --port.")
    return ports[0].device


def list_logs(link, destination):
    """Record the card's log directory without downloading any log contents."""
    from pymavlink import mavftp
    ftp = mavftp.MAVFTP(link.conn, TARGET_SYSTEM, TARGET_COMPONENT)
    ftp.ftp_settings.burst_read_size = MAX_PAYLOAD
    ftp.cmd_list([LOG_DIR])
    files = {entry.name: entry.size_b for entry in ftp.list_result
             if LOG_NAME.fullmatch(entry.name)}
    if not files:
        raise Aborted(f"No numbered logs under {LOG_DIR}")
    marker = ftp.read(f"{LOG_DIR}/LASTLOG.TXT", 5)
    if not marker:
        raise Aborted("Could not read LASTLOG.TXT; cannot tell which log is active")
    active = int(marker)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "inventory.json").write_text(
        json.dumps({"last": active, "files": files}, indent=2), encoding="utf-8")
    return files, active


def load_inventory(destination):
    path = destination / "inventory.json"
    if not path.is_file():
        raise Aborted(f"{path} is missing. Run with --list first.")
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["files"], data["last"]


def fetch(link, destination, name, size, span=None):
    """Copy a byte range of one log, resuming any earlier partial transfer.

    `span` is (offset, length); omit it to copy the whole file. A window is
    saved as `<name>.<offset>.part` so that sampled windows and complete files
    never overwrite one another.
    """
    offset, length = span if span else (0, size)
    length = min(length, size - offset)
    final = destination / (name if span is None else f"{name}.{offset}.part")
    if final.is_file() and final.stat().st_size == length:
        print(f"{final.name}: already present", file=sys.stderr)
        return final
    link.open_log(name, size)
    try:
        partial = final.with_suffix(final.suffix + ".partial")
        done = partial.stat().st_size if partial.is_file() else 0
        if done > length:
            partial.unlink()
            done = 0
        if done:
            print(f"{final.name}: resuming at {done} bytes", file=sys.stderr)
        started, this_run = time.monotonic(), 0
        with partial.open("ab") as stream:
            while done < length:
                step = min(WINDOW_PACKETS * MAX_PAYLOAD, length - done)
                stream.write(link.read(offset + done, step))
                stream.flush()
                done += step
                this_run += step
                if sys.stderr.isatty():      # a progress line would only clutter a log file
                    rate = this_run / max(time.monotonic() - started, 1e-6) / 1024
                    print(f"\r{name} {done}/{length} bytes  {rate:.1f} kB/s",
                          end="", file=sys.stderr, flush=True)
        if sys.stderr.isatty():
            print(file=sys.stderr)
    finally:
        link.request(OP_TERMINATE)
    partial.replace(final)
    return final


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("destination", nargs="?", type=Path,
                     help="directory for retrieved logs, e.g. data/private/survey")
    cli.add_argument("logs", nargs="*", type=int, help="log numbers to retrieve")
    cli.add_argument("--list", action="store_true",
                     help="write inventory.json and exit without reading log contents")
    cli.add_argument("--full", action="store_true", help="retrieve complete files")
    cli.add_argument("--window", nargs=2, type=int, metavar=("OFFSET", "LENGTH"),
                     help="retrieve one byte range instead of the whole file")
    cli.add_argument("--port", help="serial port, e.g. COM10 (autodetected by default)")
    args = cli.parse_args(argv)

    if args.destination is None:
        cli.error("destination is required")
    if not (args.list or args.full or args.window):
        cli.error("choose --list, --full or --window")
    if args.full and args.window:
        cli.error("--full and --window are mutually exclusive")

    link = Link(find_port(args.port))
    try:
        link.wait_disarmed()
        if args.list:
            files, active = list_logs(link, args.destination)
            total = sum(files.values())
            print(f"{len(files)} logs, {total / 2**20:.1f} MiB, active log {active}")
            return 0
        files, active = load_inventory(args.destination)
        for number in args.logs:
            name = f"{number:08d}.BIN"
            if name not in files:
                raise Aborted(f"{name} is not in inventory.json")
            if number == active:
                print(f"{name}: skipped, it is the log currently being written",
                      file=sys.stderr)
                continue
            if not files[name]:
                print(f"{name}: skipped, zero length", file=sys.stderr)
                continue
            path = fetch(link, args.destination, name, files[name],
                         tuple(args.window) if args.window else None)
            print(path)
    finally:
        link.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
