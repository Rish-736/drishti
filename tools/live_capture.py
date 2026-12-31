"""Receive-only MAVLink capture from a live autopilot link.

This is the first path in the repository that touches a connected vehicle, and
the only thing it is allowed to do is listen. `AGENTS.md` requires that any live
telemetry path stays receive-only, so the requirement is enforced here rather
than merely observed: `seal` replaces every outbound call on the connection with
one that raises, and the capture runs inside that seal. A request for a data
stream, a heartbeat, a parameter fetch or any other transmission raises
`TransmissionBlocked` and ends the capture instead of reaching the vehicle.

That is a real constraint and not a formality. The usual way to start telemetry
is to ask for it, and most MAVLink examples open with a stream request. ArduPilot
already streams on its USB link without being asked, so a passive listener is
enough, and anything that has to ask is out of scope by definition.

What the capture produces is a readiness report: which of the inputs the offline
scorer depends on are present on the live link, at what rate, and with what
longest gap. Rates are measured from arrival times rather than requested, since a
requested rate is an intention and the gap between the two is the thing worth
knowing before a monitor is asked to run on it.

Coordinates stay out of the report. Fix status, satellite count, rates and gaps
describe the link without describing where the aircraft is. The raw message
record, which does carry position, is written only when asked for and only under
`data/private/`, which is not tracked.

Example:
    python tools/live_capture.py COM10 --seconds 60
    python tools/live_capture.py "path/to/session.tlog" --seconds 60
    python tools/live_capture.py udpin:0.0.0.0:14552 --seconds 60 \\
        --out artifacts/live-capture.json
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DEFAULT_SECONDS = 60.0
DEFAULT_BAUD = 115200
STALL_TIMEOUT_S = 5.0

#: What the offline scorer needs, and the live messages that carry it. The
#: alternatives are listed because which one a board streams depends on its
#: firmware and link, and an absent name is not an absent sensor.
#:
#: The rate floor is not decoration. The method integrates inertial data across
#: a two-second window, so a stream arriving at 2 Hz offers four samples for a
#: calculation that was measured at fifty. Presence is not readiness, and a
#: report that says otherwise is worse than no report.
MIN_RATE_HZ = 10.0

REQUIRED_INPUTS = {
    "position": ("GPS_RAW_INT", "GPS2_RAW"),
    "receiver_velocity": ("GPS_RAW_INT", "GPS2_RAW"),
    "inertial": ("RAW_IMU", "SCALED_IMU2", "SCALED_IMU3", "HIGHRES_IMU"),
    "compass": ("RAW_IMU", "SCALED_IMU2", "SCALED_IMU3", "HIGHRES_IMU"),
}

#: Messages that report the autopilot's own fused solution. They are not
#: admissible as the position or velocity a monitor checks, for the reason
#: `navcore.events.AttitudeSource` records for attitude: a filter that consumed
#: the GNSS under test cannot be the witness against it. They are listed so the
#: report can say the stream is present and still refuse it, rather than leaving
#: a reader to notice the provenance for themselves.
GNSS_AIDED_OUTPUTS = ("GLOBAL_POSITION_INT", "LOCAL_POSITION_NED",
                      "AHRS2", "AHRS3", "ATTITUDE")

#: A rate needs a span to be measured over. Six frames inside a tenth of a
#: second is a burst, not a 60 Hz stream.
MIN_RATE_SPAN_S = 1.0

#: Fields never copied into the report, whatever message carries them.
WITHHELD_FIELDS = frozenset({"lat", "lon", "latitude", "longitude",
                             "lat_int", "lon_int", "alt", "alt_ellipsoid",
                             "relative_alt", "home_lat", "home_lon"})


class TransmissionBlocked(RuntimeError):
    """Raised when anything tries to send on a link that must only listen."""


def seal(link):
    """Make every outbound path on a MAVLink connection raise.

    Returns the connection. `pymavlink` routes every `*_send` helper through
    `link.mav.send`, which writes to `link.write`, which writes to the transport
    object, so all three are closed off: a caller that reaches past one still
    meets the next.
    """
    def refuse(*_args, **_kwargs):
        raise TransmissionBlocked(
            "this link is receive-only; a send was attempted")

    link.write = refuse
    if getattr(link, "mav", None) is not None:
        link.mav.send = refuse
    transport = getattr(link, "port", None)
    for name in ("write", "sendto", "send"):
        if transport is not None and hasattr(transport, name):
            setattr(transport, name, refuse)
    return link


def _public_fields(message):
    """A message's fields with position withheld. Used for the raw record."""
    out = {}
    for name in message.get_fieldnames():
        if name in WITHHELD_FIELDS:
            continue
        value = getattr(message, name, None)
        out[name] = list(value) if isinstance(value, (list, tuple)) else value
    return out


class StreamTally:
    """Arrival-time statistics for one message type.

    Rates come from arrival times, not from any timestamp inside the message,
    because what a monitor running live actually waits on is arrival. The two
    differ whenever the link buffers, and that difference is the point.
    """

    def __init__(self):
        self.count = 0
        self.first = None
        self.last = None
        self.longest_gap_s = 0.0

    def record(self, arrival):
        if self.first is None:
            self.first = arrival
        else:
            self.longest_gap_s = max(self.longest_gap_s, arrival - self.last)
        self.last = arrival
        self.count += 1

    def report(self):
        span = (self.last - self.first) if self.count > 1 else 0.0
        return {
            "messages": self.count,
            "rate_hz": (round((self.count - 1) / span, 3)
                        if span >= MIN_RATE_SPAN_S else None),
            "longest_gap_s": round(self.longest_gap_s, 3),
        }


def capture(link, seconds=DEFAULT_SECONDS, *, clock=time.monotonic,
            stall_timeout_s=STALL_TIMEOUT_S, raw=None):
    """Listen for `seconds` and describe what arrived. Sends nothing.

    `raw`, when given, is called with each message's non-positional fields so a
    caller can record the session. It is not used by the report.
    """
    if seconds <= 0:
        raise ValueError("seconds must be positive")
    seal(link)
    tallies, fix_status, satellites = {}, Counter(), []
    identity, silent_since = {}, None
    start = clock()
    while True:
        now = clock()
        if now - start >= seconds:
            break
        message = link.recv_match(blocking=True, timeout=1)
        arrival = clock()
        if message is None:
            silent_since = silent_since or now
            if arrival - silent_since >= stall_timeout_s:
                break
            continue
        silent_since = None
        kind = message.get_type()
        if kind == "BAD_DATA":
            tallies.setdefault("BAD_DATA", StreamTally()).record(arrival)
            continue
        tallies.setdefault(kind, StreamTally()).record(arrival)
        if kind.startswith("GPS") and hasattr(message, "fix_type"):
            # Any raw receiver report, not only the first instance: which
            # instance a board streams is not stable across this hardware.
            fix_status[int(getattr(message, "fix_type", 0))] += 1
            satellites.append(int(getattr(message, "satellites_visible", 0)))
        elif kind == "HEARTBEAT":
            identity.setdefault("autopilot", int(getattr(message, "autopilot", 0)))
            identity.setdefault("vehicle_type", int(getattr(message, "type", 0)))
        elif kind == "AUTOPILOT_VERSION":
            identity.setdefault("flight_sw_version",
                                int(getattr(message, "flight_sw_version", 0)))
        if raw is not None:
            raw({"arrival_s": round(arrival - start, 6), "type": kind,
                 **_public_fields(message)})
    elapsed = clock() - start

    streams = {kind: tally.report() for kind, tally in sorted(tallies.items())}
    present = {}
    for need, candidates in REQUIRED_INPUTS.items():
        found = [name for name in candidates if name in streams]
        best = max((streams[name]["rate_hz"] or 0.0 for name in found), default=0.0)
        present[need] = {
            "satisfied_by": found or None,
            "rate_hz": round(best, 3) if found else None,
            "meets_rate_floor": bool(found) and best >= MIN_RATE_HZ,
            "shortfall_factor": (round(MIN_RATE_HZ / best, 1)
                                 if found and 0 < best < MIN_RATE_HZ else None),
        }
    aided = {name: streams[name] for name in GNSS_AIDED_OUTPUTS if name in streams}
    return {
        "seconds_listened": round(elapsed, 3),
        "messages": sum(tally.count for tally in tallies.values()),
        "message_types": len(streams),
        "receive_only": True,
        "identity": identity,
        "streams": streams,
        "required_inputs": present,
        "rate_floor_hz": MIN_RATE_HZ,
        "present_but_inadmissible": {
            "reason": "produced by a filter that consumed the GNSS under test",
            "streams": {name: entry["rate_hz"] for name, entry in aided.items()},
        },
        "gnss": {
            "fix_type_counts": {str(k): v for k, v in sorted(fix_status.items())},
            "median_satellites": (sorted(satellites)[len(satellites) // 2]
                                  if satellites else None),
        },
        "ready": all(entry["satisfied_by"] and entry["meets_rate_floor"]
                     for entry in present.values()),
    }


class TlogTail:
    """Reads new MAVLink frames appended to a telemetry log, and nothing else.

    A ground station already holding the serial port leaves it unavailable, but
    it is usually writing the same stream to a `.tlog` as it arrives. Tailing
    that file gives the live stream without opening the device, which is a
    stronger guarantee than sealing a connection: there is no outbound path to
    seal, because the vehicle is never addressed at all.

    A tlog interleaves an eight-byte timestamp before each frame. Those bytes
    are not fed anywhere special -- the parser resynchronises on the next start
    byte and skips them -- so the reader stays indifferent to the exact prefix
    format, which has varied between ground stations.
    """

    def __init__(self, path, *, from_end=True, chunk=65536):
        from pymavlink.dialects.v20 import ardupilotmega
        self.path = Path(path)
        self._chunk = chunk
        self._stream = self.path.open("rb")
        if from_end:
            self._stream.seek(0, 2)
        self._mav = ardupilotmega.MAVLink(None)
        self._mav.robust_parsing = True
        self._pending = []
        self.closed = False

    def recv_match(self, blocking=False, timeout=None, type=None):
        """Next message, or None once `timeout` passes with nothing appended."""
        deadline = time.monotonic() + (timeout if timeout is not None else 0.0)
        while True:
            if self._pending:
                message = self._pending.pop(0)
                if type is None or message.get_type() in type:
                    return message
                continue
            data = self._stream.read(self._chunk)
            if data:
                for byte in data:
                    try:
                        parsed = self._mav.parse_char(bytes([byte]))
                    except Exception:
                        continue
                    if parsed is not None:
                        self._pending.append(parsed)
                continue
            if not blocking or time.monotonic() >= deadline:
                return None
            time.sleep(0.01)

    def close(self):
        self._stream.close()
        self.closed = True


def open_link(device, baud=DEFAULT_BAUD):
    """Open a connection and seal it before returning it."""
    if str(device).lower().endswith(".tlog"):
        return seal(TlogTail(device))
    from pymavlink import mavutil
    if ":" in device:
        link = mavutil.mavlink_connection(device)
    else:
        link = mavutil.mavlink_connection(device, baud=baud)
    return seal(link)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("device", help="serial port such as COM10, or udpin:host:port")
    cli.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    cli.add_argument("--seconds", type=float, default=DEFAULT_SECONDS)
    cli.add_argument("--out", type=Path, help="write the report as JSON")
    cli.add_argument("--record", type=Path,
                     help="write every message as JSON lines; must be under "
                          "data/private/, which is not tracked")
    args = cli.parse_args(argv)

    if args.record is not None:
        parts = args.record.as_posix().split("/")
        if "private" not in parts:
            cli.error("--record must be written under data/private/")

    link = open_link(args.device, args.baud)
    stream = None
    if args.record:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        stream = args.record.open("w", encoding="utf-8")
    try:
        report = capture(link, args.seconds,
                         raw=(lambda row: stream.write(json.dumps(row) + "\n"))
                         if stream else None)
    finally:
        if stream:
            stream.close()
        link.close()

    print(f"listened {report['seconds_listened']} s, {report['messages']} messages, "
          f"{report['message_types']} types, receive-only")
    print(f"{'stream':28s} {'messages':>9} {'rate Hz':>9} {'longest gap s':>14}")
    for kind, entry in report["streams"].items():
        print(f"{kind:28s} {entry['messages']:9d} "
              f"{str(entry['rate_hz']):>9} {entry['longest_gap_s']:14.3f}")
    print()
    for need, entry in report["required_inputs"].items():
        state = ", ".join(entry["satisfied_by"]) if entry["satisfied_by"] else "MISSING"
        line = f"  {need:18s} {state}"
        if entry["rate_hz"]:
            line += f"  at {entry['rate_hz']} Hz"
        if entry["shortfall_factor"]:
            line += f"  ({entry['shortfall_factor']}x below the "
            line += f"{report['rate_floor_hz']} Hz floor)"
        print(line)
    inadmissible = report["present_but_inadmissible"]["streams"]
    if inadmissible:
        print(f"  present but inadmissible ({report['present_but_inadmissible']['reason']}):")
        for name, rate in inadmissible.items():
            print(f"      {name} at {rate} Hz")
    print(f"  GNSS fix types {report['gnss']['fix_type_counts']}, "
          f"median satellites {report['gnss']['median_satellites']}")
    print(f"  ready for the offline scorer: {report['ready']}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
