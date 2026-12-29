"""Find and characterise armed segments in an ArduPilot DataFlash recording.

A log is not a flight. The card holds bench sessions, ground runs and aborted
arms alongside real flights, and the sampled screening in `log_inventory.py`
can only shortlist candidates. This module reads a complete file and reports
what each armed segment actually contains, so that a replay window is chosen
from recorded evidence rather than by guesswork.

A segment is called a flight only when all three hold: the vehicle was armed,
throttle stayed above `THROTTLE_FLOOR` for at least `MIN_POWERED_S`, and the
estimated height rose above `MIN_HEIGHT_M`. Throttle alone is a ground run.
Height alone is barometer drift. Neither is sufficient on its own.

Positions are never read or printed here. Heights are the autopilot's own
estimate relative to its arming origin, not absolute altitude.

Example:
    python tools/flight_segments.py data/private/flights/00000156.BIN
    python tools/flight_segments.py data/private/flights/*.BIN --out artifacts/segments.json
"""
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from pymavlink import DFReader

THROTTLE_FLOOR = 0.12       # above idle, matching log_inventory's screening
MIN_POWERED_S = 5.0         # shorter bursts are motor tests, not flight
MIN_HEIGHT_M = 2.0          # above barometer drift on this airframe

# ArduCopter flight modes, for the ones this project is likely to meet. Any
# other number is reported as itself rather than guessed at.
MODES = {0: "STABILIZE", 1: "ACRO", 2: "ALT_HOLD", 3: "AUTO", 4: "GUIDED",
         5: "LOITER", 6: "RTL", 7: "CIRCLE", 9: "LAND", 16: "POSHOLD",
         17: "BRAKE", 20: "GUIDED_NOGPS", 21: "SMART_RTL"}

# Subset of EV ids that bear on whether a segment flew.
EVENTS = {10: "ARMED", 11: "DISARMED", 15: "AUTO_ARMED",
          17: "LAND_COMPLETE_MAYBE", 18: "LAND_COMPLETE", 28: "NOT_LANDED"}

WANTED = ["ARM", "EV", "MODE", "CTUN", "GPS", "IMU", "ATT", "VIBE", "MSG"]


def _finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def read_streams(path):
    """Decode the whole file once, keeping only what segmentation needs."""
    reader = DFReader.DFReader_binary(str(path))
    arm, events, modes, ctun, messages = [], [], [], [], []
    gnss, imu, attitude, vibe = defaultdict(list), defaultdict(list), [], defaultdict(list)
    while (msg := reader.recv_match(type=WANTED)) is not None:
        kind = msg.get_type()
        if kind == "MSG":
            messages.append(getattr(msg, "Message", ""))
            continue
        stamp = getattr(msg, "TimeUS", None)
        if stamp is None:
            continue
        t = stamp / 1e6
        if kind == "ARM":
            arm.append((t, int(getattr(msg, "ArmState", 0))))
        elif kind == "EV":
            events.append((t, int(getattr(msg, "Id", -1))))
        elif kind == "MODE":
            modes.append((t, int(getattr(msg, "ModeNum", getattr(msg, "Mode", -1)))))
        elif kind == "CTUN":
            ctun.append((t, getattr(msg, "ThO", None), getattr(msg, "Alt", None)))
        elif kind == "GPS":
            gnss[int(getattr(msg, "I", 0))].append(
                (t, int(getattr(msg, "Status", 0)), getattr(msg, "NSats", None)))
        elif kind == "IMU":
            imu[int(getattr(msg, "I", getattr(msg, "IMU", 0)))].append(t)
        elif kind == "ATT":
            attitude.append(t)
        elif kind == "VIBE":
            vibe[int(getattr(msg, "I", 0))].append((t, getattr(msg, "Clip", 0)))
    return dict(arm=arm, events=events, modes=modes, ctun=ctun, messages=messages,
                gnss=gnss, imu=imu, attitude=attitude, vibe=vibe)


def arm_windows(arm, events, end):
    """Pair arm and disarm transitions into (start, stop) windows.

    ARM records state transitions, EV 10 and 11 record the same thing by a
    different route. ARM is preferred; EV fills in when ARM is absent. A
    segment still open at the end of the file is closed at the last sample,
    which happens when power was cut while armed.
    """
    transitions = [(t, state) for t, state in arm]
    if not transitions:
        transitions = [(t, 1 if ident == 10 else 0)
                       for t, ident in events if ident in (10, 11)]
    windows, start = [], None
    for t, state in sorted(transitions):
        if state and start is None:
            start = t
        elif not state and start is not None:
            windows.append((start, t))
            start = None
    if start is not None and end is not None and end > start:
        windows.append((start, end))          # armed at end of log
    return windows


def _rate(times):
    if len(times) < 2 or times[-1] <= times[0]:
        return None
    return (len(times) - 1) / (times[-1] - times[0])


def describe(streams, start, stop):
    """Summarise one armed window."""
    ctun = [(t, th, alt) for t, th, alt in streams["ctun"] if start <= t < stop]
    powered = [t for t, th, _ in ctun if _finite(th) and th > THROTTLE_FLOOR]
    heights = [alt for _, _, alt in ctun if _finite(alt)]
    # Height is referenced to arming, so measure the rise rather than the value.
    floor = min(heights) if heights else None
    climb = (max(heights) - floor) if heights else None
    powered_s = (powered[-1] - powered[0]) if len(powered) > 1 else 0.0

    receivers = {}
    for index, rows in sorted(streams["gnss"].items()):
        rows = [r for r in rows if start <= r[0] < stop]
        if not rows:
            continue
        fixed = [r for r in rows if r[1] >= 3]
        sats = sorted(r[2] for r in fixed if _finite(r[2]))
        receivers[index] = dict(
            records=len(rows), rate_hz=_rate([r[0] for r in rows]),
            fix_3d=len(fixed), fix_fraction=len(fixed) / len(rows),
            status_counts={str(k): v for k, v in sorted(Counter(r[1] for r in rows).items())},
            median_satellites=sats[len(sats) // 2] if sats else None)

    sensors = {}
    for index, stamps in sorted(streams["imu"].items()):
        inside = [x for x in stamps if start <= x < stop]
        if inside:
            sensors[f"IMU.{index}"] = dict(records=len(inside), rate_hz=_rate(inside))
    attitude = [x for x in streams["attitude"] if start <= x < stop]
    clips = {}
    for index, counters in sorted(streams["vibe"].items()):
        usable = [c for t, c in counters if start <= t < stop and _finite(c)]
        if usable:
            clips[f"VIBE.{index}"] = max(usable) - min(usable)

    seen = [ident for t, ident in streams["events"] if start <= t < stop]
    flew = bool(powered_s >= MIN_POWERED_S and climb is not None and climb > MIN_HEIGHT_M)
    return dict(
        arm_s=round(start, 2), disarm_s=round(stop, 2), armed_s=round(stop - start, 2),
        verdict="flight" if flew else "ground run",
        powered_s=round(powered_s, 2),
        height_rise_m=round(climb, 2) if climb is not None else None,
        peak_throttle=round(max((th for _, th, _ in ctun if _finite(th)), default=0.0), 3),
        modes=[MODES.get(m, str(m)) for t, m in streams["modes"] if start <= t < stop],
        events=sorted({EVENTS[i] for i in seen if i in EVENTS}),
        gnss=receivers,
        attitude=dict(records=len(attitude), rate_hz=_rate(attitude)),
        imu=sensors,
        vibration_clip_increase=clips)


def inspect(path):
    streams = read_streams(path)
    stamps = [t for t, _, _ in streams["ctun"]] or streams["attitude"]
    end = max(stamps) if stamps else None
    windows = arm_windows(streams["arm"], streams["events"], end)
    firmware = next((m for m in streams["messages"] if "ArduCopter" in m or "ArduPlane" in m), None)
    frame = next((m for m in streams["messages"] if m.startswith("Frame:")), None)
    return dict(log=path.name, bytes=path.stat().st_size, firmware=firmware, frame=frame,
                armed_segments=len(windows),
                segments=[describe(streams, a, b) for a, b in windows])


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("files", nargs="+", type=Path)
    cli.add_argument("--out", type=Path, help="write the full report as JSON")
    args = cli.parse_args(argv)

    reports = []
    for path in args.files:
        if path.suffix.lower() != ".bin" or not path.is_file():
            raise SystemExit(f"Not a local DataFlash BIN file: {path}")
        report = inspect(path)
        reports.append(report)
        flights = [s for s in report["segments"] if s["verdict"] == "flight"]
        print(f"{path.name}: {report['armed_segments']} armed segment(s), "
              f"{len(flights)} flight(s)")
        for seg in report["segments"]:
            gnss = ", ".join(
                f"GPS.{i} {g['records']}@{g['rate_hz']:.1f}Hz {g['fix_fraction']:.0%} 3D"
                for i, g in seg["gnss"].items() if g["rate_hz"])
            print(f"    {seg['verdict']:10s} {seg['arm_s']:9.1f}-{seg['disarm_s']:<9.1f} "
                  f"({seg['armed_s']:6.1f} s)  rise {seg['height_rise_m']} m  "
                  f"powered {seg['powered_s']} s  [{gnss or 'no GNSS'}]")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
