"""Run the offline position experiments across every recorded flight.

One flight proves nothing about an attack's visibility. A single recording cannot
tell a property of the attack from a property of that afternoon. This module
runs the same paired experiment over every armed segment that `flight_segments`
called a flight, and reports how far the aircraft actually travelled in each,
so the two can be separated.

Receiver choice is made from the recording, not assumed: the instance with the
highest proportion of 3D fixes wins, ties broken by record count. The receiver
instance is not stable across this card -- older flights log the working
receiver as GPS.0 and newer ones as GPS.1 -- so hard-coding it would silently
analyse an empty or dead channel.

Every change is introduced in memory over the recorded fixes. Nothing is
transmitted and the recording is never modified. Output carries relative
distances and elapsed times only, never coordinates.

Example:
    python tools/flight_segments.py data/private/flights/*.BIN --out artifacts/segments.json
    python tools/replay_sweep.py artifacts/segments.json data/private/flights \\
        --out artifacts/replay-sweep.json --csv artifacts/replay-sweep.csv
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

# This is the first tool that reuses another one, so make the repository root
# importable when the file is run directly rather than as `python -m`.
if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.offline_replay import experiment, positions, variant

REPLAY_LAG_S = 25.0      # must match offline_replay.variant's default
MIN_FIX_RATE_HZ = 1.0    # below this a per-fix comparator is meaningless
TAIL_MARGIN_S = 10.0     # leave room after onset for an alert to appear


def choose_receiver(segment):
    """Pick the receiver to analyse from what the segment actually recorded."""
    usable = {int(i): g for i, g in segment["gnss"].items()
              if g.get("rate_hz") and g["rate_hz"] >= MIN_FIX_RATE_HZ and g["fix_3d"] >= 2}
    if not usable:
        return None
    return max(usable, key=lambda i: (usable[i]["fix_fraction"], usable[i]["records"]))


def choose_onset(duration, lag=REPLAY_LAG_S):
    """Place the event so the replay variant has history and room to alert.

    Returns the onset in seconds from the start of the window, and whether the
    replay variant can be evaluated at all. A window shorter than the lag plus
    the tail margin cannot host a replay; the other variants still run.
    """
    midpoint = duration / 2
    if duration <= lag + TAIL_MARGIN_S + 1:
        return max(min(midpoint, duration - TAIL_MARGIN_S), 0.1), False
    return min(max(midpoint, lag + 1), duration - TAIL_MARGIN_S), True


def travel(fixes):
    """Path length and bounding-box diagonal over the window, in metres.

    The diagonal is an upper bound on how far apart two points on the track
    were, not the greatest separation itself: for a circular path it reads
    sqrt(2) times the diameter. It is kept because it is cheap and bounds
    the extent, but it must not be quoted as a measured separation.
    """
    north = np.array([f.north for f in fixes])
    east = np.array([f.east for f in fixes])
    steps = np.hypot(np.diff(north), np.diff(east))
    spread = math.hypot(np.ptp(north), np.ptp(east)) if len(fixes) > 1 else 0.0
    return float(steps.sum()), float(spread)


def _lag_gaps(fixes, lag):
    """Distance from each fix to the recorded position `lag` seconds earlier."""
    times = np.array([f.t for f in fixes])
    north = np.array([f.north for f in fixes])
    east = np.array([f.east for f in fixes])
    gaps = []
    for index, t in enumerate(times):
        earlier = np.searchsorted(times, t - lag, side="right") - 1
        if earlier < 0 or abs(times[earlier] - (t - lag)) > 0.6:
            continue
        gaps.append((float(t),
                     math.hypot(north[index] - north[earlier], east[index] - east[earlier])))
    return gaps


def displacement_over_lag(fixes, lag=REPLAY_LAG_S):
    """Median distance between a fix and the position `lag` seconds earlier.

    This is the quantity a position replay exploits. If the aircraft was within
    a few metres of where it had been 25 s ago, replaying that position barely
    moves the reported one, whatever the detector does.
    """
    gaps = _lag_gaps(fixes, lag)
    return float(np.median([d for _, d in gaps])) if gaps else None


def displacement_at_onset(fixes, onset, lag=REPLAY_LAG_S):
    """The single step a per-fix displacement gate can actually see.

    A replay substitutes a smooth earlier trajectory, so after the first
    substituted fix each successive pair moves by whatever the aircraft was
    doing 25 s ago -- a normal, small step. The only discontinuity is at the
    onset itself, where the reported position jumps back to where the aircraft
    had been. How large the error grows afterwards is irrelevant to this gate;
    this jump is what decides detection.
    """
    try:
        observed = tuple(variant(fixes, "replay", onset, lag=lag))
    except ValueError:
        return None
    for previous, current in zip(observed, observed[1:]):
        if previous.t < onset <= current.t:
            if current.t - previous.t > 0.6:
                return None
            return math.hypot(current.north - previous.north, current.east - previous.east)
    return None


def evaluate(path, segment):
    """Run the paired experiment on one armed segment, or say why it was skipped."""
    receiver = choose_receiver(segment)
    if receiver is None:
        return {"skipped": "no receiver with a usable 3D fix rate"}
    start, duration = segment["arm_s"], segment["armed_s"]
    onset, replay_possible = choose_onset(duration)
    try:
        fixes = positions(path, receiver, start, duration)
    except ValueError as exc:
        return {"skipped": str(exc), "receiver": receiver}
    if fixes[-1].t <= onset:
        return {"skipped": "window too short for an event", "receiver": receiver}
    distance, spread = travel(fixes)
    return {
        "receiver": receiver,
        "fixes": len(fixes),
        "window_s": duration,
        "onset_s": onset,
        "replay_expected": replay_possible,
        "path_length_m": round(distance, 1),
        "bounding_box_diagonal_m": round(spread, 1),
        "median_displacement_over_lag_m": displacement_over_lag(fixes),
        "displacement_at_onset_m": displacement_at_onset(fixes, onset),
        "results": experiment(fixes, onset),
    }


ROW_FIELDS = ["log", "segment", "armed_s", "fixes", "receiver", "path_length_m",
              "bounding_box_diagonal_m", "median_displacement_over_lag_m",
              "displacement_at_onset_m",
              "control", "step", "ramp", "replay",
              "step_latency_s", "ramp_peak_added_m", "replay_peak_added_m", "skipped"]


def flatten(log, index, segment, report):
    row = {"log": log, "segment": index, "armed_s": segment["armed_s"],
           "skipped": report.get("skipped", "")}
    if "results" in report:
        results = report["results"]
        row.update(fixes=report["fixes"], receiver=report["receiver"],
                   path_length_m=report["path_length_m"],
                   bounding_box_diagonal_m=report["bounding_box_diagonal_m"],
                   median_displacement_over_lag_m=report["median_displacement_over_lag_m"],
                   displacement_at_onset_m=report["displacement_at_onset_m"])
        for mode in ("control", "step", "ramp", "replay"):
            entry = results.get(mode, {})
            row[mode] = entry.get("outcome", entry.get("unavailable", ""))
        step = results.get("step", {})
        if step.get("first_alert_s") is not None:
            row["step_latency_s"] = round(step["first_alert_s"] - report["onset_s"], 3)
        row["ramp_peak_added_m"] = round(results.get("ramp", {}).get("peak_added_m", 0), 1)
        if "peak_added_m" in results.get("replay", {}):
            row["replay_peak_added_m"] = round(results["replay"]["peak_added_m"], 1)
    return row


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("segments", type=Path, help="JSON written by flight_segments.py")
    cli.add_argument("logs", type=Path, help="directory holding the BIN files")
    cli.add_argument("--out", type=Path, help="write the full report as JSON")
    cli.add_argument("--csv", type=Path, help="write one row per flight segment")
    args = cli.parse_args(argv)

    reports, rows = [], []
    for entry in json.loads(args.segments.read_text(encoding="utf-8")):
        path = args.logs / entry["log"]
        if not path.is_file():
            raise SystemExit(f"Missing recording: {path}")
        for index, segment in enumerate(entry["segments"]):
            if segment["verdict"] != "flight":
                continue
            report = evaluate(path, segment)
            reports.append({"log": entry["log"], "segment": index, **report})
            rows.append(flatten(entry["log"], index, segment, report))
            if "skipped" in report:
                print(f"{entry['log']} seg {index}: skipped, {report['skipped']}")
                continue
            outcomes = report["results"]
            print(f"{entry['log']} seg {index}: GPS.{report['receiver']} "
                  f"{report['fixes']} fixes, travelled {report['path_length_m']} m, "
                  f"onset jump {report['displacement_at_onset_m']} m")
            for mode in ("control", "step", "ramp", "replay"):
                detail = outcomes.get(mode, {})
                verdict = detail.get("outcome") or detail.get("unavailable", "?")
                line = f"      {mode:8s} {verdict}"
                if "peak_added_m" in detail:
                    line += f"   peak added {detail['peak_added_m']:.1f} m"
                print(line)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=ROW_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
