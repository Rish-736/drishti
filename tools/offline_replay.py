"""Position-only software experiments on a local ArduPilot BIN recording.

The control and modified copies never leave memory. Outputs contain relative
distances and elapsed times only. This module has no vehicle or radio interface.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from pymavlink import DFReader


@dataclass(frozen=True)
class Fix:
    t: float
    north: float
    east: float


def positions(path, receiver, start, duration):
    if path.suffix.lower() != ".bin" or not path.is_file():
        raise ValueError("A local BIN file is required")
    reader = DFReader.DFReader_binary(str(path))
    points = []
    while (m := reader.recv_match(type=["GPS"])) is not None:
        if m.get_type() != "GPS" or m.I != receiver:
            continue
        t = m.TimeUS / 1e6 - start
        if 0 <= t < duration and m.Status >= 3 and np.isfinite([m.Lat, m.Lng]).all():
            points.append((t, m.Lat, m.Lng))
    if len(points) < 2:
        raise ValueError("Insufficient valid fixes. Verify GPS instance and boot time.")
    t, lat, lon = np.array(points).T
    if np.any(np.diff(t) <= 0):
        raise ValueError("Receiver time discontinuity. Split the input at the reset.")
    if np.ptp(lat) > 1 or np.ptp(lon) > 1:
        raise ValueError("Outside the local tangent approximation")
    # The initial fix establishes a local origin. No later data affects it.
    n = (lat - lat[0]) * 111132
    e = (lon - lon[0]) * 111320 * np.cos(np.deg2rad(lat[0]))
    return tuple(Fix(float(tt), float(nn), float(ee)) for tt, nn, ee in zip(t, n, e))


def variant(control, mode, onset, lag=25.0):
    """Hold receiver timestamps fixed. Only position fields change."""
    if mode not in ("control", "step", "ramp", "replay"):
        raise ValueError(mode)
    if not control or not control[0].t < onset < control[-1].t or lag <= 0:
        raise ValueError("Event must be inside the recording and lag positive")
    prior = 0
    for fix in control:
        if fix.t < onset or mode == "control":
            yield fix
        elif mode == "step":
            yield Fix(fix.t, fix.north + 50, fix.east)
        elif mode == "ramp":
            yield Fix(fix.t, fix.north + 0.5 * (fix.t - onset), fix.east)
        else:
            target = fix.t-lag
            while prior+1 < len(control) and control[prior+1].t <= target:
                prior += 1
            old = control[prior]
            if target < old.t or target-old.t > 0.6:
                raise ValueError("Missing replay history for this time window")
            yield Fix(fix.t, old.north, old.east)


def step_gate(stream, limit_m=10.0, max_age_s=0.6):
    """Naive per-fix displacement comparator. It sees only observed fixes."""
    prev = None
    for current in stream:
        if prev is not None and current.t <= prev.t:
            raise ValueError("Non-monotonic fix")
        if prev is None or current.t - prev.t > max_age_s:
            yield None
        else:
            yield bool(np.hypot(current.north-prev.north, current.east-prev.east) > limit_m)
        prev = current


def experiment(control, onset):
    reports = {}
    for mode in ("control", "step", "ramp", "replay"):
        try:
            observed = tuple(variant(control, mode, onset))
        except ValueError as exc:
            if mode != "replay":
                raise
            reports[mode] = {"unavailable": str(exc)}
            continue
        alarms = list(step_gate(observed))
        differences = [float(np.hypot(a.north-b.north, a.east-b.east))
                       for a, b in zip(control, observed)]
        assert all(delta == 0 for delta, fix in zip(differences, control) if fix.t < onset)
        first = next((i for i, hit in enumerate(alarms) if hit), None)
        first_s = control[first].t if first is not None else None
        outcome = "quiet" if mode == "control" else "missed"
        if first is not None:
            if mode == "control":
                outcome = "control alert"
            else:
                outcome = "pre-alert" if first_s < onset else "post-onset alert"
        if not any(a is not None and f.t >= onset for f, a in zip(observed, alarms)):
            outcome = "no eligible post-onset pairs"
        reports[mode] = dict(outcome=outcome, first_alert_s=first_s,
                             flagged_pairs=sum(a is True for a in alarms),
                             eligible_pairs=sum(a is not None for a in alarms),
                             peak_added_m=max(differences),
                             added_at_alert_m=differences[first] if first is not None else None)
    return reports


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("file", type=Path)
    cli.add_argument("--receiver", type=int, required=True, help="zero-based GPS.I")
    cli.add_argument("--start", type=float, required=True, help="seconds since boot")
    cli.add_argument("--duration", type=float, required=True)
    cli.add_argument("--onset", type=float, required=True, help="seconds from window start")
    args = cli.parse_args()
    baseline = positions(args.file, args.receiver, args.start, args.duration)
    print(json.dumps({"fixes": len(baseline), "onset_s": args.onset,
                      "gate_m": 10, "max_dt_s": .6,
                      "results": experiment(baseline, args.onset)}, indent=2))
