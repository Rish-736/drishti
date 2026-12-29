"""Offline bench statistics from ArduPilot DataFlash. No network or serial I/O.

Run python tools/bench_report.py path/to/capture.BIN --start 622 --seconds 600
Times are seconds since flight-controller boot. Prints no absolute coordinates.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from pymavlink import DFReader


def timing(t):
    result = {"samples": len(t)}
    if len(t) < 2:
        return result
    dt = np.diff(t)
    if np.any(dt <= 0):
        raise ValueError("Non-monotonic stream. Check device instances and reboots.")
    result.update(span_s=t[-1]-t[0], mean_hz=1/np.mean(dt),
                  longest_interval_ms=1000*dt.max(),
                  intervals_over_twice_median=int(sum(dt > 2*np.median(dt))))
    return result


def scatter(rows):
    """Short-distance horizontal scatter about the component-wise median."""
    selected = rows[(rows[:, 1] >= 3) & np.isfinite(rows[:, 2:4]).all(axis=1)]
    if not len(selected):
        return {"usable": 0}
    points = selected[:, 2:4]
    center = np.median(points, axis=0)
    if np.any(np.abs(points-center) > 1):
        raise ValueError("Local approximation invalid. Inspect outliers or coordinate wrap.")
    ne = (points-center)*[111132, 111320*np.cos(np.deg2rad(center[0]))]
    radius = np.linalg.norm(ne, axis=1)
    return {"usable": len(points), "median_radius_m": np.median(radius),
            "p95_radius_m": np.percentile(radius, 95), "max_radius_m": radius.max()}


def analyse(path, start, seconds):
    if path.suffix.lower() != ".bin" or not path.is_file():
        raise ValueError("Supply a local DataFlash BIN file.")
    reader = DFReader.DFReader_binary(str(path))
    streams = defaultdict(list)
    fields = {"IMU": "AccX AccY AccZ GyrX GyrY GyrZ T",
              "GPS": "Status Lat Lng NSats", "ATT": "Roll Pitch Yaw",
              "VIBE": "Clip", "DSF": "Dp"}
    while (msg := reader.recv_match(type=list(fields))) is not None:
        kind = msg.get_type()
        if kind not in fields:
            continue
        t = msg.TimeUS * 1e-6
        if start <= t < start+seconds:
            instance = getattr(msg, "I", getattr(msg, "IMU", 0))
            streams[kind, instance].append([t]+[getattr(msg, k) for k in fields[kind].split()])
    if not any(k == "IMU" for k, _ in streams):
        raise ValueError("No IMU samples in requested window.")
    report = {"start_boot_s": start, "requested_s": seconds}
    for (kind, index), values in sorted(streams.items()):
        rows = np.asarray(values, dtype=float)
        stats = timing(rows[:, 0])
        report[f"{kind}.{index}"] = stats
        if kind == "IMU":
            stats.update(accel_sd_xyz_m_s2=rows[:, 1:4].std(axis=0).tolist(),
                         gyro_sd_xyz_deg_s=np.rad2deg(rows[:, 4:7]).std(axis=0).tolist(),
                         mean_gravity_m_s2=np.linalg.norm(rows[:, 1:4], axis=1).mean(),
                         temp_range_c=[rows[:, 7].min(), rows[:, 7].max()])
        elif kind == "ATT":
            angles = np.rad2deg(np.unwrap(np.deg2rad(rows[:, 1:]), axis=0))
            stats.update(sd_roll_pitch_yaw_deg=angles.std(axis=0).tolist(),
                         range_roll_pitch_yaw_deg=np.ptp(angles, axis=0).tolist())
        elif kind == "GPS":
            stats.update(fix_counts=dict(Counter(map(int, rows[:, 1]))),
                         median_satellites=np.median(rows[:, 4]), **scatter(rows))
        else:
            stats["counter_change"] = rows[-1, 1]-rows[0, 1]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--seconds", type=float, default=600)
    args = parser.parse_args()
    print(json.dumps(analyse(args.file, args.start, args.seconds), indent=2, allow_nan=False))
