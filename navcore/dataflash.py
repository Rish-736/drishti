"""Offline ArduPilot DataFlash adapter. TimeUS is log time, not RF sample time."""
from collections import Counter
from dataclasses import dataclass
import math

from navcore.events import (Attitude, AttitudeSource, FixValidity, GnssFix,
                            ImuSample, Quality, merge, realised_rate_hz)
from navcore.frames import LocalTangent, euler_to_quat


@dataclass(frozen=True)
class Recording:
    events: tuple
    counts: dict
    rates_hz: dict
    skipped: dict
    camera_us: dict  # diagnostic side channel, never detector input


def adapt(messages, *, gps, imu, start_us=0, stop_us=None):
    """Select explicit instances and a half-open boot-time window.

    A local origin requires a valid 3D solution. Count earlier outages separately.
    ATT has no reliable reset counter here and is diagnostic only.
    """
    if min(gps, imu, start_us) < 0 or (stop_us is not None and stop_us <= start_us):
        raise ValueError("Invalid instance or time window")
    streams = {k: [] for k in ("GPS", "ATT", "IMU")}
    camera = {"CAM": [], "TRIG": []}
    skipped, last = Counter(), {}
    origin = None
    for m in messages:
        k = m.get_type()
        if k not in streams and k not in camera:
            continue
        if (k == "GPS" and m.I != gps) or (k == "IMU" and m.I != imu):
            continue
        t = m.TimeUS
        if t < last.get(k, 0):
            raise ValueError(f"{k} clock went backwards, split the recording")
        duplicate = last.get(k) == t
        last[k] = t
        if t < start_us or (stop_us is not None and t >= stop_us):
            continue
        if k in camera:
            camera[k].append(t)
            continue
        if duplicate:
            skipped[k + "_duplicate"] += 1
            continue
        if k == "ATT":
            q = euler_to_quat(*map(math.radians, (m.Roll, m.Pitch, m.Yaw)))
            event = Attitude(t, q, AttitudeSource.GNSS_AIDED_FILTER)
        elif k == "IMU":
            health = (getattr(m, "AH", None), getattr(m, "GH", None))
            quality = (Quality.INVALID if 0 in health else
                       Quality.NOMINAL if health == (1, 1) else Quality.DEGRADED)
            event = ImuSample(t, [m.AccX, m.AccY, m.AccZ],
                              [m.GyrX, m.GyrY, m.GyrZ], quality)
        else:
            point = m.Lat, m.Lng, m.Alt
            if not (-90 <= m.Lat <= 90 and -180 <= m.Lng <= 180
                    and math.isfinite(m.Alt)) or m.Lat == m.Lng == 0:
                skipped["invalid_coordinates"] += 1
                continue
            status = m.Status if m.Status in range(2, 7) else 0
            if origin is None:
                if status < 3:
                    skipped["before_origin"] += 1
                    continue
                origin = LocalTangent(*point)
            event = GnssFix(t, origin.to_ned(*point), FixValidity(min(status, 4)),
                            satellites=m.NSats,
                            quality=Quality.NOMINAL if status >= 3 else Quality.INVALID)
        streams[k].append(event)
    if origin is None or not streams["IMU"]:
        raise ValueError("Need selected IMU and a valid 3D GPS origin in window")
    return Recording(merge(*streams.values()),
                     {k: len(v) for k, v in streams.items()},
                     {k: realised_rate_hz(v) for k, v in streams.items()},
                     dict(skipped), {k: tuple(v) for k, v in camera.items()})


def read_bin(path, **options):
    from pymavlink import DFReader
    reader = DFReader.DFReader_binary(str(path))
    kinds = ["GPS", "ATT", "IMU", "CAM", "TRIG"]
    try:
        return adapt(iter(lambda: reader.recv_match(type=kinds), None), **options)
    finally:
        reader.close()
