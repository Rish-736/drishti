"""Score disarmed stationary runs. SIM truth is used only after the monitor runs."""
import json
import math
import sys
from pathlib import Path

from pymavlink import DFReader


def north_change(samples):
    return (samples[-1].Lat - samples[0].Lat) * 111320


def stationary_alarm(fixes, threshold=3.0):
    """Only applicable on a physically secured stationary fixture."""
    origin = None
    for m in fixes:
        if m.Status < 3:
            origin = None
            continue
        if origin is None:
            origin = m
        north = north_change([origin, m])
        east = (m.Lng-origin.Lng) * 111320 * math.cos(math.radians(origin.Lat))
        if math.hypot(north, east) >= threshold:
            return m.TimeUS / 1e6
    return None


def score(path):
    kinds = ["GPS", "POS", "SIM", "XKF4", "ERR", "MSG", "ARM", "PARM"]
    data = {k: [] for k in kinds}
    reader = DFReader.DFReader_binary(str(path))
    try:
        while (m := reader.recv_match(type=kinds)) is not None:
            k = m.get_type()
            if k == "ARM" and m.ArmState:
                raise ValueError("Expected a disarmed run")
            if k == "XKF4" and m.C != m.PI:
                continue
            if 50_000_000 <= m.TimeUS < 80_000_000:
                data[k].append(m)
    finally:
        reader.close()
    gps, xkf = data["GPS"], data["XKF4"]
    if any(len(data[k]) < 2 for k in kinds[:4]):
        raise ValueError("Incomplete test log")
    warning = stationary_alarm(gps)
    def first(records):
        return next((m.TimeUS / 1e6 for m in records), None)

    coverage = {}
    for k in kinds[:4]:
        times = [50_000_000] + [m.TimeUS for m in data[k]] + [80_000_000]
        coverage[k] = round(max(b-a for a, b in zip(times, times[1:])) / 1e6, 3)
    return dict(file=Path(path).name, max_gap_s=coverage,
                north_m={k: round(north_change(data[k]), 3) for k in kinds[:3]},
                first_stationary_alarm_s=warning,
                first_bad_fix_s=first(m for m in gps if m.Status < 3),
                first_gps_flag_s=first(m for m in xkf if m.GPS),
                peak_sp=max(m.SP for m in xkf), peak_sv=max(m.SV for m in xkf),
                check_s=first(m for m in data["ERR"] if m.Subsys == 16 and m.ECode == 2),
                failsafe_s=first(m for m in data["ERR"] if m.Subsys == 17 and m.ECode),
                messages=[m.Message for m in data["MSG"]])


if __name__ == "__main__":
    print(json.dumps([score(p) for p in sys.argv[1:]], indent=2))
