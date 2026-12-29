"""Screen local ArduPilot DataFlash files by sampling, without exporting positions.

Reads either full BIN files or separately cached byte ranges. Offsets are file
positions, not time fractions. A sample cannot rule out flight elsewhere.
"""
import argparse
import csv
import json
import math
import re
import struct
from collections import Counter
from pathlib import Path
from statistics import median

from pymavlink import DFReader

SYNC = b"\xa3\x95"
FMT = struct.Struct("<BB4s16s64s")
KEEP = {"GPS", "CTUN", "ATT", "IMU", "VIBE", "ARM", "EV", "POS", "BAT", "DSF"}


def ranges(size):
    """Three interior windows plus a tail window just short of the file end."""
    if size < 40000:
        return [(0, size)]
    return [(int(size * k) - 2500, 5000) for k in (.25, .5, .75)] + [(size-4500, 4096)]


def schemas(header):
    tables = {}
    for match in re.finditer(SYNC + b"\x80", header):
        if match.end() + FMT.size > len(header):
            continue
        code, length, name, types, labels = FMT.unpack_from(header, match.end())
        try:
            name, types, labels = [v.split(b"\0")[0].decode("ascii") for v in (name, types, labels)]
            if name not in KEEP or any(t not in DFReader.FORMAT_TO_STRUCT for t in types):
                continue
            fmt = DFReader.DFFormat(code, name, length, types, labels)
            if struct.calcsize(fmt.msg_struct)+3 == length and len(fmt.columns) == len(types):
                tables[code] = fmt
        except (UnicodeError, struct.error):
            continue
    return tables


def packets(block, tables):
    # Fragments may start mid-record. Require a second sync at the expected
    # offset to reject spurious byte matches. Never join two disjoint windows.
    for match in re.finditer(SYNC, block):
        start = match.start()
        if start + 3 > len(block):
            break
        fmt = tables.get(block[start+2])
        if not fmt or block[start+fmt.len:start+fmt.len+2] != SYNC:
            continue
        values = struct.unpack_from(fmt.msg_struct, block, start+3)
        yield DFReader.DFMessage(fmt, values, True, None)


def numeric(messages, name, field):
    values = [getattr(m, field, None) for m in messages if m.get_type() == name]
    return [float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(v)]


def classify(windows):
    """Heuristic shortlist. Throttle alone cannot establish flight."""
    strong = sum(w['elevated'] and w['powered'] for w in windows)
    if strong >= 2:
        return "flight candidate"
    if strong == 1:
        return "possible flight"
    if any(w['powered'] or w['armed_event'] for w in windows):
        return "power or arming only"
    if len(windows) < 4 or any(w["throttle"] is None for w in windows):
        return "inconclusive"
    return "no powered sample"


def sample(messages):
    throttles = numeric(messages, "CTUN", "ThO")
    altitude = numeric(messages, "CTUN", "Alt")
    speed = [m.Spd for m in messages if m.get_type() == 'GPS' and
             getattr(m, 'Status', 0) >= 3 and math.isfinite(getattr(m, 'Spd', math.nan))]
    throttle = median(throttles) if throttles else None
    height = median(altitude) if altitude else None
    return dict(powered=throttle is not None and throttle > .12,
                elevated=height is not None and height > 2,
                armed_event=1 in numeric(messages, 'ARM', 'ArmState') or
                            10 in numeric(messages, 'EV', 'Id'),
                throttle=throttle, height=height, speed=median(speed) if speed else None)


def maximum(windows, field):
    values = [w[field] for w in windows if w[field] is not None]
    return round(max(values), 3) if values else None


def inspect(root, name, size, active=False):
    if not re.fullmatch(r'\d+\.BIN', name, re.I):
        raise ValueError("Expected a numbered DataFlash file")
    def chunk(start, length):
        if active or size == 0:
            return b""
        if (root/name).is_file():
            with (root/name).open("rb") as stream:
                stream.seek(start)
                return stream.read(length)
        part = root/f"{name}.{start}.part"
        return part.read_bytes()[:length] if part.is_file() else b""
    tables = schemas(chunk(0, min(size, 17500)))
    windows, records = [], []
    for offset, length in ranges(size):
        raw = chunk(offset, length)
        if len(raw) != length:
            continue
        msgs = list(packets(raw, tables))
        if msgs:
            windows.append(sample(msgs))
            records.extend(msgs)
    status = "active at inventory" if active else classify(windows)
    counts = Counter(m.get_type() for m in records)
    gps = [m for m in records if m.get_type() == 'GPS']
    valid = [m for m in gps if getattr(m, "Status", 0) >= 3]
    sats = [m.NSats for m in valid if hasattr(m, 'NSats')]
    times = [m.TimeUS/1e6 for m in records if hasattr(m, "TimeUS")]
    return dict(log=int(name.split('.')[0]), bytes=size, screening=status,
                windows=len(windows), powered_high_windows=sum(w['powered'] and w['elevated'] for w in windows),
                max_window_height_m=maximum(windows, 'height'), max_window_throttle=maximum(windows, 'throttle'),
                max_window_speed_m_s=maximum(windows, 'speed'),
                sampled_span_s=round(max(times)-min(times), 2) if times else None,
                gps_records=len(gps), fixes_3d=len(valid), median_satellites=median(sats) if sats else None,
                imu_records=counts["IMU"], attitude_records=counts["ATT"], vibration_records=counts["VIBE"])


def inventory(root):
    if (root/"inventory.json").exists():
        metadata = json.loads((root/"inventory.json").read_text())
        files, active = metadata["files"], metadata["last"]
    else:
        files = {p.name:p.stat().st_size for p in root.iterdir()
                 if p.is_file() and re.fullmatch(r'\d+\.bin', p.name, re.I)}
        active = None
    if not files:
        raise ValueError("No numbered DataFlash logs")
    return [inspect(root, name, size, int(name.split('.')[0]) == active)
            for name, size in sorted(files.items())]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    rows = inventory(args.directory)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(Counter(r["screening"] for r in rows))
