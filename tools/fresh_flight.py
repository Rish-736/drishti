"""Run from the DRISHTI repository. Inputs are local logs. No telemetry output."""
import json
from pathlib import Path
import argparse
from tools.flight_segments import inspect
import numpy as np
from scipy.spatial.transform import Rotation
from pymavlink import DFReader
from tools import velocity_residual as v
from navcore.events import GnssFix
from navcore.dataflash import read_bin
from navcore.frames import GRAVITY_NED
G = GRAVITY_NED[2]
LIMIT = 0.3038

def unit(x):
    norm = np.linalg.norm(x)
    if not np.isfinite(norm) or norm < 1e-08:
        raise ValueError('invalid orientation reference')
    return x / norm

def analyze(path, seg, floor, *, stride_us=10_000_000, receiver=None):
    arm = int(seg['arm_s'] * 1000000.0)
    end = int(seg['disarm_s'] * 1000000.0)
    reader = DFReader.DFReader_binary(str(path))
    imu = []
    mag = []
    decl = 0.0
    speeds = []
    receiver = v.choose_receiver(seg) if receiver is None else receiver
    try:
        while (m := reader.recv_match(type=['PARM', 'IMU', 'MAG', 'GPS'])) is not None:
            if m.get_type() == 'PARM':
                if m.TimeUS <= arm and m.Name == 'COMPASS_DEC':
                    decl = m.Value
                continue
            if m.get_type() == 'GPS':
                if m.I == receiver and arm <= m.TimeUS < end and (m.Status >= 3) and np.isfinite(m.Spd) and (m.Spd >= 0) and np.isfinite(m.GCrs):
                    course = np.radians(m.GCrs)
                    speeds.append((m.TimeUS, m.Spd * np.cos(course), m.Spd * np.sin(course)))
                continue
            if m.I or not max(floor, arm - 120000000) <= m.TimeUS < end:
                continue
            if m.get_type() == 'MAG' and m.Health:
                mag.append([m.TimeUS, m.MagX, m.MagY, m.MagZ])
            elif m.get_type() == 'IMU' and m.AH and m.GH:
                imu.append([m.TimeUS, m.AccX, m.AccY, m.AccZ, m.GyrX, m.GyrY, m.GyrZ])
    finally:
        reader.close()
    imu = np.array(imu)
    mag = np.array(mag)
    if imu.size == 0 or mag.size == 0:
        raise ValueError('missing sensors')
    pre = imu[imu[:, 0] < arm]
    if len(pre) < 50 or np.std(np.linalg.norm(pre[:, 1:4], axis=1)) > v.REST_SETTLED_LIMIT:
        raise ValueError('pre-arm data')
    block = v._quietest_block(pre)
    if block is None:
        raise ValueError('no stationary interval')
    t0 = block[-1, 0]
    f = block[:, 1:4].mean(axis=0)
    down = -unit(f)
    mblock = mag[(mag[:, 0] >= block[0, 0]) & (mag[:, 0] <= t0), 1:]
    if not len(mblock):
        raise ValueError('no compass')
    field = unit(mblock.mean(axis=0))
    east = unit(np.cross(down, field))
    rot = Rotation.from_rotvec([0, 0, decl]) * Rotation.from_matrix(np.stack([np.cross(east, down), east, down]))
    ref = rot.apply(field)
    bias = f + down * G
    gyro_bias = block[:, 4:].mean(axis=0)
    ts = []
    accel = []
    prev = t0
    for row in imu[imu[:, 0] > t0]:
        t = row[0]
        dt = (t - prev) * 1e-06
        prev = t
        if dt <= 0 or dt > 0.5:
            raise ValueError('IMU gap')
        force = row[1:4] - bias
        correction = np.zeros(3)
        if abs(np.linalg.norm(force) - G) < 1:
            correction += 0.5 * np.cross(-unit(force), rot.inv().apply([0, 0, 1]))
        j = mag[:, 0].searchsorted(t, 'right') - 1
        if j >= 0 and t - mag[j, 0] < 200000 and (np.linalg.norm(mag[j, 1:]) > 0):
            vertical = rot.inv().apply([0, 0, 1])
            correction += 0.5 * vertical * np.dot(vertical, np.cross(unit(mag[j, 1:]), rot.inv().apply(ref)))
        rot = rot * Rotation.from_rotvec((row[4:] - gyro_bias + correction) * dt)
        ts.append(t)
        accel.append(rot.apply(force) + GRAVITY_NED)
    fixes = [e for e in read_bin(path, gps=receiver, imu=0, start_us=arm, stop_us=end).events if isinstance(e, GnssFix) and e.usable]
    if len(fixes) < 4:
        raise ValueError('insufficient usable GPS fixes')
    t, p = v.fix_table(fixes)
    ts = np.array(ts)
    accel = np.array(accel)
    results = []
    for anchor in np.arange(t[0] + 2000000.0, t[-1] - 2000000.0 + 1, stride_us):
        mask = (t > anchor) & (t <= anchor + 2000000.0)
        row = {'boot_s': anchor / 1000000.0}
        results.append(row)
        use = (t >= anchor - 2000000.0) & (t <= anchor)
        if mask.sum() < 4 or use.sum() < 4:
            row['unavailable'] = 'insufficient GPS samples'
            continue
        recent = [g for g in speeds if anchor - 400000 <= g[0] <= anchor]
        if not recent:
            row['unavailable'] = 'stale receiver velocity'
            continue
        vel = np.array([*recent[-1][1:], 0.0])
        pos = p[t.searchsorted(anchor, side='right') - 1].copy()
        ix = np.where((ts >= anchor) & (ts <= anchor + 2000000.0))[0]
        if not len(ix):
            row['unavailable'] = 'missing IMU window'
            continue
        pred = []
        last = anchor
        prior = None
        for i in ix:
            dt = (ts[i] - last) * 1e-06
            last = ts[i]
            a = accel[i] if prior is None else (prior + accel[i]) / 2
            pos = pos + vel * dt + a * dt * dt / 2
            vel = vel + a * dt
            prior = accel[i]
            pred.append(pos)
        ids = ts[ix].searchsorted(t[mask], side='right') - 1
        ok = ids >= 0
        if ok.sum() < 4:
            row['unavailable'] = 'insufficient aligned fixes'
            continue
        slope = np.polyfit((t[mask][ok] - anchor) / 1000000.0, np.asarray(pred)[ids[ok], :2] - p[mask][ok, :2], 1)[0]
        row.update(clean_m_s=float(np.linalg.norm(slope)), ramp_m_s=float(np.linalg.norm(slope - [0.5, 0])))
    return results

def evaluate_log(path):
    inventory = inspect(path)
    segments = []
    previous_disarm = 0
    for segment in inventory["segments"]:
        row = {"arm_s": segment["arm_s"], "classification": segment["verdict"]}
        if segment["verdict"] == "flight":
            try:
                if v.choose_receiver(segment) is None:
                    raise ValueError("no eligible receiver")
                windows = analyze(path, segment, previous_disarm)
                eligible = [w for w in windows if "clean_m_s" in w]
                row.update(windows=windows, scored=len(eligible),
                           clean_alerts=sum(w["clean_m_s"] >= LIMIT for w in eligible),
                           ramp_alerts=sum(w["ramp_m_s"] >= LIMIT for w in eligible))
                if not eligible:
                    row["unavailable"] = "no eligible two-second windows"
            except ValueError as exc:
                row["unavailable"] = str(exc)
        previous_disarm = int(segment["disarm_s"] * 1e6)
        segments.append(row)
    return {"firmware": inventory["firmware"], "threshold_m_s": LIMIT,
            "window_s": 2, "stride_s": 10, "north_ramp_m_s": 0.5,
            "segments": segments}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--out", type=Path, help="new JSON report file")
    args = parser.parse_args()
    if args.log.suffix.lower() != ".bin" or not args.log.is_file():
        parser.error("Supply an existing DataFlash BIN file")
    if args.out and (args.out.exists() or args.out.suffix.lower() != ".json"):
        parser.error("Choose a new .json file for the report")
    report = evaluate_log(args.log)
    content = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as output:
            output.write(content + "\n")
    print(content)


if __name__ == "__main__":
    main()

