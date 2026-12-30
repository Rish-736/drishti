"""Measure whether an inertial witness separates a velocity-ramp spoof from clean flight.

The question this answers is not whether the residual grows under a spoof. It
must: the injection adds a constant velocity offset and the witness never sees
the GNSS channel after it is anchored, so a difference is arithmetic, not
evidence. The question is whether the injected rate is larger than the witness's
own drift over the same interval. A monitor whose drift exceeds the attack it is
looking for cannot report anything useful, however clean the arithmetic.

So the clean case is the measurement. Each anchor is propagated against the
recorded fixes to give the drift the witness accumulates on its own, and the
injected case is run beside it with identical inertial data. The separation
between the two distributions is the result.

Three properties of the recordings shape what can be concluded:

* Attitude in an ArduPilot log is EKF3 output, which fused the GNSS being
  checked. Using it makes the witness non-independent, so every figure here is
  an upper bound on what an independent attitude source would achieve. The run
  sets `allow_gnss_aided_attitude` explicitly and records it in the output so
  the bound is not mistaken for a result.
* IMU is logged at 25 Hz and attitude at 10 Hz. Both are log rates, not sensor
  rates, so the integrator sees a decimated signal.
* The accelerometer carries a bias of order 0.2 m/s^2 per horizontal axis. Left
  alone it dominates everything else, growing the position error as t^2. It is
  estimated here from the aircraft's own pre-arm rest period, which is the
  calibration a deployed monitor would have available, and the uncompensated
  case is reported beside it so the size of the effect stays visible.

Positions are offsets from the first valid fix of the window. Nothing is
transmitted, no recording is modified, and the output carries relative
distances and elapsed times only.

Example:
    python tools/velocity_residual.py artifacts/precise-segments.json \\
        data/private/flights --out artifacts/velocity-residual.json
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from detector.strapdown3d import AttitudeMode, Strapdown3D
from navcore import dataflash
from navcore.events import Attitude, GnssFix, ImuSample
from navcore.frames import GRAVITY_NED, quat_to_rotation

RAMP_M_S = 0.5              # matches offline_replay.variant's ramp
HORIZONS_S = (2.0, 3.0, 5.0, 7.5, 10.0, 20.0, 30.0)
ANCHOR_STRIDE_S = 10.0      # spacing between anchors within one flight
VELOCITY_HALF_WINDOW_US = 2_000_000
REST_WINDOW_S = 120.0       # pre-arm span searched for a calibration period
REST_BLOCK_S = 10.0         # length of the quiet block the estimate is taken from
REST_GYRO_LIMIT = 0.01      # rad/s, median over the block
REST_ACCEL_STD_LIMIT = 0.05  # m/s^2, spread of specific-force magnitude in the block
REST_SETTLED_LIMIT = 0.10    # m/s^2, spread over the whole pre-arm window
MIN_REST_BLOCK_S = 2.0
MIN_REST_SAMPLES = 50
MIN_FIXES_IN_HORIZON = 4
MIN_FIX_RATE_HZ = 1.0


def choose_receiver(segment):
    """Pick the receiver with the best 3D record, as replay_sweep does."""
    usable = {int(i): g for i, g in segment["gnss"].items()
              if g.get("rate_hz") and g["rate_hz"] >= MIN_FIX_RATE_HZ and g["fix_3d"] >= 2}
    if not usable:
        return None
    return max(usable, key=lambda i: (usable[i]["fix_fraction"], usable[i]["records"]))


def _quietest_block(rows, span_s=REST_BLOCK_S):
    """The stillest contiguous block of pre-arm samples, or None if none is still.

    A single bump -- someone setting the aircraft down, a gust against a prop --
    raises the peak over a whole minute of genuine rest, so the peak is the wrong
    test. The block is scored on the 90th percentile of its rotation rate
    instead, which survives one spike but not a block that was moving for part
    of its length. The median would not: it is satisfied by any block that is
    still for half its samples, which is how a block straddling the end of a taxi
    comes to look like rest.
    """
    if len(rows) < MIN_REST_SAMPLES:
        return None
    span_us = span_s * 1e6
    magnitude = np.linalg.norm(rows[:, 4:7], axis=1)
    best, best_score = None, None
    for start in range(len(rows)):
        stop = int(np.searchsorted(rows[:, 0], rows[start, 0] + span_us, side="right"))
        if stop - start < MIN_REST_SAMPLES:
            continue
        score = float(np.percentile(magnitude[start:stop], 90))
        if best_score is None or score < best_score:
            best, best_score = (start, stop), score
    if best is None:
        return None
    window = rows[best[0]:best[1]]
    if (best_score > REST_GYRO_LIMIT
            or float(np.linalg.norm(window[:, 1:4], axis=1).std()) > REST_ACCEL_STD_LIMIT):
        return None
    return window


def rest_bias(path, imu, arm_us, window_s=REST_WINDOW_S, floor_us=0):
    """Accelerometer bias in the body frame, from the pre-arm rest period.

    At rest the specific force should read the reverse of gravity rotated into
    the body frame. Whatever is left over is bias, and it is the single largest
    error in the propagation that follows. Returns `None` when the aircraft was
    not still enough for the estimate to mean anything, rather than returning a
    number computed over a taxi or a hand carry.
    """
    from pymavlink import DFReader
    reader = DFReader.DFReader_binary(str(path))
    # `floor_us` is the previous disarm. Without it the window before a second
    # arming holds the end of the previous flight, and no part of that is rest.
    start_us = max(0, floor_us, arm_us - int(window_s * 1e6))
    samples, attitudes = [], []
    try:
        while (m := reader.recv_match(type=["IMU", "ATT"])) is not None:
            if m.TimeUS < start_us or m.TimeUS >= arm_us:
                continue
            if m.get_type() == "ATT":
                attitudes.append((m.TimeUS, math.radians(m.Roll),
                                  math.radians(m.Pitch), math.radians(m.Yaw)))
            elif m.I == imu:
                samples.append((m.TimeUS, m.AccX, m.AccY, m.AccZ,
                                m.GyrX, m.GyrY, m.GyrZ))
    finally:
        reader.close()
    if len(samples) < MIN_REST_SAMPLES or not attitudes:
        return None, {"reason": "insufficient pre-arm data",
                      "imu_samples": len(samples), "attitudes": len(attitudes)}
    rows = np.array(samples)
    settled = float(np.linalg.norm(rows[:, 1:4], axis=1).std())
    if settled > REST_SETTLED_LIMIT:
        # A quiet couple of seconds can always be found inside a minute of
        # handling, and a bias taken from it is not the aircraft's bias. The
        # whole pre-arm window has to have been still, which is also the
        # condition a monitor can check for itself before arming.
        return None, {"reason": "pre-arm window not settled",
                      "pre_arm_accel_magnitude_std_mps2": round(settled, 5),
                      "limit_mps2": REST_SETTLED_LIMIT,
                      "pre_arm_samples": len(rows)}
    block = _quietest_block(rows)
    if block is None:
        whole = float(np.median(np.linalg.norm(rows[:, 4:7], axis=1)))
        return None, {"reason": "airframe not at rest",
                      "gyro_median_radps": round(whole, 5),
                      "pre_arm_samples": len(rows)}
    gyro_p90 = float(np.percentile(np.linalg.norm(block[:, 4:7], axis=1), 90))
    accel_spread = float(np.linalg.norm(block[:, 1:4], axis=1).std())

    from navcore.frames import euler_to_quat
    times = np.array([a[0] for a in attitudes])
    residuals = []
    for row in block:
        index = min(int(np.searchsorted(times, row[0])), len(attitudes) - 1)
        if abs(attitudes[index][0] - row[0]) > 150_000:
            continue
        rotation = quat_to_rotation(euler_to_quat(*attitudes[index][1:]))
        residuals.append(row[1:4] - rotation.T @ (-np.asarray(GRAVITY_NED)))
    if len(residuals) < MIN_REST_SAMPLES:
        return None, {"reason": "no attitude within 150 ms of enough samples"}
    residuals = np.array(residuals)
    return residuals.mean(axis=0), {
        "samples": len(residuals),
        "block_s": round(float(block[-1, 0] - block[0, 0]) / 1e6, 1),
        "pre_arm_accel_magnitude_std_mps2": round(settled, 5),
        "gyro_p90_radps": round(gyro_p90, 5),
        "accel_magnitude_std_mps2": round(accel_spread, 5),
        "bias_body_mps2": [round(float(v), 5) for v in residuals.mean(axis=0)],
        "bias_std_mps2": [round(float(v), 5) for v in residuals.std(axis=0)],
    }


def fix_table(events):
    times = np.array([e.t_us for e in events if isinstance(e, GnssFix)], dtype=np.float64)
    points = np.array([e.position_ned_m for e in events if isinstance(e, GnssFix)])
    return times, points


def anchor_velocity(times, points, t_us, half_us=VELOCITY_HALF_WINDOW_US):
    """Velocity at the anchor, from the recorded fixes around it.

    Dead reckoning cannot supply its own starting velocity, so it comes from the
    channel under test. That is admissible only because the anchor is taken
    before the attack begins, which is the assumption the whole method rests on
    and the one a deployed monitor has to arrange by anchoring on the ground.
    """
    inside = (times >= t_us - half_us) & (times <= t_us + half_us)
    if inside.sum() < 4:
        return None
    relative = (times[inside] - t_us) / 1e6
    return np.array([np.polyfit(relative, points[inside, axis], 1)[0] for axis in range(3)])


def propagate(events, anchor_us, horizon_us, start, velocity, bias, ramp_m_s):
    """Residuals between the witness and the observed fixes after one anchor.

    `ramp_m_s` is added to the northing of every observed fix from the anchor
    onward, which is the attack. The witness is handed no fix after the anchor
    in either case, so the inertial trajectory is identical between runs and the
    comparison isolates the channel.

    The witness state is read at the last inertial sample before the fix, not
    interpolated to the fix, so each residual carries up to one inertial
    interval of lag -- 40 ms here, which is 0.16 m at 4 m/s. That is a roughly
    constant offset, so it inflates the residual magnitudes and leaves the
    slopes alone. The slope is what the separation is measured on.
    """
    witness = Strapdown3D(AttitudeMode.GYRO_PROPAGATED, allow_gnss_aided_attitude=True)
    anchored, rows, invalid = False, [], 0
    for event in events:
        if isinstance(event, Attitude):
            witness.apply_attitude(event)
        elif isinstance(event, ImuSample):
            if not anchored and event.t_us >= anchor_us:
                witness.set_state(anchor_us, start, velocity)
                anchored = True
            if anchored:
                state = witness.apply_imu(ImuSample(
                    event.t_us, event.specific_force_body_mps2 - bias,
                    event.angular_rate_body_radps, event.quality))
                if not state.valid:
                    invalid += 1
        elif isinstance(event, GnssFix) and anchored:
            if event.t_us > anchor_us + horizon_us:
                break
            if not witness.initialised:
                continue
            observed = np.array(event.position_ned_m, dtype=np.float64)
            observed[0] += ramp_m_s * (event.t_us - anchor_us) / 1e6
            rows.append((event.t_us, witness.position_ned_m - observed))
    return rows, invalid


def summarise(rows, anchor_us):
    if len(rows) < MIN_FIXES_IN_HORIZON:
        return None
    elapsed = np.array([(t - anchor_us) / 1e6 for t, _ in rows])
    residual = np.array([r for _, r in rows])
    horizontal = np.hypot(residual[:, 0], residual[:, 1])
    return {
        "fixes": len(rows),
        "final_horizontal_m": round(float(horizontal[-1]), 3),
        "peak_horizontal_m": round(float(horizontal.max()), 3),
        "north_slope_m_s": round(float(np.polyfit(elapsed, residual[:, 0], 1)[0]), 4),
        "east_slope_m_s": round(float(np.polyfit(elapsed, residual[:, 1], 1)[0]), 4),
    }


def evaluate(path, segment, horizons=HORIZONS_S):
    receiver = choose_receiver(segment)
    if receiver is None:
        return {"skipped": "no receiver with a usable 3D fix rate"}
    arm_us = int(segment["arm_s"] * 1e6)
    stop_us = int((segment["arm_s"] + segment["armed_s"]) * 1e6)
    try:
        recording = dataflash.read_bin(path, gps=receiver, imu=0,
                                       start_us=arm_us, stop_us=stop_us)
    except ValueError as exc:
        return {"skipped": str(exc), "receiver": receiver}
    events = recording.events
    times, points = fix_table(events)
    if len(times) < MIN_FIXES_IN_HORIZON:
        return {"skipped": "too few valid fixes", "receiver": receiver}

    bias, calibration = rest_bias(path, 0, arm_us,
                                  floor_us=int(segment.get("previous_disarm_s", 0) * 1e6))
    report = {"receiver": receiver, "fixes": len(times),
              "window_s": round(segment["armed_s"], 1),
              "imu_rate_hz": recording.rates_hz.get("IMU"),
              "attitude_rate_hz": recording.rates_hz.get("ATT"),
              "calibration": calibration, "anchors": []}
    if bias is None:
        report["calibrated"] = False
        bias = np.zeros(3)
    else:
        report["calibrated"] = True

    first, last = times[0], times[-1]
    for horizon in horizons:
        horizon_us = int(horizon * 1e6)
        anchor = first + VELOCITY_HALF_WINDOW_US
        while anchor + horizon_us <= last:
            velocity = anchor_velocity(times, points, anchor)
            if velocity is None:
                anchor += int(ANCHOR_STRIDE_S * 1e6)
                continue
            start = np.array([np.interp(anchor, times, points[:, axis]) for axis in range(3)])
            entry = {"horizon_s": horizon, "offset_s": round((anchor - first) / 1e6, 1)}
            for label, correction, ramp in (("clean", bias, 0.0),
                                            ("ramp", bias, RAMP_M_S),
                                            ("clean_uncalibrated", np.zeros(3), 0.0)):
                rows, invalid = propagate(events, int(anchor), horizon_us,
                                          start, velocity, correction, ramp)
                outcome = summarise(rows, anchor)
                if outcome is not None:
                    outcome["invalid_steps"] = invalid
                entry[label] = outcome
            if entry["clean"] is not None and entry["ramp"] is not None:
                report["anchors"].append(entry)
            anchor += int(ANCHOR_STRIDE_S * 1e6)
    return report


def drift_rate(entry, case):
    """The statistic a monitor would threshold: horizontal residual rate.

    Direction-agnostic, because a monitor does not know which way an attack
    pushes, and a rate rather than a distance because the distance inherits the
    sampling lag and the rate does not.
    """
    side = entry.get(case)
    if side is None:
        return None
    return math.hypot(side["north_slope_m_s"], side["east_slope_m_s"])


def separation(reports, horizon, case="clean", attack="ramp", calibrated_only=True):
    """How well the clean and attacked distributions come apart at one horizon.

    The attacked distribution is not evidence on its own. The injection adds a
    known rate and the witness sees no fix after the anchor, so the attacked
    value is the clean value shifted. What is being measured is whether that
    shift clears the clean distribution's own spread, which is why the clean
    percentiles are reported beside the rates.
    """
    clean, spoofed = [], []
    for report in reports:
        if "anchors" not in report:
            continue
        if calibrated_only and not report.get("calibrated"):
            continue
        for entry in report["anchors"]:
            if entry["horizon_s"] != horizon:
                continue
            quiet, loud = drift_rate(entry, case), drift_rate(entry, attack)
            if quiet is None or loud is None:
                continue
            clean.append(quiet)
            spoofed.append(loud)
    if not clean:
        return None
    clean, spoofed = np.array(clean), np.array(spoofed)
    thresholds = np.unique(np.concatenate([clean, spoofed]))
    curve = [(float(t), float((clean >= t).mean()), float((spoofed >= t).mean()))
             for t in thresholds]
    combined = np.concatenate([clean, spoofed])
    order = combined.argsort(kind="stable")
    ranks = np.empty(len(combined), dtype=np.float64)
    ranks[order] = np.arange(1, len(combined) + 1)
    # Tied values must share the mean of the ranks they span. Without this two
    # identical distributions score a perfect 1.0, because the order the sort
    # happened to produce is read as a real difference.
    sorted_values = combined[order]
    start = 0
    for index in range(1, len(sorted_values) + 1):
        if index == len(sorted_values) or sorted_values[index] != sorted_values[start]:
            if index - start > 1:
                ranks[order[start:index]] = (start + 1 + index) / 2
            start = index
    auc = float((ranks[len(clean):].sum() - len(spoofed) * (len(spoofed) + 1) / 2)
                / (len(spoofed) * len(clean)))

    def at(limit):
        allowed = [row for row in curve if row[1] <= limit]
        if not allowed:
            return {"false_positive_rate": limit, "detection_rate": 0.0,
                    "threshold_m_s": None}
        best = max(row[2] for row in allowed)
        return {"false_positive_rate": limit,
                "detection_rate": round(best, 4),
                "threshold_m_s": round(min(row[0] for row in allowed
                                           if row[2] == best), 4)}

    return {
        "horizon_s": horizon,
        "anchors": len(clean),
        "injected_error_at_horizon_m": round(RAMP_M_S * horizon, 2),
        "auc": round(auc, 4),
        "clean_rate_m_s": {f"p{q}": round(float(np.percentile(clean, q)), 4)
                           for q in (50, 90, 95, 99, 100)},
        "attacked_rate_m_s": {"p05": round(float(np.percentile(spoofed, 5)), 4),
                              "p50": round(float(np.median(spoofed)), 4)},
        "operating_points": [at(limit) for limit in (0.01, 0.05, 0.10)],
    }


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("segments", type=Path, help="JSON written by flight_segments.py")
    cli.add_argument("logs", type=Path, help="directory holding the BIN files")
    cli.add_argument("--out", type=Path, help="write the full report as JSON")
    cli.add_argument("--horizons", type=float, nargs="+", default=list(HORIZONS_S),
                     help="seconds of propagation to measure after each anchor")
    args = cli.parse_args(argv)

    reports = []
    for entry in json.loads(args.segments.read_text(encoding="utf-8")):
        path = args.logs / entry["log"]
        if not path.is_file():
            raise SystemExit(f"Missing recording: {path}")
        previous_disarm_s = 0.0
        for index, segment in enumerate(entry["segments"]):
            segment = dict(segment, previous_disarm_s=previous_disarm_s)
            previous_disarm_s = segment["disarm_s"]
            if segment["verdict"] != "flight":
                continue
            report = evaluate(path, segment, tuple(args.horizons))
            reports.append({"log": entry["log"], "segment": index, **report})
            if "skipped" in report:
                print(f"{entry['log']} seg {index}: skipped, {report['skipped']}")
                continue
            note = "calibrated" if report["calibrated"] else \
                f"uncalibrated ({report['calibration'].get('reason')})"
            print(f"{entry['log']} seg {index}: GPS.{report['receiver']} "
                  f"{report['fixes']} fixes, {len(report['anchors'])} anchors, {note}")
    print()
    print("Separation of the clean and attacked drift-rate distributions.")
    print("Calibrated flights only. Attitude is EKF3 output, so these are upper bounds.")
    header = (f"{'horizon':>8} {'anchors':>8} {'AUC':>7} {'clean p90':>10} "
              f"{'attacked p50':>13} {'TPR@1%':>7} {'TPR@5%':>7} {'thr@5%':>7} "
              f"{'TPR@10%':>8} {'error@horizon':>14}")
    print(header)
    summaries = []
    for horizon in sorted(args.horizons):
        found = separation(reports, horizon)
        if found is None:
            continue
        summaries.append(found)
        points = {p["false_positive_rate"]: p for p in found["operating_points"]}
        print(f"{horizon:8.1f} {found['anchors']:8d} {found['auc']:7.4f} "
              f"{found['clean_rate_m_s']['p90']:10.3f} "
              f"{found['attacked_rate_m_s']['p50']:13.3f} "
              f"{points[0.01]['detection_rate']:7.3f} "
              f"{points[0.05]['detection_rate']:7.3f} "
              f"{str(points[0.05]['threshold_m_s']):>7} "
              f"{points[0.10]['detection_rate']:8.3f} "
              f"{found['injected_error_at_horizon_m']:13.2f} m")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"flights": reports, "separation": summaries},
                                       indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
