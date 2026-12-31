"""Offline comparison of two-second residual alerts against consecutive confirmations."""
import argparse
from collections import Counter
import json
from pathlib import Path

from pymavlink import DFReader

from tools import fresh_flight
from tools.flight_segments import inspect
from tools.velocity_residual import choose_receiver


def first_warning(scores, required):
    """Nominal seconds from onset until the first complete qualifying sequence."""
    streak = 0
    for index, score in enumerate(scores, 1):
        streak = streak + 1 if score >= fresh_flight.LIMIT else 0
        if streak == required:
            return 2 * index
    return None


def summarize(rows):
    totals = Counter()
    for index in range(0, len(rows), 5):
        episode = rows[index:index + 3]
        if len(episode) < 3 or any('clean_m_s' not in row for row in episode):
            totals['incomplete'] += 1
            continue
        totals['episodes'] += 1
        for case in ('clean_m_s', 'ramp_m_s'):
            scores = [row[case] for row in episode]
            single = first_warning(scores, 1)
            double = first_warning(scores, 2)
            if single:
                totals[case + '_single'] += 1
            if double:
                totals[case + '_double'] += 1
                totals[f'{case}_confirmed_at_{double}s'] += 1
                totals[f'{case}_extra_delay_{double-single}s'] += 1
    return totals


def stationary_segment(path, receiver):
    """Reserve the first two minutes shared by GPS, IMU and compass for calibration."""
    reader = DFReader.DFReader_binary(str(path))
    first, last = {}, {}
    try:
        while (msg := reader.recv_match(type=['ARM', 'GPS', 'IMU', 'MAG'])) is not None:
            kind = msg.get_type()
            if kind == 'ARM':
                if msg.ArmState:
                    raise ValueError('Stationary mode requires a disarmed log')
                continue
            if kind == 'GPS':
                if msg.I != receiver or (kind not in first and msg.Status < 3):
                    continue
            elif msg.I != 0 or (kind == 'MAG' and not msg.Health):
                continue
            first.setdefault(kind, msg.TimeUS)
            last[kind] = msg.TimeUS
    finally:
        reader.close()
    if len(first) != 3:
        raise ValueError('Missing GPS fix, IMU or compass')
    start = max(first.values())
    end = min(last.values())
    if end - start < 126_000_000:
        raise ValueError('Insufficient stationary recording for calibration and scoring')
    return dict(arm_s=(start + 120_000_000)/1e6, disarm_s=end/1e6), start


def compare(path, stationary_receiver=None):
    totals = Counter()
    exclusions = []
    if stationary_receiver is not None:
        segment, floor = stationary_segment(path, stationary_receiver)
        segments = [(segment, floor, stationary_receiver)]
    else:
        segments = []
        floor = 0
        for segment in inspect(path)['segments']:
            if segment['verdict'] == 'flight':
                segments.append((segment, floor, choose_receiver(segment)))
            floor = int(segment['disarm_s'] * 1e6)
    for segment, floor, receiver in segments:
        if receiver is None:
            exclusions.append('no eligible receiver')
            continue
        try:
            rows = fresh_flight.analyze(path, segment, floor, stride_us=2_000_000,
                                        receiver=receiver)
        except ValueError as exc:
            exclusions.append(str(exc))
            continue
        totals.update(summarize(rows))
    return {'counts': dict(totals), 'excluded_segments': exclusions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--stationary-gps', type=int, metavar='INSTANCE')
    args = parser.parse_args()
    print(json.dumps(compare(args.log, args.stationary_gps), indent=2))


if __name__ == '__main__':
    main()

