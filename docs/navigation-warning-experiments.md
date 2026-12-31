# Navigation warning experiments

The current scorer uses the receiver's latest ground speed and course, raw IMU and compass attitude, a two-second horizontal residual slope and a threshold of 0.3038 m/s. These offline experiments change the reported north position at 0.5 m/s and retain the receiver's recorded velocity. Counts on unchanged flight recordings describe alerts with no injected fault. Absolute flight position was unavailable.

## Single-window baseline and lookback experiment

We sampled one two-second window every ten seconds. On eight eligible flight segments from five files, receiver velocity produced 23 unchanged-data alerts and 96 injected-drift hits per 101 windows. Estimating initial velocity by fitting two seconds of past positions produced 40 alerts and 90 hits on the same windows. Two disarmed balcony recordings contributed 28 and 38 usable windows after separate two-minute calibrations. The scorer flagged four unchanged windows in the first and zero in the second. All 66 paired injections triggered an alert.

A candidate adjusted the signed horizontal residual by adding half the preceding two seconds' GPS position slope minus mean receiver velocity (half the difference). It removed one balcony alert and two flight alerts. Its performance depended strongly on the assumed onset. Times below are relative to the beginning of the scored window.

| Drift onset | Balcony hits, original / adjusted (66) | Flight hits, original / adjusted (101) | Original hits lost |
|---|---:|---:|---:|
| At scoring start | 66 / 66 | 96 / 97 | 0 |
| One second earlier | 66 / 65 | 96 / 82 | 15 |
| Three seconds earlier | 66 / 23 | 96 / 49 | 90 |

The default retained the original rule. A drift already present in the reference period can be partly subtracted by the adjustment.

## Confirmation experiment

At each original ten-second anchor, score three adjacent, non-overlapping two-second windows. The injected ramp persists through the six-second episode. Each window uses its own past receiver velocity and the unchanged threshold. A constant position offset cancels in the slope, so adding the ramp slope to each window is equivalent to one continuous position ramp across the episode. Compare the first qualifying window against the first pair of consecutive qualifying windows. Reset at each episode. Exclude incomplete episodes from both arms.

| Data | Complete episodes | Unchanged-data alerts, single / pair | Drift hits, single / pair |
|---|---:|---:|---:|
| Balcony recording A | 28 | 15 / 4 | 28 / 28 |
| Balcony recording B | 37 | 0 / 0 | 37 / 37 |
| Recorded flight segments | 101 | 50 / 17 | 101 / 92 |

One trailing balcony episode was incomplete. Earlier single-window results count only the first window at each anchor. Here each policy has up to three chances to warn. Counts represent episodes with a warning, not the number of warning messages per flight hour.

All 65 confirmed balcony ramps first warned at four seconds. Of the flight ramps, 88 confirmed at four seconds, four at six seconds and nine had no confirmation within six seconds. For every confirmed ramp the extra delay versus the first single alert was two seconds. The corresponding injected offsets at confirmation were two or three metres. Times are nominal window-end times, assume onset aligned to the start of an episode, and exclude telemetry and processing latency. These fixed observations do not establish a miss for the remainder of a longer drift. Confirmation remains experimental.

## Run on a local recording

From the repository root, run one of the commands below. Select the logged receiver instance explicitly for a disarmed stationary recording. Results print to standard output. Raw recordings remain private.

```sh
python -m tools.confirmation_check data/private/flight.BIN
python -m tools.confirmation_check data/private/bench.BIN --stationary-gps 1
python -m unittest discover -s tests
```
