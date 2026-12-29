# DRISHTI

**GNSS integrity monitoring for autonomous UAVs**

Can a drone recognise an unreliable satellite position while its GNSS receiver still reports a valid fix? DRISHTI is an engineering project investigating that question with inertial measurements and recorded navigation data.

The aim is to give an operator an early warning when the reported position disagrees with the aircraft’s measured motion. This problem has applications in civilian aviation and defence aerospace research, where reliable positioning, navigation and timing matter even when satellite reception degrades.

## Research phase

An earlier prototype compared simulated GNSS fixes with a 2-D inertial position estimate. It used a cumulative sum (CUSUM) detector to track persistent changes in the disagreement between them.

The experiment covered 64 simulated survey flights across four conditions. Each condition used the same 16 random seeds, a 240-second trajectory, a 100 Hz IMU and 1 Hz GNSS fixes.

| Test condition | Observed outcome | Median time to alert |
|---|---|---:|
| Clean flight | 0 false alerts in about 56 minutes of eligible simulated flight | — |
| Sudden 50 m position change | 16 of 16 detected | 0 s |
| Position replay with a 25 s lag | 16 of 16 detected | 3 s |
| Gradual 0.5 m/s position drift | 0 of 16 detected | — |

**Slow drift was the main failure.** In one run the added position error reached 79.5 m without triggering a warning. The estimator gradually accepted the changing position. That result motivates the central question for DRISHTI. How early can a monitor identify gradual disagreement without raising frequent alarms during ordinary flight?

The prototype also tested 3-D attitude and sensor models. The results above apply only to the 2-D experiment. All position changes were introduced in software. No RF signals were transmitted.

## Run the offline tools

Tested with Python 3.13. The tests use synthetic fixtures and require no hardware. Keep your own ArduPilot DataFlash files in `data/private/`. The examples assume a numbered file, GPS instance 1 and ten minutes of data starting 30 seconds after boot. Adjust these to your recording.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python tools/log_fetch.py --list data/private/survey
python tools/log_inventory.py data/private --out artifacts/inventory.csv
python tools/bench_report.py data/private/00000001.BIN --start 30 --seconds 600
python tools/offline_replay.py data/private/00000001.BIN --receiver 1 --start 30 --duration 600 --onset 60
```

- **Fetch** copies logs off the flight controller's SD card over MAVFTP. It sends only the OpenFileRO, ReadFile and TerminateSession opcodes, refuses to start unless the autopilot reports a disarmed heartbeat, and aborts if the vehicle arms mid-transfer. Transfers resume from a partial file, which matters because single logs on this card reach 254 MB. Throughput over USB is about 11 kB/s.
- **Inventory** screens short windows at three interior file offsets and near the end. It flags coincident throttle and height as candidate flight evidence. Sparse samples can miss flight segments. Confirm candidates with complete logs.
- **Bench report** measures sample rates, gaps, IMU variation, attitude stability and GNSS scatter around the session median. Use a stationary window. Absolute position accuracy requires an independent reference.
- **Replay** compares the unchanged recording with a 50 m step, a 0.5 m/s ramp and a 25 s position replay in memory. Missing history can make replay unavailable. The introductory comparator flags displacement over 10 m between successive valid fixes at most 0.6 s apart. It uses GNSS alone and is separate from the earlier simulation detector.

## First hardware experiment

A ten-minute indoor Pixhawk 6X bench recording contained 15,000 logged samples per IMU at 25 Hz. The Holybro M10 reported 3D fixes in 2,862 of 3,000 GPS records. The largest horizontal distance from the median 3D position reached 314.8 m. This provides a degraded-reception control for future tests. It does not establish spoofing.

## First recorded flight

The card held 161 logs totalling 2.53 GB. Sampled screening shortlisted eight flight candidates. Log 156 was then retrieved in full and confirmed: ArduCopter 4.7.3 on a Pixhawk 6X, QUAD/X frame, armed for 83.2 s, flown through AUTO and then LAND, with a land-complete event 0.5 s before disarm. Throttle stayed above 0.12 for 66 s and the estimated height peaked at 11.9 m.

Sensor coverage over the armed window:

| Stream | Rate | Samples | Note |
|---|---:|---:|---|
| IMU, three instances | 25.0 Hz | 2,075 each | no interval above twice the median, zero vibration clipping |
| Attitude | 10.0 Hz | 830 | no gaps |
| GNSS instance 1 (Holybro M10) | 5.0 Hz | 415 | 415 of 415 records with a 3D fix, 23 satellites median |

The horizontal scatter of that receiver about the session median was 3.6 m at the median and 5.4 m at the maximum, which includes the vehicle's own movement and so is an upper bound on receiver noise, not a measurement of it.

### Offline position experiments on that flight

Three position changes were introduced in software over the recorded fixes, with receiver timestamps held fixed. The comparator here is the introductory one: it uses GNSS alone and flags displacement above 10 m between successive fixes. It is not the inertial monitor.

| Introduced change | Outcome | Peak added error |
|---|---|---:|
| None (control) | quiet over 414 eligible fix pairs | 0 m |
| 50 m step | flagged at the first fix after onset, 0.08 s | 50 m |
| 0.5 m/s ramp | missed | 21.5 m |
| 25 s position replay | missed | 7.6 m |

**The slow-drift failure seen in simulation reproduces on recorded hardware data.** At a 5 Hz fix rate a 0.5 m/s ramp moves the reported position by 0.1 m between fixes, so a per-fix displacement gate cannot see it however long it runs.

The replay result is new and was not visible in simulation. The simulated survey trajectory covered ground, so a 25 s lag displaced the reported position a long way. This flight largely hovered, so the same attack moved it only 7.6 m, below the gate. **How detectable a replay is depends on how far the aircraft actually travelled during the lag**, not on the lag alone.

Two limits on this dataset. The IMU is logged at 25 Hz, not the 100 Hz assumed in the simulation, so a future flight should raise the logging rate before the inertial monitor is evaluated. More importantly, the attitude recorded in this log was produced by an EKF that fused the honest GNSS, so it cannot serve as an independent witness against a change introduced into that same GNSS. A 3-D evaluation needs either an autopilot replay with the modified input, or an attitude solution computed from gyroscope, accelerometer and magnetometer alone.

The 3-D inertial monitor and comparison with autopilot checks remain in development. Raw logs stay private.

---

**Rishit Sinha** · Electronics and Communication Engineering · VIT Vellore
