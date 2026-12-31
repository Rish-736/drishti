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
python tools/log_inventory.py /d/APM/LOGS --out artifacts/inventory.csv
python tools/flight_segments.py data/private/flights/*.BIN --out artifacts/segments.json
python tools/replay_sweep.py artifacts/segments.json data/private/flights --csv artifacts/replay-sweep.csv
python tools/bench_report.py data/private/flights/00000156.BIN --start 676.2 --seconds 83
python -m unittest discover -s tests -p "test_frames.py" -v        # frame conventions
python -m unittest discover -s tests -p "test_strapdown3d.py" -v   # inertial dead reckoning
python tools/log_fetch.py --list data/private/survey      # only if the card cannot be removed
```

Read the card in a card reader when you can. Mounted directly it inventories all 161 logs in 5 seconds and copies at disk speed; the same work over MAVFTP runs at about 11 kB/s, which is 62 hours for a 2.4 GB card. The MAVFTP path exists for when the airframe cannot be opened.

- **Segments** reads a complete file and reports each armed window: duration, modes, height rise, powered time, and per-receiver fix rates. This is what decides whether a log contains a flight.
- **Sweep** runs the paired position experiments over every flight segment and writes one row per flight. It picks the GNSS instance from the recording rather than assuming one, because the working receiver is logged as `GPS.0` on older flights and `GPS.1` on newer ones.
- **Fetch** copies logs off the flight controller's SD card over MAVFTP. It sends only the OpenFileRO, ReadFile and TerminateSession opcodes, refuses to start unless the autopilot reports a disarmed heartbeat, and aborts if the vehicle arms mid-transfer. Transfers resume from a partial file, which matters because single logs on this card reach 254 MB. Throughput over USB is about 11 kB/s.
- **Inventory** screens short windows at three interior file offsets and near the end. It flags coincident throttle and height as candidate flight evidence. Sparse samples can miss flight segments. Confirm candidates with complete logs.
- **Bench report** measures sample rates, gaps, IMU variation, attitude stability and GNSS scatter around the session median. Use a stationary window. Absolute position accuracy requires an independent reference.
- **Replay** compares the unchanged recording with a 50 m step, a 0.5 m/s ramp and a 25 s position replay in memory. Missing history can make replay unavailable. The introductory comparator flags displacement over 10 m between successive valid fixes at most 0.6 s apart. It uses GNSS alone and is separate from the earlier simulation detector.

## First hardware experiment

A ten-minute indoor Pixhawk 6X bench recording contained 15,000 logged samples per IMU at 25 Hz. The Holybro M10 reported 3D fixes in 2,862 of 3,000 GPS records. The largest horizontal distance from the median 3D position reached 314.8 m. This provides a degraded-reception control for future tests. It does not establish spoofing.

## Recorded flights

The card holds 161 logs totalling 2.4 GB. Log 156 is the reference flight, confirmed in full: ArduCopter 4.7.3 on a Pixhawk 6X, QUAD/X frame, armed for 83.2 s, flown through AUTO and then LAND, with a land-complete event 0.5 s before disarm. Throttle stayed above 0.12 for 66 s and the estimated height peaked at 11.9 m.

Sensor coverage over the armed window:

| Stream | Rate | Samples | Note |
|---|---:|---:|---|
| IMU, three instances | 25.0 Hz | 2,075 each | no interval above twice the median, zero vibration clipping |
| Attitude | 10.0 Hz | 830 | no gaps |
| GNSS instance 1 (Holybro M10) | 5.0 Hz | 415 | 415 of 415 records with a 3D fix, 23 satellites median |

The horizontal scatter of that receiver about the session median was 3.6 m at the median and 5.4 m at the maximum, which includes the vehicle's own movement and so is an upper bound on receiver noise, not a measurement of it.

## Offline position experiments across every recorded flight

Reading the card directly rather than over the telemetry link made a full survey cheap, so the experiments below run over every flight on it rather than one. Segmentation is by recorded evidence: a segment counts as a flight only if the vehicle was armed, held throttle above 0.12 for at least 5 s, and climbed more than 2 m. Throttle alone is a ground run; height alone is barometer drift.

That yields **21 armed segments across 17 logs: 16 flights and 5 ground runs**, of which 14 flights carry usable GNSS — 28.4 minutes of flight and 8,517 fixes. Tracks range from a 4 m shuffle to a 219 m sortie.

Three position changes were introduced in software over the recorded fixes, with receiver timestamps held fixed. The comparator is the introductory one: GNSS alone, flagging displacement above 10 m between successive fixes. It is not the inertial monitor.

| Introduced change | Flights detected | Added error when missed |
|---|---|---:|
| None (control) | 0 of 14 raised an alert | — |
| 50 m step | **14 of 14**, latency 0.040–0.225 s | — |
| 0.5 m/s ramp | **0 of 14** | 4.9–108.2 m |
| 25 s position replay | **0 of 12 evaluable** | 2.4–36.9 m |

**The slow-drift failure reproduces on every recorded flight.** At 5 Hz a 0.5 m/s ramp moves the reported position 0.1 m between fixes, so a per-fix gate cannot see it however far it runs. One flight accumulated 108.2 m of injected error in silence.

### Why the replay is missed, corrected

An earlier version of this file said the replay was missed because the aircraft hovered, so the added error stayed below the 10 m gate. **That explanation was wrong**, and the cross-flight sweep is what disproved it: log 78 reached 36.9 m of added error — well above the gate — and was still missed.

The real mechanism is that a replay substitutes a *smooth earlier trajectory*. After the first substituted fix, each successive pair moves by whatever the aircraft was doing 25 s ago, which is an ordinary small step. The only discontinuity is the jump at onset, from the current position back to the earlier one. Everything after that is invisible to a per-fix gate however large the error grows.

Across the 12 evaluable replays, the distance from the last unmodified fix to the first replayed fix was **0.55 m to 5.77 m, median 1.90 m**. Two other segments lacked complete replay history. These results describe the 10 m comparator only. The 14 usable segments come from 10 files. Keep segments from each file together during validation.

## Sensor contract

`navcore/` defines what the monitor is allowed to see, and what it is not.

`navcore/frames.py` fixes the conventions once: North-East-Down with down positive, gravity as `[0, 0, +9.80665]`, body frame forward-right-down, and scalar-first body-to-navigation quaternions. Accelerometers measure specific force, so navigation acceleration is `a_ned = R(q) @ f_body + GRAVITY_NED` and a level, stationary vehicle reads `[0, 0, -9.80665]`. Getting that sign backwards gives a 19.6 m/s² bias, which integrates to about a kilometre of error in thirty seconds. Time is integer microseconds on one monotonic origin, converted to seconds only where an integration interval is formed.

`navcore/events.py` splits the records in two. `ImuSample`, `Attitude` and `GnssFix` are inputs a monitor may read; `Report` is what it returns. `Evaluation` holds the unmodified fix, the event label, the onset time and the injected offset, and is never passed to a monitor. `assert_detector_safe` enforces that at the monitor's own entry point rather than in the runner, and a test proves that rebuilding the `Evaluation` with a different label, onset and offset leaves the input stream identical.

`Attitude` carries its provenance, which the recorded logs made necessary. An attitude from `GNSS_AIDED_FILTER` — ArduPilot's EKF3 output, for instance — is not independent of the GNSS under test, so it cannot witness against it. Only `INERTIAL_ONLY` qualifies by default. Simulated truth belongs in evaluation.

Streams merge on actual timestamps. A fix is offered before the inertial data of the same instant, duplicates are dropped so no interval is integrated twice, and a backwards timestamp is raised as a clock reset rather than quietly sorted away. Measured rates are reported from the data rather than taken from the rate that was requested.

Arrays are sealed on construction. They are copies that own their buffers, because freezing a `reshape` view leaves the underlying memory writable through `array.base` — read-only in appearance only.

### Limits on this dataset

The IMU is logged at 25 Hz, not the 100 Hz the simulation assumed, so the logging rate should be raised before the inertial monitor is evaluated.

More importantly, the attitude in these logs was produced by an EKF that fused the honest GNSS, so it cannot serve as an independent witness against a change introduced into that same GNSS. A 3-D evaluation needs either an autopilot replay with the modified input, or an attitude solution computed from gyroscope, accelerometer and magnetometer alone.

Sampled screening is a shortlist, not a finding. Three logs it called flight candidates turned out to contain no arming event at all, and one of its height readings came from after disarm. Candidates are confirmed only against complete files.

## Inertial dead reckoning

`detector/strapdown3d.py` is the independent witness. It produces a position from inertial data alone, and no GNSS enters the module: the only inputs it accepts are `ImuSample` and `Attitude`, and the only way a position or velocity gets in is an explicit `set_state` call. Dead reckoning fixes the shape of a trajectory but never its origin, so the origin has to be supplied, and making that a deliberate call is what keeps the inertial estimate from quietly taking its starting point from the channel it is meant to check.

The arithmetic is `a_ned = R(q) @ f_body + GRAVITY_NED` and two integrations. Acceleration is modelled as a straight line across each interval, velocity is the trapezoid of that line, and position is the exact integral of the same line, so the two integrations agree with each other instead of with two different models of the interval.

Almost all of the code is about when that calculation is allowed to run. The estimate is withheld, with a reason code, when there is no attitude, when the attitude is older than 0.25 s, when the producing filter reset, when the sample is marked invalid, and when the interval since the previous sample exceeds 0.25 s. A gap longer than the limit withdraws the estimate entirely and requires re-anchoring, because continuing would produce a confident position with no data behind it.

Two attitude modes are provided because they fail differently. `MEASURED` holds the last attitude sample, so it is only as fresh as the attitude stream. `GYRO_PROPAGATED` carries the attitude forward with the gyroscope, which removes the staleness and adds the gyroscope's own drift.

An attitude whose source is not independent of GNSS is refused unless `allow_gnss_aided_attitude` is set, and the refusal is repeated on every step rather than reported once on arrival.

Measured on a 20 s climbing turn — 20 m radius, 20 s period, 1 m/s climb — with specific force generated analytically:

| Rate | Final position error | Ratio |
|---|---|---|
| 50 Hz | 0.4134 mm | — |
| 100 Hz | 0.1034 mm | 4.00 |
| 200 Hz | 0.0258 mm | 4.00 |
| 400 Hz | 0.0065 mm | 4.00 |

Second order, as the scheme predicts. Sixty seconds of perfect static input at 100 Hz drifts exactly zero. Reconstructing the specific force by central-differencing the sampled trajectory instead doubles the error at every rate; that is the fixture's differentiation error, not the integrator's, and the two are measured separately so neither is blamed for the other.

Gyro propagation through a full revolution matches the mode that is handed a fresh attitude at every sample to nine decimal places, and the control for that test — the same flight with the attitude frozen at takeoff — ends 414 m from the truth, which is the error the propagation is preventing.

A constant one-degree tilt error at rest leaks 0.171150 m/s² into horizontal acceleration. A yaw error at level rest leaks nothing, however large, because yaw is a rotation about the gravity vector. Those two facts together are why attitude accuracy, not accelerometer quality, sets how long an inertial estimate stays useful.

Inertial drift limits the comparison horizon. Sensor faults, vibration and clock offsets can all cause disagreement.

### Offline DataFlash adapter

```python
from navcore.dataflash import read_bin

recording = read_bin("data/private/example.BIN", gps=1, imu=0)
print(recording.counts, recording.rates_hz, recording.skipped)
```

Select instances explicitly. Optional start_us and stop_us bound a half-open TimeUS window. The first valid 3D fix defines local NED. Invalid coordinates are counted and skipped. ATT is treated as potentially GNSS-aided and has no verified reset history. CAM and TRIG times stay separate from sensor events. Log timestamps alone do not establish physical sensor synchronization.

The streaming monitor that compares the two, and the comparison with ArduPilot's own EKF3 innovation test ratios, remain in development. Raw logs stay private.

## Receive-only live capture

`tools/live_capture.py` listens to a connected autopilot and describes what the link carries. It never transmits. The requirement is enforced rather than observed: `seal` replaces `link.write`, `link.mav.send` and the transport's `write`, `sendto` and `send` with calls that raise, so a stream request, a heartbeat or a parameter fetch ends the capture instead of reaching the vehicle. This matters because the usual way to start MAVLink telemetry is to ask for it, and most examples open with a stream request. ArduPilot already streams on USB without being asked, so a passive listener is enough, and anything that has to ask is out of scope by definition.

Rates are measured from arrival times rather than taken from a requested value, because arrival is what a live monitor waits on and the two differ whenever the link buffers. Coordinates stay out of the report; fix status, satellite count, rates and gaps describe the link without describing where the aircraft is. A raw session record is written only when asked for, and only under `data/private/`.

Measured on a Pixhawk 6X running ArduCopter V4.7.3 (d9c5097c) over USB, 60 s, with no ground station connected:

| Input | Stream | Rate | Against a 10 Hz floor |
|---|---|---|---|
| Position | `GPS2_RAW` | 1.984 Hz | 5.0x below |
| Receiver velocity | `GPS2_RAW` | 1.984 Hz | 5.0x below |
| Inertial | `RAW_IMU`, `SCALED_IMU2`, `SCALED_IMU3` | 1.984 Hz | 5.0x below |
| Compass | `RAW_IMU`, `SCALED_IMU2`, `SCALED_IMU3` | 1.984 Hz | 5.0x below |

3,546 messages across 31 types. The receiver reported a 3D fix on all 120 reports with a median of 18 satellites, on `GPS2_RAW`; `GPS_RAW_INT` was absent, so the instance that streams raw is not stable here either.

The link is not usable for the two-second comparison as configured. That calculation was measured on inertial data logged at 25 Hz, which is fifty samples in the window; 1.984 Hz gives four, a shortfall of 12.6x. The streams that do arrive at full rate are `GLOBAL_POSITION_INT`, `LOCAL_POSITION_NED`, `AHRS2` and `ATTITUDE`, all of which are the autopilot's own fused solution. They are refused for the reason `navcore.events.AttitudeSource` records for attitude, and the report names them as present and inadmissible rather than omitting them.

With no ground station requesting streams, an autopilot emits whatever its `SRx_` parameters specify. A receive-only monitor cannot change that, because asking is transmitting. So the rate has to be raised once on the ground before flight, or the monitor has to carry its own inertial sensor and not ask the autopilot for inertial data at all. Which of those is correct is not settled by this measurement, but the measurement is what makes it a choice rather than an assumption.

---

**Rishit Sinha** · Electronics and Communication Engineering · VIT Vellore

[Balcony, lookback and consecutive-window experiment results](docs/navigation-warning-experiments.md)
