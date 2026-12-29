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
python tools/log_inventory.py data/private --out artifacts/inventory.csv
python tools/bench_report.py data/private/00000001.BIN --start 30 --seconds 600
python tools/offline_replay.py data/private/00000001.BIN --receiver 1 --start 30 --duration 600 --onset 60
```

- **Inventory** screens short windows at three interior file offsets and near the end. It flags coincident throttle and height as candidate flight evidence. Sparse samples can miss flight segments. Confirm candidates with complete logs.
- **Bench report** measures sample rates, gaps, IMU variation, attitude stability and GNSS scatter around the session median. Use a stationary window. Absolute position accuracy requires an independent reference.
- **Replay** compares the unchanged recording with a 50 m step, a 0.5 m/s ramp and a 25 s position replay in memory. Missing history can make replay unavailable. The introductory comparator flags displacement over 10 m between successive valid fixes at most 0.6 s apart. It uses GNSS alone and is separate from the earlier simulation detector.

## First hardware experiment

A ten-minute indoor Pixhawk 6X bench recording contained 15,000 logged samples per IMU at 25 Hz. The Holybro M10 reported 3D fixes in 2,862 of 3,000 GPS records. The largest horizontal distance from the median 3D position reached 314.8 m. This provides a degraded-reception control for future tests. It does not establish spoofing.

The 3-D inertial monitor and comparison with autopilot checks remain in development. Raw logs stay private.

---

**Rishit Sinha** · Electronics and Communication Engineering · VIT Vellore
