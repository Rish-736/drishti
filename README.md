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

## Current work

This repository starts the new implementation. The first milestone is to inspect a stationary Pixhawk 6X recording, verify sensor timing and units, and establish a baseline for measurement noise. The next steps are a 3-D monitor, replay on recorded data and a comparison with existing autopilot consistency checks.

The planned monitor is advisory. Sensor disagreement alone cannot establish deliberate spoofing. Hardware performance and flight behaviour remain unverified.

---

**Rishit Sinha** · Electronics and Communication Engineering · VIT Vellore
