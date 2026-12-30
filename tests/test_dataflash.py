"""Synthetic DataFlash fixtures. No private data required."""
import unittest
from types import SimpleNamespace

import numpy as np

from navcore.dataflash import adapt
from navcore.events import Attitude, GnssFix, ImuSample, Quality
from navcore.frames import quat_to_euler


def message(kind, t, **fields):
    defaults = dict(I=0, Status=3, Lat=10, Lng=20, Alt=30, NSats=10,
                    Roll=0, Pitch=0, Yaw=90, AccX=1, AccY=2, AccZ=-9,
                    GyrX=0, GyrY=0, GyrZ=1, AH=1, GH=1)
    return SimpleNamespace(get_type=lambda: kind, TimeUS=t, **(defaults | fields))


def record(*messages):
    return adapt(messages, gps=1, imu=0)


class AdapterTests(unittest.TestCase):
    def test_units_order_and_provenance(self):
        r = record(message("IMU", 10), message("ATT", 10), message("GPS", 10, I=1),
                   message("GPS", 20, I=1, Alt=32), message("CAM", 15))
        self.assertEqual(list(map(type, r.events)), [GnssFix, Attitude, ImuSample, GnssFix])
        self.assertFalse(r.events[1].independent_of_gnss)
        self.assertAlmostEqual(quat_to_euler(r.events[1].q_body_to_ned_wxyz)[2], np.pi/2)
        np.testing.assert_allclose(r.events[2].specific_force_body_mps2, [1, 2, -9])
        np.testing.assert_allclose(r.events[-1].position_ned_m, [0, 0, -2])
        self.assertEqual(r.camera_us["CAM"], (15,))

    def test_outages_and_duplicates(self):
        r = record(message("GPS", 0, I=1, Status=2), message("GPS", 1, I=1),
                   message("GPS", 2, I=1, Status=1), message("IMU", 3, AH=0),
                   message("IMU", 3), message("IMU", 4, I=1))
        self.assertEqual(r.skipped, {"before_origin": 1, "IMU_duplicate": 1})
        self.assertFalse(r.events[1].usable)
        self.assertEqual(r.events[-1].quality, Quality.INVALID)
        self.assertEqual(r.counts["IMU"], 1)

    def test_reject_missing_selected_origin(self):
        with self.assertRaises(ValueError):
            record(message("GPS", 0), message("IMU", 0), message("GPS", 1, I=1, Lat=0, Lng=0))

    def test_clock_reset(self):
        with self.assertRaisesRegex(ValueError, "backwards"):
            record(message("IMU", 2), message("IMU", 1))

    def test_window(self):
        r = adapt([message("GPS", i) for i in range(4)] + [message("IMU", 2)],
                  gps=0, imu=0, start_us=1, stop_us=3)
        self.assertEqual([e.t_us for e in r.events], [1, 2, 2])
