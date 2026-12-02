import unittest

import numpy as np

from diam20k.inertial_lab import LiveINS, displacement
from diam20k.scenarios import GRAVITY_M_S2 as G


class CausalINSTests(unittest.TestCase):
    def test_integrates_rotation_and_force_like_offline_displacement(self):
        time = np.linspace(0, 1, 21)
        gyro = np.tile([0, 0, np.pi / 2], (len(time), 1))
        force = np.column_stack([np.cos(gyro[:, 2] * time),
                                 -np.sin(gyro[:, 2] * time), np.full_like(time, -G)])
        start = np.array([4, 8, -20])
        initial_velocity = np.array([2, 0, 0])
        ins = LiveINS(start, np.eye(3), initial_velocity)
        result = [ins.update(t, g, a) for t, g, a in zip(time, gyro, force)]
        np.testing.assert_allclose([r["ins_position_ned_m"] for r in result],
                                   start + displacement(time, gyro, force, np.eye(3), initial_velocity))
        np.testing.assert_allclose(result[-1]["ins_velocity_ned_m_s"], [3, 0, 0], atol=1e-12)
        self.assertIsNone(result[-1]["ins_fix_age_s"])

    def test_gnss_gap_and_reacquisition_are_causal(self):
        ins = LiveINS([0, 0, 0], np.eye(3), [0, 0, 0])
        gyro, force = [0, 0, 0], [1, 0, -G]
        first = ins.update(0, gyro, force, gnss_position=[0, 0, 0], gnss_velocity=[1, 0, 0])
        gap = ins.update(2, gyro, force)
        recovered = ins.update(3, gyro, force, gnss_position=[3, 0, 0], gnss_velocity=[1, 0, 0])
        self.assertEqual(first["ins_fix_age_s"], 0)
        self.assertEqual(gap["ins_fix_age_s"], 2)
        self.assertEqual(gap["ins_position_ned_m"], [4, 0, 0])
        self.assertEqual(gap["ins_velocity_ned_m_s"], [3, 0, 0])
        self.assertEqual(recovered["ins_fix_age_s"], 0)
        self.assertEqual(recovered["ins_position_ned_m"], [3, 0, 0])
        self.assertEqual(recovered["ins_velocity_ned_m_s"], [1, 0, 0])
        self.assertEqual(ins.update(4, gyro, force)["ins_position_ned_m"], [4.5, 0, 0])

    def test_rejects_repeated_time_and_incomplete_fix(self):
        ins = LiveINS([0, 0, 0], np.eye(3), [0, 0, 0])
        gyro, force = [0, 0, 0], [0, 0, -G]
        ins.update(0, gyro, force)
        with self.assertRaises(ValueError):
            ins.update(0, gyro, force)
        with self.assertRaises(ValueError):
            ins.update(1, gyro, force, gnss_position=[0, 0, 0])
        self.assertEqual(ins.update(1, gyro, force)["ins_position_ned_m"], [0, 0, 0])
