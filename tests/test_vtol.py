import unittest

import numpy as np

from diam20k.dynamics import rotation
from diam20k.map_flight import crosswind, route_scenario
from diam20k.obstacle_map import DEMO_GOAL_NED, DEMO_MAP, DEMO_START_NED
from diam20k.scenarios import TEST_BODY, run
from diam20k.vtol import FINISH_PAD_NORTH_M, START_PAD_NORTH_M, TAKEOFF_S, vtol_scenario


class VTOLScenarioTests(unittest.TestCase):
    def test_integrates_continuous_takeoff_route_and_landing(self):
        route = route_scenario(DEMO_MAP, TEST_BODY, lambda time: (0, crosswind(time), 0))
        scenario, cycle = vtol_scenario(route, start_ground_m=3.25, finish_ground_m=4.5, half_height_m=.5)
        times, states = run(scenario)

        for time, phase, position, velocity in (
            (0., "takeoff", (START_PAD_NORTH_M, 0., -3.75), (0., 0., 0.)),
            (TAKEOFF_S, "acceleration", (START_PAD_NORTH_M, 0., -20.), (0., 0., 0.)),
            (cycle.cruise_start_s, "cruise", DEMO_START_NED, (20., 0., 0.)),
            (cycle.cruise_end_s, "approach", DEMO_GOAL_NED, (20., 0., 0.)),
            (cycle.landing_start_s, "landing", (FINISH_PAD_NORTH_M, 0., -20.), (0., 0., 0.)),
            (cycle.duration_s, "landed", (FINISH_PAD_NORTH_M, 0., -5.), (0., 0., 0.)),
        ):
            with self.subTest(phase=phase):
                index = np.argmin(abs(times - time))
                self.assertAlmostEqual(times[index], time)
                self.assertEqual(cycle.phase(times[index]), phase)
                state = states[index]
                np.testing.assert_allclose(state[:3], position, atol=1e-5, rtol=0.)
                np.testing.assert_allclose(rotation(state[6:10]) @ state[3:6], velocity, atol=1e-5, rtol=0.)

        np.testing.assert_allclose(states[0, :3], cycle.start_ned)
        np.testing.assert_allclose(states[-1, :3], cycle.goal_ned, atol=1e-5, rtol=0.)
        np.testing.assert_allclose(rotation(states[-1, 6:10]), np.eye(3), atol=1e-6)
        pitch_deg = np.array([np.rad2deg(np.arcsin(np.clip(-rotation(q)[2, 0], -1, 1)))
                              for q in states[:, 6:10]])
        self.assertAlmostEqual(pitch_deg[np.argmin(abs(times - 4.))], 0.)
        self.assertGreater(pitch_deg[np.argmin(abs(times - 13.))], 5.)
        self.assertLess(pitch_deg[np.argmin(abs(times - 223.))], -5.)
        self.assertLess(float(np.max(abs(np.diff(pitch_deg)))), .5)

    def test_rejects_pad_above_cruise_height(self):
        route = route_scenario(DEMO_MAP, TEST_BODY, lambda time: (0, 0, 0))
        with self.assertRaisesRegex(ValueError, "Высота маршрута"):
            vtol_scenario(route, start_ground_m=20., finish_ground_m=4.5, half_height_m=.5)
