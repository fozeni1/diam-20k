"""Smooth reference loads for a simulated vertical takeoff and landing.

The pads define touchdown positions. Trajectory states still come from the
existing integrator. These loads represent an idealized flight profile without
an aerodynamic transition model or a landing-gear dynamics model.
"""

from dataclasses import dataclass

import numpy as np

from .dynamics import rotation
from .obstacle_map import DEMO_GOAL_NED, DEMO_START_NED, PointNED
from .scenarios import GRAVITY_M_S2, Scenario, level_state


PAD_OFFSET_M = 100.0
START_PAD_NORTH_M = DEMO_START_NED[0] - PAD_OFFSET_M
FINISH_PAD_NORTH_M = DEMO_GOAL_NED[0] + PAD_OFFSET_M
TAKEOFF_S = 8.0
TRANSITION_S = 10.0
LANDING_S = 8.0
TRANSITION_PITCH_RAD = np.deg2rad(6.)


@dataclass(frozen=True)
class VTOLCycle:
    start_ned: PointNED
    goal_ned: PointNED
    cruise_start_s: float
    cruise_end_s: float
    landing_start_s: float
    duration_s: float

    def phase(self, time_s):
        if time_s < TAKEOFF_S:
            return "takeoff"
        if time_s < self.cruise_start_s:
            return "acceleration"
        if time_s < self.cruise_end_s:
            return "cruise"
        if time_s < self.landing_start_s:
            return "approach"
        if time_s < self.duration_s:
            return "landing"
        return "landed"


def _vertical_acceleration(time_s, duration_s, delta_down_m):
    # Second derivative of the quintic position profile.
    u = time_s / duration_s
    return delta_down_m * 60 * u * (1 - u) * (1 - 2 * u) / duration_s**2


def vtol_scenario(route, start_ground_m, finish_ground_m, half_height_m):
    """Wrap the training route with vertical and horizontal transition phases."""
    if not np.isfinite((start_ground_m, finish_ground_m, half_height_m)).all() or half_height_m <= 0:
        raise ValueError("Для площадок нужны конечные высоты и положительная высота корпуса")

    start_ned = (START_PAD_NORTH_M, DEMO_START_NED[1], -(start_ground_m + half_height_m))
    goal_ned = (FINISH_PAD_NORTH_M, DEMO_GOAL_NED[1], -(finish_ground_m + half_height_m))
    if start_ned[2] <= DEMO_START_NED[2] or goal_ned[2] <= DEMO_GOAL_NED[2]:
        raise ValueError("Высота маршрута должна превышать высоту центра аппарата на обеих площадках")

    north_speed = (rotation(route.initial_state[6:10]) @ route.initial_state[3:6])[0]
    if not (np.allclose(route.initial_state[:3], DEMO_START_NED)
            and np.isclose(north_speed, 2 * PAD_OFFSET_M / TRANSITION_S)
            and np.isclose(north_speed * route.duration_s, DEMO_GOAL_NED[0] - DEMO_START_NED[0])):
        raise ValueError("Для полного цикла требуется штатный маршрут учебного полигона")

    cruise_start = TAKEOFF_S + TRANSITION_S
    cruise_end = cruise_start + route.duration_s
    landing_start = cruise_end + TRANSITION_S
    cycle = VTOLCycle(start_ned, goal_ned, cruise_start, cruise_end, landing_start, landing_start + LANDING_S)
    initial_state = level_state(-start_ned[2])
    initial_state[:2] = start_ned[:2]
    body = route.body

    def loads(time_s, state):
        phase = cycle.phase(time_s)
        if phase == "cruise":
            return route.loads(time_s - cruise_start, state)

        acceleration = np.zeros(3)
        desired_pitch = desired_pitch_rate = 0.
        if phase == "takeoff":
            acceleration[2] = _vertical_acceleration(time_s, TAKEOFF_S, DEMO_START_NED[2] - start_ned[2])
        elif phase == "landing":
            acceleration[2] = _vertical_acceleration(time_s - landing_start, LANDING_S, goal_ned[2] - DEMO_GOAL_NED[2])
        elif phase in ("acceleration", "approach"):
            # First derivative of a quintic velocity profile. Its average is
            # half the cruise speed, giving exactly the pad-to-route distance.
            start = TAKEOFF_S if phase == "acceleration" else cruise_end
            u = (time_s - start) / TRANSITION_S
            sign = 1 if phase == "acceleration" else -1
            acceleration[0] = sign * north_speed * 30 * u**2 * (1 - u)**2 / TRANSITION_S
            # Bump with zero pitch, angular rate and angular acceleration at
            # both ends. The lift and landing phases keep a level reference.
            bump = 4 * u * (1 - u)
            desired_pitch = sign * TRANSITION_PITCH_RAD * bump**3
            desired_pitch_rate = (
                sign * TRANSITION_PITCH_RAD * 12 * bump**2 * (1 - 2 * u) / TRANSITION_S
            )

        attitude = rotation(state[6:10])
        cosine, sine = np.cos(desired_pitch), np.sin(desired_pitch)
        desired_attitude = np.array([[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]])
        # Express the north-facing pitch reference in the current body axes.
        relative = attitude.T @ desired_attitude
        error = .5 * np.array([relative[2, 1] - relative[1, 2],
                              relative[0, 2] - relative[2, 0],
                              relative[1, 0] - relative[0, 1]])
        desired_omega = desired_pitch_rate * relative[:, 1]
        omega = state[10:13]
        inertia = body.inertia_kg_m2
        moment = inertia @ (4 * error + 4 * (desired_omega - omega)) + np.cross(omega, inertia @ omega)
        # Integrator adds gravity, so the supplied non-gravitational force
        # subtracts it from the desired net acceleration once.
        force_ned = body.mass_kg * (acceleration - (0, 0, GRAVITY_M_S2))
        return attitude.T @ force_ned, moment

    scenario = Scenario("vtol", "Вертикальный взлёт, маршрут и вертикальная посадка",
                        body, initial_state, loads, cycle.duration_s, route.dt_s)
    return scenario, cycle
