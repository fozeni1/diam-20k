"""Расчёт полёта над полигоном и запись телеметрии для HTML-отчёта."""

import argparse
import json
from dataclasses import asdict, replace
from importlib.resources import files
from math import pi, sin
from pathlib import Path

import numpy as np

from .avionics import AvionicsPower, FlightComputer
from .course import plan_course
from .dynamics import rotation
from .instruments import battery_energy, compare_recording, downward_range, fuel_usage, readings, ultrasonic_range
from .inertial_lab import audit_replay, causal_replay
from .flight_audit import mechanical_sample, work_balance, fuel_inventory, obstacle_passes, DriveMeter, load_drive_profile
from .parameters import load_body
from .scenarios import GRAVITY_M_S2, SCENARIOS, TEST_BODY, Scenario, flight_states
from .relief import checked_surface, landing_surfaces, terrain_layer, utah_surface, lab_surface
from .geography import MapOrigin
from .obstacle_map import DEMO_GOAL_NED, DEMO_MAP, DEMO_START_NED
from .vtol import TRANSITION_S
from .vtol import FINISH_PAD_NORTH_M, START_PAD_NORTH_M, TAKEOFF_S, vtol_scenario

DEMO_ORIGIN = MapOrigin(37.45, -110.61, 1300.0)

# Периоды в тактах по 5 мс для режима записи приборных каналов.
SENSOR_STRIDES = {"gyro_rad_s": 1, "accel_m_s2": 1, "mag_ut": 4, "baro_pa": 8,
                  "range_down_m": 4, "dynamic_pressure_pa": 4, "gnss_deg_deg_m": 40, "gnss_velocity_ned_m_s": 40,
                  "ultrasonic_range_m": 4, "air_temperature_c": 8}


def crosswind(time_s: float) -> float:
    """Восточная компонента ветра, м/с. Плавная смена направления за 40 с."""
    if 20.0 < time_s < 60.0:
        return 4.0 * sin(2 * pi * (time_s - 20.0) / 40.0)
    return 0.0


def flight_summary(samples, world, blockers):
    positions = np.array([sample["ned"] for sample in samples])
    closest_m = None
    for box in world.obstacles:
        # Внутри интервала расстояние до коробки по соответствующей оси равно нулю.
        offsets = np.maximum(box.minimum_ned - positions, positions - box.maximum_ned)
        distance = float(np.linalg.norm(np.maximum(offsets, 0), axis=1).min())
        if closest_m is None or distance < closest_m:
            closest_m = distance
    return {
        "duration_s": samples[-1]["time"] - samples[0]["time"],
        "distance_m": float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()),
        "passed": sum(positions[-1, 0].item() > world.obstacles[i].maximum_ned[0]
                      for i in blockers),
        "total": len(blockers),
        "closest_sample_m": closest_m,
    }


def route_scenario(world, body, wind_at, maneuvers=(), start_s=0.):
    dt = 0.05
    speed = 20.0
    course = plan_course(world, DEMO_START_NED, DEMO_GOAL_NED)
    duration = (DEMO_GOAL_NED[0] - DEMO_START_NED[0]) / speed
    earliest = start_s
    for change in maneuvers:
        change.validate(earliest, start_s + duration)
        earliest = change.end_s
    state = np.zeros(13)
    state[:3] = DEMO_START_NED
    state[3] = speed
    state[6] = 1

    def loads(time_s, current):
        north = current[0]
        _, velocity, acceleration = course.motion(north, speed)
        for change in maneuvers:
            if change.start_s + 1e-9 < start_s + time_s < change.end_s - 1e-9:
                rate, second = change.derivatives(start_s + time_s)
                velocity[0] += change.east_m * rate
                acceleration[0] += change.east_m * second
                acceleration[1] -= change.up_m * second
        attitude = rotation(current[6:10])
        ground_velocity = attitude @ current[3:6]
        wind_speed = wind_at(time_s)[1]
        # Боковое сопротивление пропорционально скорости относительно воздуха.
        drag = (wind_speed - ground_velocity[1]) / 2.0
        east_accel = acceleration[0] + velocity[0] / 2.0 + drag
        acceleration_ned = np.array([0, east_accel, acceleration[1]])
        force_ned = body.mass_kg * (acceleration_ned - [0, 0, GRAVITY_M_S2])

        # Упреждение по скорости поворота вектора скорости уменьшает отставание носа.
        speed_squared = ground_velocity @ ground_velocity
        direction_body = current[3:6] / np.sqrt(speed_squared)
        angular_error = np.array([0, -direction_body[2], direction_body[1]])
        turn_rate = attitude.T @ np.cross(ground_velocity, acceleration_ned) / speed_squared
        turn_rate[0] = 0.0
        omega = current[10:13]
        inertia = body.inertia_kg_m2
        moment = inertia @ (4 * angular_error + 4 * (turn_rate - omega)) + np.cross(omega, inertia @ omega)
        return attitude.T @ force_ned, moment

    return Scenario("route", "Маршрут с заданными результирующими нагрузками",
                    body, state, loads, duration, dt)


def simulate_demo(origin: MapOrigin = DEMO_ORIGIN, *, wind=True, name="route",
                  world=None, body=TEST_BODY, fuel_log=None, engine_log=None, field_ned_ut=None,
                  instrument_rates=False, hull_m=None, inertial_check=False, fuel_rate_l_h=None, battery_log=None,
                  surface="flat", gnss_outage=None, initial_fuel_l=None, drive_profile=None,
                  terrain_grid=None, initial_battery_wh=None, processor_power_w=4.0, full_cycle=False,
                  maneuvers=(), interactive=False):
    if full_cycle and name != "route":
        raise ValueError("Полный цикл взлёта и посадки доступен для маршрута")
    if drive_profile is not None and (name != "route" or
            any(v is not None for v in (fuel_rate_l_h, fuel_log, engine_log))):
        raise ValueError("Профиль учебного привода применяется к маршруту как отдельный источник расхода")
    if initial_fuel_l is not None and (not np.isfinite(initial_fuel_l) or initial_fuel_l < 0):
        raise ValueError("Начальный объём топлива должен быть конечным и неотрицательным")
    meter = None if drive_profile is None else DriveMeter(load_drive_profile(drive_profile))
    landing_reserve_l = .05 * initial_fuel_l if full_cycle and meter is not None and initial_fuel_l is not None else None
    approach_start_fuel_l = None
    avionics_power = None
    if initial_battery_wh is not None:
        auxiliary_power = meter.profile.auxiliary_w if meter is not None else 0.0
        avionics_power = AvionicsPower(initial_battery_wh, processor_power_w, auxiliary_power)
    if fuel_rate_l_h is not None:
        if not np.isfinite(fuel_rate_l_h) or fuel_rate_l_h < 0:
            raise ValueError("Расход должен быть конечным и неотрицательным")
        if fuel_log is not None or engine_log is not None:
            raise ValueError("Выберите журнал или оценку по постоянному расходу")
    world = DEMO_MAP if world is None else world
    if surface not in ("flat", "lab", "utah"):
        raise ValueError("Неизвестная поверхность полигона")
    ground, mesh = utah_surface(origin, world.bounds) if surface == "utah" else (None, None)
    if surface == "lab":
        ground, mesh = lab_surface(world.bounds)
    if terrain_grid is not None:
        if surface != "flat":
            raise ValueError("Выберите либо готовую поверхность, либо собственную сетку высот")
        ground, mesh = checked_surface(terrain_grid, world.bounds), terrain_grid
        surface = "custom"
    pads = []
    half = None
    if full_cycle and hull_m is None:
        hull_m = (2., 4., 1.)
    if hull_m is not None:
        half = np.asarray(hull_m, dtype=float) / 2
        if half.shape != (3,) or not np.all(np.isfinite(half)) or np.any(half <= 0):
            raise ValueError("Нужны три положительных габарита в метрах")
        radius = np.linalg.norm(half)
    if full_cycle:
        centers = ((START_PAD_NORTH_M, DEMO_START_NED[1]), (FINISH_PAD_NORTH_M, DEMO_GOAL_NED[1]))
        ground, mesh, pads = landing_surfaces(world.bounds, ground, mesh, centers)
        floor_d = max(world.bounds.maximum_ned[2], float(-ground.heights.min() + radius + 4))
        world = replace(world, bounds=replace(world.bounds, maximum_ned=(*world.bounds.maximum_ned[:2], floor_d)))
        inertial_check = True
    if gnss_outage is not None:
        start, end = gnss_outage
        if not np.isfinite([start, end]).all() or not 0 <= start < end:
            raise ValueError("Нужен возрастающий интервал потери GNSS в секундах")
        inertial_check = True
    if field_ned_ut is not None:
        field_ned_ut = np.asarray(field_ned_ut, dtype=float)
        if field_ned_ut.shape != (3,) or not np.all(np.isfinite(field_ned_ut)):
            raise ValueError("Магнитное поле должно иметь три конечные компоненты NED")

    def route_wind(time_s):
        east = 0.0
        if wind and name == "route":
            east = crosswind(time_s)
        elif wind and name == "wind":
            east = 5.0
        return (0.0, east, 0.0)

    cycle = None
    def wind_at(time_s):
        if cycle is None:
            return route_wind(time_s)
        return route_wind(time_s - cycle.cruise_start_s) if cycle.phase(time_s) == "cruise" else (0., 0., 0.)

    if name == "route":
        scenario = route_scenario(world, body, route_wind, maneuvers,
                                  TAKEOFF_S + TRANSITION_S if full_cycle else 0.)
        if full_cycle:
            scenario, cycle = vtol_scenario(scenario, pads[0]["height_m"], pads[1]["height_m"], half[2])
    elif name == "free-fall":
        # Исходный тест начинается на 1000 м, выше верхней границы полигона.
        scenario = SCENARIOS[name](body, altitude_m=120, duration_s=4)
    elif name == "wind":
        scenario = SCENARIOS[name](body, wind_ned_m_s=wind_at(0))
    else:
        scenario = SCENARIOS[name](body)
    if gnss_outage is not None and gnss_outage[1] > scenario.duration_s:
        raise ValueError("Интервал потери GNSS выходит за время сценария")
    collision_map = world.with_margin(3.0)
    previous = scenario.initial_state[:3]
    if not collision_map.is_position_free(previous):
        raise ValueError("Начальное положение вне свободного объёма полигона")

    previous_rotation = rotation(scenario.initial_state[6:10])
    if half is not None:
        if not collision_map.envelope_free(previous, previous, abs(previous_rotation) @ half):
            raise ValueError("Габаритная оболочка в начальной точке выходит за свободный объём")
    samples = []
    series = {}
    held = {}
    stopped_at = None
    rejected_demand_w = None
    extents = np.zeros(3)
    frame_stride = 1
    instrument_rates = instrument_rates or inertial_check
    if instrument_rates and not interactive:
        # У всех сценариев карты длительность кратна 5 мс.
        frame_stride = round(scenario.dt_s * 200)
        scenario = replace(scenario, dt_s=0.005)
    # В интерактивном режиме один такт соответствует кадру Gazebo.
    sensor_strides = {name: max(1, round(stride * .005 / scenario.dt_s))
                      for name, stride in SENSOR_STRIDES.items()}
    processor_stride = max(1, round(0.05 / scenario.dt_s))
    computer = (FlightComputer(avionics_power, 1 / (processor_stride * scenario.dt_s))
                if avionics_power is not None else None)
    for tick, (time_s, state) in enumerate(flight_states(scenario)):
        attitude = rotation(state[6:10])
        phase = cycle.phase(time_s) if cycle else None
        if half is not None:
            # Огибающая при линейном переносе и кратчайшем повороте между отсчётами.
            angle = np.arccos(np.clip((np.trace(previous_rotation.T @ attitude) - 1) / 2, -1, 1))
            extents = np.maximum(abs(previous_rotation) @ half, abs(attitude) @ half)
            extents += radius * angle / 2
            free = collision_map.envelope_free(previous, state[:3], extents)
        else:
            free = collision_map.is_segment_free(previous, state[:3])
        contact_pad = pads[0] if phase == "takeoff" else pads[-1] if phase in ("landing", "landed") else None
        pad_contact = contact_pad is not None and all(
            np.hypot(point[0] - contact_pad["north_m"], point[1] - contact_pad["east_m"]) <= 2.
            for point in (previous, state)
        )
        terrain_collision = False
        if ground is not None:
            slack, tolerance = (0., -1e-5) if pad_contact else (3., 0.)
            terrain_collision = ground.clearance_bound(previous, state[:3], extents + slack) <= tolerance
        if terrain_collision:
            if not samples:
                raise ValueError("Стартовая оболочка с запасом касается рельефа")
            stopped_at = time_s
            status = "Полёт прерван: недостаточный зазор над рельефом"
            break
        if not free:
            if not samples:
                raise ValueError("Начальная оболочка с запасом вне свободного объёма")
            stopped_at = time_s
            status = "Полёт прерван: препятствие или граница карты"
            break
        if computer is not None and avionics_power.required_wh(time_s) > avionics_power.battery_initial_wh:
            stopped_at = time_s
            status = "Полёт прерван: разрядилась бортовая батарея"
            break
        force, moment = scenario.loads(time_s, state)
        mechanics = mechanical_sample(state, body, force, moment)
        if (fuel_rate_l_h is not None and initial_fuel_l is not None and
                fuel_rate_l_h * time_s / 3600 > initial_fuel_l):
            stopped_at = time_s
            status = "Полёт прерван: топлива недостаточно для следующего шага"
            break
        horizontal_drive = cycle is None or TAKEOFF_S <= time_s <= cycle.landing_start_s
        if meter is not None and horizontal_drive:
            required = meter.profile.demand_at(max(meter.last_power, mechanics["external_power_w"]))
            if tick and required > meter.profile.shaft_w[-1]:
                rejected_demand_w = required
                stopped_at = time_s
                status = "Полёт прерван: привод не обеспечивает потребную мощность"
                break
            reserve_locked = landing_reserve_l is not None and time_s <= cycle.cruise_end_s
            available_fuel = initial_fuel_l - landing_reserve_l if reserve_locked else initial_fuel_l
            charge = meter.accept(time_s, mechanics["external_power_w"], available_fuel)
            if charge is None:
                stopped_at = time_s
                status = ("Полёт прерван: достигнут посадочный резерв топлива" if reserve_locked and landing_reserve_l > 0
                          else "Полёт прерван: топлива недостаточно для следующего шага")
                break
            mechanics.update(charge)
            if cycle is not None and time_s >= cycle.cruise_end_s and approach_start_fuel_l is None:
                approach_start_fuel_l = charge["fuel_used_l"]
        elif meter is not None:
            mechanics.update(shaft_demand_w=0., fuel_rate_l_h=0., fuel_used_l=float(meter.used_l))
        previous_rotation = attitude
        previous = state[:3]
        wind_ned = wind_at(time_s)
        sensors = readings(state, force, body, origin, wind_ned, field_ned_ut)
        # Эталон для разбора берём до пропуска GNSS. В журнал прибора пропуск попадёт как null.
        geo, velocity = sensors["gnss_deg_deg_m"], sensors["gnss_velocity_ned_m_s"]
        sensors["range_down_m"] = downward_range(world, state[:3], attitude, ground)
        if full_cycle and tick % sensor_strides["ultrasonic_range_m"] == 0:
            sensors["ultrasonic_range_m"] = ultrasonic_range(
                world, state[:3], attitude, ground, mounting_down_m=max(0., half[2] - .10),
            )
        if instrument_rates:
            outage = gnss_outage is not None and gnss_outage[0] <= time_s < gnss_outage[1]
            for channel, stride in sensor_strides.items():
                if channel == "ultrasonic_range_m" and not full_cycle:
                    continue
                if tick % stride == 0:
                    value = None if outage and channel.startswith("gnss_") else sensors[channel]
                    held[channel] = value
                    if channel != "mag_ut" or value is not None:
                        series.setdefault(channel, []).append([time_s, value])
            sensors = held.copy()
        if computer is not None and tick % processor_stride == 0:
            computer.update(sensors, time_s)
        ground_h = float(ground.height(*state[:2])) if ground is not None else 0.
        frame = {
            "time": time_s, "ned": state[:3].tolist(), "attitude": attitude.tolist(),
            "wind_east": wind_ned[1], "geo": geo, "velocity": velocity, "sensors": sensors,
            "ground_height_m": ground_h, "agl_m": float(-state[2] - ground_h),
            **mechanics,
        }
        if computer is not None:
            frame["avionics"] = computer.readout(time_s)
        if phase is not None:
            frame["phase"] = phase
        if landing_reserve_l is not None:
            frame["landing_reserve_l"] = landing_reserve_l
            frame["approach_fuel_used_l"] = (None if approach_start_fuel_l is None else
                                             max(0., mechanics["fuel_used_l"] - approach_start_fuel_l))
        if tick % frame_stride == 0:
            samples.append(frame)
    else:
        status = "Сценарий завершён"
        if cycle is not None:
            landed = (np.linalg.norm(previous - cycle.goal_ned) < .02
                      and np.linalg.norm(state[3:6]) < .02)
            status = "Посадка завершена" if landed else "Расчёт завершён без подтверждения посадки"
            if not landed:
                frame["phase"] = "landing"
        elif name == "route":
            status = ("Маршрут завершён" if np.linalg.norm(previous - DEMO_GOAL_NED) < 1
                      else "Время расчёта истекло, цель не достигнута")

    # Остановка может попасть между кадрами анимации. Сохраняем последний принятый шаг.
    if frame["time"] > samples[-1]["time"]:
        samples.append(frame)

    blockers = sorted(
        (i for i, box in enumerate(world.obstacles)
         if name == "route" and box.intersects_segment(DEMO_START_NED, DEMO_GOAL_NED)),
        key=lambda i: world.obstacles[i].minimum_ned[0],
    )
    summary = flight_summary(samples, world, blockers)
    summary["min_agl_m"] = min(r["agl_m"] for r in samples)
    summary["work_balance"] = work_balance(samples)
    summary["first_rejected_s"] = stopped_at
    if inertial_check:
        summary.update(audit_replay(samples, series, origin))
    if full_cycle:
        summary.update(causal_replay(samples, series, origin))
    summary["fuel_used_kg"] = None
    summary["fuel_used_l"] = None
    if fuel_log is not None and engine_log is not None:
        raise ValueError("Выберите один источник расхода")
    if fuel_log is not None or engine_log is not None:
        used, unit = fuel_usage(engine_log or fuel_log, [row["time"] for row in samples],
                                engine=engine_log is not None)
        for row, amount in zip(samples, used):
            row["fuel_used_" + unit] = float(amount)
        summary["fuel_used_" + unit] = float(used[-1])
    if battery_log is not None:
        summary["battery"] = battery_energy(battery_log, samples[0]["time"], samples[-1]["time"])
    if computer is not None:
        summary["avionics"] = computer.summary(samples[-1]["time"])
    if meter is not None:
        summary["drive"] = meter.summary()
        if cycle is not None:
            summary["drive"]["auxiliary_wh"] = meter.profile.auxiliary_w * summary["duration_s"] / 3600
        summary["drive"]["rejected_demand_w"] = rejected_demand_w
        summary["fuel_used_l"] = samples[-1]["fuel_used_l"]
        if landing_reserve_l is not None:
            summary["landing_fuel"] = {"reserve_l": landing_reserve_l,
                                       "approach_used_l": samples[-1]["approach_fuel_used_l"]}
    estimate = None
    if drive_profile is None and fuel_log is None and engine_log is None and (name == "route" or fuel_rate_l_h is not None):
        # Пример O.S. GF40: 300 мл на 10–15 минут обычного полёта.
        rates = [1.2, 1.8] if fuel_rate_l_h is None else [fuel_rate_l_h, fuel_rate_l_h]
        hours = summary["duration_s"] / 3600
        estimate = {"rate_l_h": rates, "total_ml": [r * hours * 1000 for r in rates],
                    "source": "gf40" if fuel_rate_l_h is None else "user"}
    inventory = fuel_inventory(initial_fuel_l, samples, summary, estimate)
    if inventory is not None and inventory["shortfall_l"][1] > 0:
        status += (" · нехватка топлива" if inventory["shortfall_l"][0] > 0 else " · возможна нехватка топлива")
    if drive_profile is not None and summary["drive"]["unserved_wh"] > 0:
        status += " · превышена доступная мощность учебного привода"
    # Vertical legs have constant northing. The obstacle audit uses the
    # strictly northbound cruise section, while the collision guard checks all phases.
    pass_samples = samples if cycle is None else [
        row for row in samples if cycle.cruise_start_s <= row["time"] <= cycle.cruise_end_s
    ] or samples[-1:]
    return {
        "fuel_estimate": estimate, "inventory": inventory,
        "relief": terrain_layer(origin, world.bounds) if surface in ("flat", "utah") else None,
        "surface": surface, "terrain_grid": mesh, "gnss_outage": gnss_outage,
        "maneuvers": [asdict(item) for item in maneuvers],
        "passes": obstacle_passes(pass_samples, world, blockers),
        "scenario": scenario.title, "mass_kg": body.mass_kg,
        "hull_m": None if hull_m is None else list(hull_m),
        "test_body": body is TEST_BODY, "sensor_series": series,
        "fuel_source": ("Расчёт по учебной нагрузочной характеристике" if drive_profile is not None else
                        "журнал режимов и удельного расхода" if engine_log else
                        "журнал расходомера" if fuel_log else None),
        **asdict(world), "blockers": blockers, "pads": pads,
        "goal": cycle.goal_ned if cycle else DEMO_GOAL_NED if name == "route" else None,
        "samples": samples, "status": status,
        "summary": summary,
    }


def write_replay(path, replay):
    template = files("diam20k").joinpath("map_flight.html").read_text(encoding="utf-8")
    if template.count("/* FLIGHT_DATA */") != 1:
        raise ValueError("В шаблоне карты должна быть одна метка данных полёта")
    payload = json.dumps(replay, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")
    with Path(path).open("x", encoding="utf-8") as output:
        output.write(template.replace("/* FLIGHT_DATA */", payload))


def main():
    parser = argparse.ArgumentParser(description="Создать HTML с воспроизведением полёта 6-DOF.")
    parser.add_argument("--origin", type=float, nargs=3, metavar=("LAT", "LON", "H"),
                        default=(DEMO_ORIGIN.latitude_deg, DEMO_ORIGIN.longitude_deg,
                                 DEMO_ORIGIN.ellipsoid_height_m),
                        help="широта, долгота и высота уровня карты над эллипсоидом WGS 84")
    parser.add_argument("--output", type=Path, default=Path("map-flight.html"))
    parser.add_argument("--surface", choices=("flat", "lab", "utah"), default="flat", help="плоскость, учебные гряды или участок Юты")
    parser.add_argument("--gnss-outage", type=float, nargs=2, metavar=("FROM", "TO"),
                        help="исключить спутниковые измерения на интервале [FROM, TO), с; включает проверку ИНС")
    parser.add_argument("--initial-fuel-l", type=float, help="заданный объём топлива в начале записи, л")
    parser.add_argument("--calm", action="store_true", help="воспроизвести маршрут в штиль")
    parser.add_argument("--reference-log", type=Path, help="синхронные измерения высоты и скорости в NED")
    parser.add_argument("--scenario", choices=["route", *SCENARIOS], default="route")
    parser.add_argument("--full-cycle", action="store_true", help="взлёт, маршрут и посадка на площадку")
    parser.add_argument("--hull-m", type=float, nargs=3, metavar=("L", "B", "H"),
                        help="габариты учебной оболочки вокруг ЦМ, м")
    parser.add_argument("--body-config", type=Path, help="JSON с измеренными массой и тензором инерции")
    parser.add_argument("--inertial-check", action="store_true", help="послеполётное счисление по профилю BMI088")
    parser.add_argument("--instrument-rates", action="store_true",
                        help="интегрировать с шагом 5 мс и записать каналы на проектных частотах")
    parser.add_argument("--battery-log", type=Path, help="журнал time_s,voltage_v,current_a (разряд положителен)")
    parser.add_argument("--initial-battery-wh", type=float, help="включить расчёт расхода батареи, начальный запас в Вт·ч")
    parser.add_argument("--processor-w", type=float, default=4.0, help="мощность бортового процессора, Вт")
    fuel = parser.add_mutually_exclusive_group()
    fuel.add_argument("--drive-profile", type=Path, help="нагрузочная характеристика учебного привода маршрута, JSON")
    fuel.add_argument("--fuel-rate-l-h", type=float, help="оценка при заданном постоянном расходе, л/ч")
    fuel.add_argument("--engine-log", type=Path, help="журнал time_s,rpm,torque_nm,bsfc_g_kwh")
    fuel.add_argument("--fuel-log", type=Path, help="синхронный журнал time_s,flow_kg_s или time_s,flow_l_h")
    parser.add_argument("--field-ned-ut", type=float, nargs=3, help="местное магнитное поле NED, мкТл")
    args = parser.parse_args()
    try:
        replay = simulate_demo(MapOrigin(*args.origin), wind=not args.calm, name=args.scenario,
                               body=load_body(args.body_config) if args.body_config else TEST_BODY,
                               fuel_log=args.fuel_log, engine_log=args.engine_log,
                               field_ned_ut=args.field_ned_ut, instrument_rates=args.instrument_rates, hull_m=args.hull_m,
                               inertial_check=args.inertial_check, fuel_rate_l_h=args.fuel_rate_l_h,
                               battery_log=args.battery_log, surface=args.surface, gnss_outage=args.gnss_outage,
                               initial_fuel_l=args.initial_fuel_l, drive_profile=args.drive_profile,
                               initial_battery_wh=args.initial_battery_wh, processor_power_w=args.processor_w,
                               full_cycle=args.full_cycle)
        if args.reference_log is not None:
            replay["comparison"] = compare_recording(args.reference_log, replay["samples"])
        write_replay(args.output, replay)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(args.output.resolve())


if __name__ == "__main__":
    main()
