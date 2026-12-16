"""Подготовить сцену Gazebo Sim и воспроизвести рассчитанный полёт."""

import argparse
from bisect import bisect_right
from dataclasses import replace
from functools import partial
from importlib.resources import files
import json
from math import acos, asin, atan2, cos, degrees, hypot, isfinite, sin
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

from .gazebo_transport import open_pose_sender
from .gazebo_world import (AIRCRAFT_NAME, PROPELLER_NAME, PROPELLER_SPIN_REV_S, WORLD_NAME, gazebo_pose,
                           propeller_offset, propeller_pose, write_world)
from .geography import MapOrigin
from .map_flight import simulate_demo, write_replay
from .obstacle_map import DEMO_MAP
from .parameters import load_body
from .scenarios import TEST_BODY

def load_terrain(path=None):
    """Прочитать сетку высот над общим локальным нулём и её привязку."""
    resource = files("diam20k").joinpath("city-grid.json") if path is None else Path(path)
    data = json.loads(resource.read_text(encoding="utf-8"))
    try:
        if not isinstance(data["name"], str) or not data["name"].strip():
            raise ValueError("Название сетки высот должно быть непустой строкой")
        origin = MapOrigin(*map(float, data["origin"]))
        grid = {key: data[key] for key in ("north0", "east0", "step", "heights")}
        for key in ("north0", "east0", "step"):
            grid[key] = float(grid[key])
    except (KeyError, TypeError) as error:
        raise ValueError("Сетке нужны name, origin, north0, east0, step и heights") from error
    return origin, grid, data["name"], data.get("source")


def load_map(path, origin):
    """Читать линии карты в тех же координатах NED, что и сетка высот."""
    data = json.loads(path.read_text(encoding="utf-8"))
    try:
        if MapOrigin(*map(float, data["origin"])) != origin:
            raise ValueError("Начало координат карты должно совпадать с сеткой высот")
        if not isinstance(data["lines"], list):
            raise ValueError("Поле lines должно быть массивом")
        for line in data["lines"]:
            points = np.asarray(line["points"], dtype=float)
            if (line["kind"] not in ("road", "waterway") or points.ndim != 2 or
                    points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all()):
                raise ValueError("Линия карты требует kind (road или waterway) и пару N, E на точку")
            line["points"] = points.tolist()
    except (KeyError, TypeError) as error:
        raise ValueError("Карте нужны origin и список линий с kind и points") from error
    return data["lines"], data.get("source")


def pose_row(sample):
    """Строка для Gazebo: время, ENU и кватернион FLU → ENU (x, y, z, w)."""
    x, y, z, roll, pitch, yaw = gazebo_pose(sample)
    sr, cr = sin(roll / 2), cos(roll / 2)
    sp, cp = sin(pitch / 2), cos(pitch / 2)
    sy, cy = sin(yaw / 2), cos(yaw / 2)
    return list(map(float, (
        sample["time"], x, y, z,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )))


def engine_running(sample):
    """Маршевый двигатель работает, пока расчёт списывает на него топливо."""
    return (sample.get("fuel_rate_l_h") or 0.0) > 0


def propeller_angles(samples):
    """Накопленный угол поворота винта к каждому кадру, рад. При остановке двигателя угол замирает."""
    angles = [0.0]
    for before, after in zip(samples, samples[1:]):
        turning = engine_running(before) and engine_running(after)
        step = 2 * np.pi * PROPELLER_SPIN_REV_S * (after["time"] - before["time"]) if turning else 0.0
        angles.append(angles[-1] + step)
    return angles


def telemetry_row(sample, avionics):
    attitude = sample["attitude"]
    velocity = sample["velocity"]
    onboard = sample.get("avionics", {})
    fuel = sample.get("fuel_remaining_l")
    return {
        "phase": sample.get("phase"),
        "engine_running": engine_running(sample),
        "agl_m": sample["agl_m"],
        "air_temperature_c": sample["sensors"].get("air_temperature_c"),
        "sensors": sample["sensors"],
        "speed_m_s": hypot(*velocity[:2]),
        "climb_m_s": -velocity[2],
        "heading_deg": degrees(atan2(attitude[1][0], attitude[0][0])) % 360,
        "pitch_deg": degrees(asin(max(-1., min(1., -attitude[2][0])))),
        "roll_deg": degrees(atan2(attitude[2][1], attitude[2][2])),
        "wind_m_s": sample["wind_east"],
        "fuel_remaining_l": fuel[0] if fuel is not None else None,
        "fuel_used_l": sample.get("fuel_used_l"),
        "fuel_rate_l_h": sample.get("fuel_rate_l_h"),
        "landing_reserve_l": sample.get("landing_reserve_l"),
        "approach_fuel_used_l": sample.get("approach_fuel_used_l"),
        "battery_wh": onboard.get("battery_remaining_wh"),
        "battery_initial_wh": avionics.get("battery_initial_wh"),
        "electric_used_wh": onboard.get("electric_used_wh"),
        "power_w": avionics.get("electric_power_w"),
        "ultrasound_m": sample["sensors"].get("ultrasonic_range_m"),
        "gnss_available": onboard.get("gnss_available"),
        "ins_error_m": sample.get("ins_online_error_m"),
    }


def prepare(directory, *, terrain=None, map_path=None, drive_profile, body_config=None, wind=True,
            fuel_l=1.0, battery_wh=10.0, processor_w=4.0, gnss_outage=None, full_cycle=False, maneuvers=(),
            export_html=True, interactive=False):
    directory = Path(directory).resolve()
    if directory.exists():
        raise FileExistsError(f"Каталог уже существует: {directory}. Выберите новый --output-dir")
    origin, grid, name, source = load_terrain(terrain)
    if map_path is not None:
        map_path = Path(map_path)
    elif terrain is None:
        map_path = files("diam20k").joinpath("city-map.json")
    map_lines, map_source = load_map(map_path, origin) if map_path is not None else ([], None)
    # Keep the existing roofs and footprints. Extend the boxes below the lowest
    # terrain sample so the same obstacles reach the terrain in both views.
    bottom = max(0., -float(np.min(np.asarray(grid["heights"], dtype=float))))
    world = replace(DEMO_MAP, obstacles=tuple(
        replace(box, maximum_ned=(*box.maximum_ned[:2], bottom))
        for box in DEMO_MAP.obstacles
    ))
    replay = simulate_demo(
        origin, world=world, terrain_grid=grid,
        body=load_body(body_config) if body_config else TEST_BODY,
        drive_profile=drive_profile, wind=wind, initial_fuel_l=fuel_l, hull_m=(2, 4, 1),
        field_ned_ut=(20, 0, 40), instrument_rates=True, gnss_outage=gnss_outage,
        initial_battery_wh=battery_wh, processor_power_w=processor_w,
        full_cycle=full_cycle, maneuvers=maneuvers, interactive=interactive,
    )
    replay["terrain_name"] = name
    replay["map_lines"] = map_lines
    replay["map_source"] = map_source
    recording = {"maneuvers": replay["maneuvers"], "wind": wind, "terrain": name, "source": source, "status": replay["status"],
                 "map_source": map_source,
                 "frames": [pose_row(sample) for sample in replay["samples"]],
                 "propeller": {"offset_m": list(propeller_offset(replay)),
                               "angle_rad": propeller_angles(replay["samples"])},
                 "telemetry": [telemetry_row(sample, replay["summary"].get("avionics", {}))
                               for sample in replay["samples"]]}
    if full_cycle:
        recording["phases"] = [
            {"name": frame["phase"], "time_s": frame["time"]}
            for i, frame in enumerate(replay["samples"])
            if i == 0 or replay["samples"][i - 1]["phase"] != frame["phase"]
        ]
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".gazebo-flight-", dir=directory.parent) as temp:
        run = Path(temp) / "run"
        run.mkdir()
        write_world(run, replay, origin, recording["frames"][0])
        if export_html:
            write_replay(run / "flight.html", replay)
        (run / "flight.json").write_text(
            json.dumps(recording, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        run.rename(directory)
    return recording["status"]


def send_pose(gz, frame, model=AIRCRAFT_NAME):
    _, x, y, z, qx, qy, qz, qw = frame
    request = (f'name: "{model}" position {{x: {x:.12g} y: {y:.12g} z: {z:.12g}}} '
               f"orientation {{x: {qx:.12g} y: {qy:.12g} z: {qz:.12g} w: {qw:.12g}}}")
    reply = subprocess.run(
        [gz, "service", "-s", f"/world/{WORLD_NAME}/set_pose", "--reqtype", "gz.msgs.Pose",
         "--reptype", "gz.msgs.Boolean", "--timeout", "2000", "--req", request],
        capture_output=True, text=True, timeout=5,
    )
    if reply.returncode != 0 or re.search(r"(?m)^\s*data:\s*true\s*$", reply.stdout) is None:
        detail = (reply.stderr.strip() or reply.stdout.strip())
        raise RuntimeError(f"Gazebo не принял положение. Проверьте запуск world.sdf. {detail}".rstrip())


def interpolate_pose(frames, times, time_s):
    """Interpolate along the recorded segment and the shortest quaternion arc."""
    if time_s >= times[-1]:
        return frames[-1].tolist()
    i = bisect_right(times, time_s) - 1
    before, after = frames[i], frames[i + 1]
    fraction = (time_s - times[i]) / (times[i + 1] - times[i])
    position = (1 - fraction) * before[1:4] + fraction * after[1:4]
    q0, q1 = before[4:], after[4:]
    alignment = float(np.clip(q0 @ q1, -1, 1))
    if alignment < 0:
        q1, alignment = -q1, -alignment
    if alignment > 0.9995:
        orientation = (1 - fraction) * q0 + fraction * q1
    else:
        angle = acos(alignment)
        orientation = sin((1 - fraction) * angle) * q0 + sin(fraction * angle) * q1
    orientation /= np.linalg.norm(orientation)
    return [time_s, *position.tolist(), *orientation.tolist()]


def play(directory, *, speed=1.0, rate=None, phase=None, follow=False):
    """Передать кадры в запущенный Gazebo с заданным темпом воспроизведения."""
    if not (isfinite(speed) and speed > 0 and (rate is None or isfinite(rate) and rate > 0)):
        raise ValueError("Скорость воспроизведения и частота кадров должны быть положительными")
    gz = shutil.which("gz")
    if gz is None:
        raise RuntimeError("Команда gz не найдена. Установите Gazebo Sim и добавьте его в PATH")
    path = Path(directory) / "flight.json"
    try:
        recording = json.loads(path.read_text(encoding="utf-8"))
        frames = np.asarray(recording["frames"], dtype=float)
        if frames.ndim != 2 or not len(frames) or frames.shape[1] != 8 or not np.isfinite(frames).all():
            raise ValueError("Ожидаются строки с временем, положением и кватернионом")
        times = frames[:, 0]
        if times[0] != 0 or np.any(np.diff(times) <= 0):
            raise ValueError("Время должно начинаться с нуля и строго возрастать")
        norms = np.linalg.norm(frames[:, 4:], axis=1)
        if not np.all(np.isfinite(norms) & (norms > 0)):
            raise ValueError("Нулевой или некорректный кватернион")
        frames[:, 4:] /= norms[:, None]
        # В записях без винта (старых или собранных вручную) двигаем только аппарат.
        propeller = recording.get("propeller")
        if propeller is not None:
            offset = np.asarray(propeller["offset_m"], dtype=float)
            angles = np.asarray(propeller["angle_rad"], dtype=float)
            if offset.shape != (3,) or angles.shape != times.shape or not (
                    np.isfinite(offset).all() and np.isfinite(angles).all()):
                raise ValueError("Для винта нужны смещение из трёх чисел и угол на каждый кадр")
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError(f"Некорректная запись {path}: {error}") from error

    if phase is not None:
        phases = recording.get("phases", [])
        index = next((i for i, mark in enumerate(phases) if mark["name"] == phase), None)
        if index is None:
            raise ValueError("Этой фазы в записи нет. Выберите запись, созданную с --full-cycle")
        begin = phases[index]["time_s"]
        end = phases[index + 1]["time_s"] if index + 1 < len(phases) else times[-1]
        chosen = slice(np.searchsorted(times, begin), np.searchsorted(times, end, side="right"))
        frames = frames[chosen].copy()
        if propeller is not None:
            angles = angles[chosen]
        if not len(frames):
            raise ValueError("В выбранной фазе нет кадров")
        times = frames[:, 0]
        times -= times[0]
    if follow:
        track = (f'track_mode: FOLLOW follow_target {{name: "{AIRCRAFT_NAME}"}} '
                 "follow_offset {x: -14 y: -10 z: 6} follow_pgain: 0.1 track_pgain: 0.15")
        subprocess.run([gz, "topic", "-t", "/gui/track", "-m", "gz.msgs.CameraTrack", "-p", track],
                       check=True, timeout=5)

    native = open_pose_sender(gz)
    send = native if native is not None else partial(send_pose, gz)
    if native is None:
        print("Быстрый транспорт Gazebo недоступен. Используется запуск команды gz для каждого кадра.",
              file=sys.stderr)
    turn = None
    if propeller is not None:
        turn = open_pose_sender(gz, PROPELLER_NAME) if native is not None else None
        if turn is None:
            turn = partial(send_pose, gz, model=PROPELLER_NAME)

    def show(frame):
        send(frame)
        if turn is not None:
            turn(propeller_pose(frame, offset, float(np.interp(frame[0], times, angles))))

    interval = 1 / (rate if rate is not None else (30.0 if native is not None else 5.0))
    duration = times[-1] / speed
    try:
        show(frames[0].tolist())
        started = time.monotonic()
        elapsed = 0.0
        while elapsed < duration:
            target = min(duration, elapsed + interval)
            time.sleep(max(0., target - (time.monotonic() - started)))
            elapsed = max(target, time.monotonic() - started)
            if elapsed >= duration:
                show(frames[-1].tolist())
            else:
                show(interpolate_pose(frames, times, elapsed * speed))
    finally:
        for sender in (send, turn):
            if hasattr(sender, "close"):
                sender.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare", help="рассчитать полёт и подготовить сцену")
    build.add_argument("--output-dir", type=Path, default=Path("reports/gazebo-city"))
    build.add_argument("--terrain", type=Path, help="JSON сетки с географической привязкой")
    build.add_argument("--map", type=Path, help="JSON линий карты с той же географической привязкой")
    build.add_argument("--drive-profile", type=Path, default=Path("configs/lab-drive.json"))
    build.add_argument("--body-config", type=Path, help="JSON с измеренными массой и инерцией")
    build.add_argument("--calm", action="store_true", help="отключить ветер")
    build.add_argument("--initial-fuel-l", type=float, default=1.0)
    build.add_argument("--initial-battery-wh", type=float, default=10.0)
    build.add_argument("--processor-w", type=float, default=4.0)
    build.add_argument("--gnss-outage", type=float, nargs=2, metavar=("FROM", "TO"))
    build.add_argument("--full-cycle", action="store_true", help="взлёт, маршрут и вертикальная посадка")
    playback = commands.add_parser("play", help="показать запись в открытой сцене Gazebo")
    playback.add_argument("directory", type=Path)
    playback.add_argument("--speed", type=float, default=1.0, help="множитель темпа воспроизведения")
    playback.add_argument("--rate", type=float, help="частота кадров, Гц (30 через транспорт, 5 через CLI)")
    playback.add_argument("--phase", choices=("takeoff", "landing"), help="показать только взлёт или посадку")
    playback.add_argument("--follow", action="store_true", help="направить камеру на аппарат")
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            status = prepare(
                args.output_dir, terrain=args.terrain, map_path=args.map, drive_profile=args.drive_profile,
                body_config=args.body_config, wind=not args.calm, fuel_l=args.initial_fuel_l,
                battery_wh=args.initial_battery_wh, processor_w=args.processor_w,
                gnss_outage=args.gnss_outage, full_cycle=args.full_cycle,
            )
            print(status)
            print(args.output_dir.resolve() / "world.sdf")
            print(args.output_dir.resolve() / "flight.html")
        else:
            play(args.directory, speed=args.speed, rate=args.rate, phase=args.phase, follow=args.follow)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
