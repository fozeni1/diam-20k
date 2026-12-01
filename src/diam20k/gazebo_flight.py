"""Подготовить сцену Gazebo Sim и воспроизвести рассчитанный полёт."""

import argparse
from bisect import bisect_right
from dataclasses import replace
from importlib.resources import files
import json
from math import cos, isfinite, sin
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np

from .gazebo_world import AIRCRAFT_NAME, WORLD_NAME, gazebo_pose, write_world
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


def prepare(directory, *, terrain=None, map_path=None, drive_profile, body_config=None, wind=True,
            fuel_l=1.0, gnss_outage=None):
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
    )
    replay["terrain_name"] = name
    replay["map_lines"] = map_lines
    replay["map_source"] = map_source
    recording = {"terrain": name, "source": source, "status": replay["status"],
                 "map_source": map_source,
                 "frames": [pose_row(sample) for sample in replay["samples"]]}
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".gazebo-flight-", dir=directory.parent) as temp:
        run = Path(temp) / "run"
        run.mkdir()
        write_world(run, replay, origin)
        write_replay(run / "flight.html", replay)
        (run / "flight.json").write_text(
            json.dumps(recording, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        run.rename(directory)
    return recording["status"]


def send_pose(gz, frame):
    _, x, y, z, qx, qy, qz, qw = frame
    request = (f'name: "{AIRCRAFT_NAME}" position {{x: {x:.12g} y: {y:.12g} z: {z:.12g}}} '
               f"orientation {{x: {qx:.12g} y: {qy:.12g} z: {qz:.12g} w: {qw:.12g}}}")
    reply = subprocess.run(
        [gz, "service", "-s", f"/world/{WORLD_NAME}/set_pose", "--reqtype", "gz.msgs.Pose",
         "--reptype", "gz.msgs.Boolean", "--timeout", "2000", "--req", request],
        capture_output=True, text=True, timeout=5,
    )
    if reply.returncode != 0 or re.search(r"(?m)^\s*data:\s*true\s*$", reply.stdout) is None:
        detail = (reply.stderr.strip() or reply.stdout.strip())
        raise RuntimeError(f"Gazebo не принял положение. Проверьте запуск world.sdf. {detail}".rstrip())


def play(directory, *, speed=1.0, rate=5.0):
    """Передать кадры в запущенный Gazebo с заданным темпом воспроизведения."""
    if not all(isfinite(value) and value > 0 for value in (speed, rate)):
        raise ValueError("Скорость воспроизведения и частота кадров должны быть положительными")
    gz = shutil.which("gz")
    if gz is None:
        raise RuntimeError("Команда gz не найдена. Установите Gazebo Sim и добавьте его в PATH")
    path = Path(directory) / "flight.json"
    try:
        frames = json.loads(path.read_text(encoding="utf-8"))["frames"]
        if not frames or any(len(row) != 8 or not all(isfinite(value) for value in row) for row in frames):
            raise ValueError("Ожидаются строки с временем, положением и кватернионом")
        times = [row[0] for row in frames]
        if times[0] != 0 or any(a >= b for a, b in zip(times, times[1:])):
            raise ValueError("Время должно начинаться с нуля и строго возрастать")
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError(f"Некорректная запись {path}: {error}") from error

    send_pose(gz, frames[0])
    started = time.monotonic()
    index = 0
    while index < len(times) - 1:
        # CLI запускается на каждый кадр. Если запрос занял дольше интервала,
        # берём актуальный кадр, чтобы не накапливать запаздывание.
        elapsed = time.monotonic() - started
        next_time = min(times[-1], max(times[index + 1], times[index] + speed / rate))
        time.sleep(max(0., next_time / speed - elapsed))
        now = max(next_time, (time.monotonic() - started) * speed)
        index = bisect_right(times, now) - 1
        send_pose(gz, frames[index])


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
    build.add_argument("--gnss-outage", type=float, nargs=2, metavar=("FROM", "TO"))
    playback = commands.add_parser("play", help="показать запись в открытой сцене Gazebo")
    playback.add_argument("directory", type=Path)
    playback.add_argument("--speed", type=float, default=1.0, help="множитель темпа воспроизведения")
    playback.add_argument("--rate", type=float, default=5.0, help="целевая частота команд положения, Гц")
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            status = prepare(
                args.output_dir, terrain=args.terrain, map_path=args.map, drive_profile=args.drive_profile,
                body_config=args.body_config, wind=not args.calm, fuel_l=args.initial_fuel_l,
                gnss_outage=args.gnss_outage,
            )
            print(status)
            print(args.output_dir.resolve() / "world.sdf")
            print(args.output_dir.resolve() / "flight.html")
        else:
            play(args.directory, speed=args.speed, rate=args.rate)
    except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
