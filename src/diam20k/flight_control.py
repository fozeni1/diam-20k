"""Перерасчёт задания Gazebo для полного цикла на новгородской карте."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from .gazebo_flight import prepare
from .task_change import Maneuver

PROFILE = Path("configs/lab-drive.json")


def calculate(folder, wind, changes=()):
    status = prepare(folder, drive_profile=PROFILE, wind=wind, full_cycle=True,
                     gnss_outage=(60, 80), maneuvers=changes, export_html=False, interactive=True)
    if status != "Посадка завершена":
        raise ValueError(status)


def revise(source, change):
    """Пересчитать с тем же профилем. Смена записи допустима только при совпадении прошлого."""
    data = json.loads((source / "flight.json").read_text())
    history = [Maneuver(**item) for item in data["maneuvers"]]
    history.append(change)
    with TemporaryDirectory(dir=source.parent) as temp:
        run = Path(temp) / "checked"
        calculate(run, data["wind"], history)
        revised = json.loads((run / "flight.json").read_text())
        count = sum(row[0] <= change.start_s for row in data["frames"])
        for key in ("frames", "telemetry"):
            if data[key][:count] != revised[key][:count]:
                raise ValueError("Исходные данные изменились. Создайте новый полёт.")
        target = source.parent / uuid4().hex
        run.rename(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revise", type=Path, required=True)
    parser.add_argument("--task", type=float, nargs=4, required=True)
    args = parser.parse_args()
    try:
        print(revise(args.revise, Maneuver(*args.task)).resolve())
    except (ValueError, OSError, KeyError) as error:
        sys.exit(str(error))
