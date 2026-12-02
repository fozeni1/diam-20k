"""Открыть Gazebo с панелью управления и показателями ДИАМ-20К."""

import argparse
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from tempfile import TemporaryDirectory
from uuid import uuid4
from xml.etree import ElementTree as ET

from .gazebo_flight import prepare


def gui_config(world_path, replay_dir):
    window = ET.Element("window")
    ET.SubElement(window, "width").text = "1280"
    ET.SubElement(window, "height").text = "800"
    ET.SubElement(window, "dialog_on_exit").text = "false"
    window.append(ET.Element("style", material_theme="Light", material_primary="Teal",
                             material_accent="Teal"))
    plugins = ET.parse(world_path).getroot().findall("world/gui/plugin")
    supported = {"MinimalScene", "GzSceneManager", "InteractiveViewControl", "CameraTracking"}
    panel = ET.Element("plugin", filename="FlightPanel", name="FlightPanel")
    dock = ET.SubElement(panel, "gz-gui")
    ET.SubElement(dock, "title").text = "Показатели аппарата"
    ET.SubElement(dock, "property", key="state", type="string").text = "docked"
    ET.SubElement(dock, "property", key="width", type="double").text = "355"
    ET.SubElement(panel, "replay_dir").text = str(replay_dir)
    # Gazebo GUI configuration is an XML fragment with sibling window and plugin elements.
    return "\n".join(ET.tostring(item, encoding="unicode") for item in
                     [window, *[p for p in plugins if p.get("filename") in supported], panel])


def stop_process(process):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        except ProcessLookupError:
            process.wait()


def launch(directory, build_dir):
    gz = shutil.which("gz")
    if gz is None:
        raise RuntimeError("Установите Gazebo Sim Jetty, чтобы команда gz была доступна")
    # Keep a concurrently running Gazebo window independent.
    env = dict(os.environ, GZ_PARTITION=f"diam20k-cockpit-{uuid4().hex}")
    env["GZ_GUI_PLUGIN_PATH"] = os.pathsep.join(
        filter(None, (str(build_dir), env.get("GZ_GUI_PLUGIN_PATH")))
    )
    world_path = directory / "wind" / "world.sdf"
    with TemporaryDirectory(prefix="diam20k-cockpit-") as temp:
        config = Path(temp) / "gui.config"
        config.write_text(gui_config(world_path, directory), encoding="utf-8")
        server = subprocess.Popen([gz, "sim", "-r", "-s", world_path.name],
                                  cwd=world_path.parent, env=env, start_new_session=True)
        try:
            deadline = time.monotonic() + 90
            while server.poll() is None and time.monotonic() < deadline:
                try:
                    services = subprocess.run([gz, "service", "-l"], env=env, capture_output=True,
                                              text=True, timeout=4)
                except subprocess.TimeoutExpired:
                    continue
                if "/world/diam20k/set_pose" in services.stdout.splitlines():
                    break
                time.sleep(.25)
            else:
                raise RuntimeError("Gazebo не запустил сцену. Проверьте сообщения сервера выше")
            args = [gz, "sim", "-g", "--gui-config", str(config)]
            if sys.platform == "darwin":
                args.extend(("--render-engine-gui-api-backend", "opengl"))
            gui = subprocess.Popen(args, cwd=world_path.parent, env=env, start_new_session=True)
            try:
                if gui.wait():
                    raise RuntimeError("Окно Gazebo закрылось с ошибкой. Проверьте сообщения выше")
            finally:
                stop_process(gui)
        finally:
            stop_process(server)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("reports/gazebo-cockpit"))
    args = parser.parse_args(argv)
    project = Path.cwd()
    source = project / "gazebo"
    build_dir = project / "build" / "gazebo-cockpit"
    directory = args.directory.resolve()
    try:
        if not (source / "CMakeLists.txt").is_file():
            raise ValueError("Запустите команду из корня проекта")
        if not shutil.which("cmake"):
            raise RuntimeError("Для сборки панели нужен CMake")
        if not shutil.which("gz"):
            raise RuntimeError("Для запуска панели нужен Gazebo Sim Jetty")
        print("Подготовка панели Gazebo…", flush=True)
        for command in (["cmake", "-S", str(source), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"],
                        ["cmake", "--build", str(build_dir), "--parallel", "4"]):
            build = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if build.returncode:
                details = "\n".join(build.stdout.splitlines()[-25:])
                raise RuntimeError(f"Сборка панели не завершилась:\n{details}")
        for option in ("wind", "calm"):
            recording = directory / option
            if not (recording / "flight.json").is_file():
                print(f"Расчёт записи {option}…", flush=True)
                prepare(recording, drive_profile=project / "configs" / "lab-drive.json",
                        full_cycle=True, wind=option == "wind", gnss_outage=(60, 80))
        launch(directory, build_dir)
    except KeyboardInterrupt:
        return
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
