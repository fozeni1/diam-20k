"""Открыть Gazebo с панелью управления и показателями ДИАМ-20К."""

import argparse
import json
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

from .flight_control import calculate
from .gazebo_world import add_reference_track


def gui_config(world_path, replay_dir):
    window = ET.Element("window")
    ET.SubElement(window, "width").text = "1280"
    ET.SubElement(window, "height").text = "800"
    ET.SubElement(window, "dialog_on_exit").text = "false"
    window.append(ET.Element("style", material_theme="Light", material_primary="Teal",
                             material_accent="Teal"))
    plugins = ET.parse(world_path).getroot().findall("world/gui/plugin")
    supported = {"MinimalScene", "GzSceneManager", "InteractiveViewControl", "CameraTracking"}
    for plugin in plugins:
        if plugin.get("filename") in supported - {"MinimalScene"}:
            settings = ET.SubElement(plugin, "gz-gui")
            # Служебные плагины оставляют место для приборов.
            for key, kind, value in (("state", "string", "floating"), ("width", "double", "5"),
                                     ("height", "double", "5"), ("resizable", "bool", "false"),
                                     ("showTitleBar", "bool", "false")):
                ET.SubElement(settings, "property", key=key, type=kind).text = value
    panel = ET.Element("plugin", filename="FlightPanel", name="FlightPanel")
    dock = ET.SubElement(panel, "gz-gui")
    ET.SubElement(dock, "title").text = "Показатели аппарата"
    ET.SubElement(dock, "property", key="state", type="string").text = "floating"
    ET.SubElement(dock, "property", key="width", type="double").text = "355"
    ET.SubElement(dock, "property", type="double", key="z").text = "2"
    ET.SubElement(dock, "property", type="bool", key="showTitleBar").text = "false"
    anchors = ET.SubElement(dock, "anchors", target="3D View")
    for edge in ("right", "top", "bottom"):
        ET.SubElement(anchors, "line", own=edge, target=edge)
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


def cockpit_world(directory, temp):
    """Добавить в сцену обе исходные траектории, не изменяя записи полёта."""
    source = directory / "wind"
    tree = ET.parse(source / "world.sdf")
    for uri in tree.findall(".//mesh/uri"):
        uri.text = str((source / uri.text).resolve())
    for mode in ("wind", "calm"):
        recording = json.loads((directory / mode / "flight.json").read_text())
        add_reference_track(tree.find("world"), temp, mode, recording["frames"])
    target = temp / "world.sdf"
    tree.write(target, encoding="utf-8", xml_declaration=True)
    return target


def launch(directory, build_dir):
    gz = shutil.which("gz")
    if gz is None:
        raise RuntimeError("Установите Gazebo Sim Harmonic или Jetty, чтобы команда gz была доступна")
    # Keep a concurrently running Gazebo window independent.
    env = dict(os.environ, DIAM_PYTHON=sys.executable, DIAM_PROJECT=str(Path.cwd()),
               GZ_PARTITION=f"diam20k-cockpit-{uuid4().hex}")
    env["GZ_GUI_PLUGIN_PATH"] = os.pathsep.join(
        filter(None, (str(build_dir), env.get("GZ_GUI_PLUGIN_PATH")))
    )
    with TemporaryDirectory(prefix="diam20k-cockpit-") as temp:
        world_path = cockpit_world(directory, Path(temp))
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
                # На macOS отдельный поток Qt Quick падает при обновлении элементов панели.
                env["QSG_RENDER_LOOP"] = "basic"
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
    directory = args.directory.resolve() / "continuous-v1"
    try:
        if not (source / "CMakeLists.txt").is_file():
            raise ValueError("Запустите команду из корня проекта")
        if not shutil.which("cmake"):
            raise RuntimeError("Для сборки панели нужен CMake")
        if not shutil.which("gz"):
            raise RuntimeError("Для запуска панели нужен Gazebo Sim Harmonic или Jetty")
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
                calculate(recording, wind=option == "wind")
        launch(directory, build_dir)
    except KeyboardInterrupt:
        return
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
