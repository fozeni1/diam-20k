"""Export the simulator's geometry and aircraft pose to Gazebo Sim (ENU/FLU)."""

from math import atan2, ceil, hypot, pi
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from .relief import TerrainGrid


WORLD_NAME = "diam20k"
AIRCRAFT_NAME = "diam20k_aircraft"
# Винт — отдельная модель: её положение задаётся тем же сервисом, что и у аппарата,
# поэтому она может вращаться вокруг продольной оси, пока работает двигатель.
PROPELLER_NAME = "diam20k_propeller"
_NED_TO_ENU = np.array(((0, 1, 0), (1, 0, 0), (0, 0, -1)))
_FLU_TO_FRD = np.diag((1, -1, -1))

# Маршевый ДВС в хвосте с толкающим винтом. Прототип O.S. GF40: четырёхтактный,
# 40 см³, как и двигатель в описании ДИАМ-20К. Размеры условные, по порядку
# величины: картер 0,15 м, винт 20 дюймов. На расчёт движения модель не влияет.
# Скорость вращения в сцене условная: при настоящих тысячах оборотов в минуту
# лопасти на 30 кадрах в секунду слились бы или «пошли назад».
ENGINE_NAME = "O.S. GF40"
ENGINE_LENGTH_M = 0.15
ENGINE_RADIUS_M = 0.06
PROPELLER_RADIUS_M = 0.254
PROPELLER_SPIN_REV_S = 2.0


def propeller_offset(replay):
    """Центр винта в осях корпуса Gazebo (вперёд, влево, вверх), м."""
    length = (replay["hull_m"] or (2.0, 4.0, 1.0))[0]
    return (-length / 2 - ENGINE_LENGTH_M, 0.0, 0.0)


def propeller_pose(frame, offset, angle_rad):
    """Строка положения винта по строке аппарата: тот же формат, поворот вокруг оси x корпуса."""
    time_s, x, y, z, qx, qy, qz, qw = frame
    vector = np.array((qx, qy, qz))
    offset = np.asarray(offset, dtype=float)
    # Поворот вектора кватернионом: v + 2w(q×v) + 2q×(q×v).
    cross = np.cross(vector, offset)
    shift = offset + 2 * qw * cross + 2 * np.cross(vector, cross)
    sine, cosine = np.sin(angle_rad / 2), np.cos(angle_rad / 2)
    # Произведение q ⊗ (sin, 0, 0, cos): сначала вращение винта, затем ориентация корпуса.
    spin = (qw * sine + qx * cosine, qy * cosine + qz * sine, qz * cosine - qy * sine,
            qw * cosine - qx * sine)
    return [time_s, x + shift[0], y + shift[1], z + shift[2], *map(float, spin)]


def gazebo_pose(sample):
    """Return x/y/z and roll/pitch/yaw for one NED/FRD replay frame."""
    north, east, down = sample["ned"]
    rotation = _NED_TO_ENU @ sample["attitude"] @ _FLU_TO_FRD
    horizontal = hypot(rotation[0, 0], rotation[1, 0])
    pitch = atan2(-rotation[2, 0], horizontal)
    if horizontal > 1e-10:
        roll = atan2(rotation[2, 1], rotation[2, 2])
        yaw = atan2(rotation[1, 0], rotation[0, 0])
    else:
        # At vertical pitch use the equivalent rotation with zero roll.
        roll = 0.0
        yaw = atan2(-rotation[0, 1], rotation[1, 1])
    return east, north, -down, roll, pitch, yaw


def _numbers(values):
    return " ".join(f"{value:.15g}" for value in values)


def _element(parent, tag, value):
    ET.SubElement(parent, tag).text = value


def _write_mesh(path, name, vertices, faces):
    vertices = np.asarray(vertices)
    triangles = vertices[np.asarray(faces) - 1]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    with path.open("w", encoding="utf-8") as mesh:
        mesh.write(f"o {name}\n")
        for vertex in vertices:
            mesh.write("v " + _numbers(vertex) + "\n")
        for normal, length in zip(normals, lengths):
            mesh.write("vn " + _numbers(normal / length if length else (0, 0, 1)) + "\n")
        for index, (a, b, c) in enumerate(faces, 1):
            mesh.write(f"f {a}//{index} {b}//{index} {c}//{index}\n")


def _terrain_mesh(path, grid, bounds):
    if grid is None:
        north = [bounds["minimum_ned"][0], bounds["maximum_ned"][0]]
        east = [bounds["minimum_ned"][1], bounds["maximum_ned"][1]]
        heights = np.zeros((2, 2))
    else:
        heights = np.asarray(grid["heights"])
        rows, cols = heights.shape
        north = grid["north0"] + grid["step"] * np.arange(rows)
        east = grid["east0"] + grid["step"] * np.arange(cols)

    vertices = [(x, y, heights[i, j]) for i, y in enumerate(north) for j, x in enumerate(east)]
    cols = len(east)
    faces = []
    # Both upward-facing triangles share TerrainGrid's (1,0)–(0,1) diagonal.
    for i in range(len(north) - 1):
        for j in range(cols - 1):
            a = i * cols + j + 1
            faces.extend(((a, a + 1, a + cols), (a + 1, a + cols + 1, a + cols)))
    _write_mesh(path, "terrain", vertices, faces)


def _model(world, name, pose, *, static=True):
    model = ET.SubElement(world, "model", name=name)
    _element(model, "static", "true" if static else "false")
    _element(model, "pose", _numbers(pose))
    return ET.SubElement(model, "link", name="link")


def _geometry(link, name, shape, parameters, color, *, pose=None, collision=False):
    for kind in ("visual", "collision") if collision else ("visual",):
        part = ET.SubElement(link, kind, name=f"{name}_{kind}")
        if pose is not None:
            _element(part, "pose", _numbers(pose))
        form = ET.SubElement(ET.SubElement(part, "geometry"), shape)
        for tag, value in parameters.items():
            _element(form, tag, value)
        if kind == "visual":
            material = ET.SubElement(part, "material")
            _element(material, "ambient", color)
            _element(material, "diffuse", color)


def _map_ribbon(points, width, surface):
    """Sample a strip along a polyline and drape its vertices over the height grid."""
    centers = np.asarray(points, dtype=float)[:, ::-1]  # North/east → x/y
    legs = np.diff(centers, axis=0)
    centers = centers[np.r_[True, np.any(legs != 0, axis=1)]]
    if len(centers) < 2:
        return []
    legs = np.diff(centers, axis=0)
    lengths = np.linalg.norm(legs, axis=1)
    left = legs[:, [1, 0]] * [-1, 1] / lengths[:, None]
    pairs = []
    for i, (start, delta, length) in enumerate(zip(centers[:-1], legs, lengths)):
        if i:
            normal = left[i - 1] + left[i]
            norm = np.linalg.norm(normal)
            if norm > 1e-8:
                # Limit very sharp miters to twice the half width.
                normal /= norm * max(.5, np.dot(normal / norm, left[i]))
            else:
                normal = left[i]
        else:
            normal = left[i]
        pairs.append((start, normal))
        divisions = ceil(length / 8)
        pairs.extend((start + delta * j / divisions, left[i]) for j in range(1, divisions))
    pairs.append((centers[-1], left[-1]))

    vertices = []
    for center, normal in pairs:
        for side in (1, -1):
            x, y = center + side * width / 2 * normal
            height = 0.
            if surface is not None:
                x = float(np.clip(x, surface.east0,
                                  surface.east0 + (surface.cols - 1) * surface.step))
                y = float(np.clip(y, surface.north0,
                                  surface.north0 + (surface.rows - 1) * surface.step))
                height = surface.height(y, x)
            vertices.append((x, y, height + .25))
    return vertices


def _map_layers(world, directory, replay):
    features = replay.get("map_lines")
    if not features:
        return
    grid = replay["terrain_grid"]
    surface = TerrainGrid(**grid) if grid is not None else None
    for kind, width, color in (("road", 5., "0.20 0.23 0.24 1"),
                               ("waterway", 8., "0.10 0.46 0.76 1")):
        vertices, faces = [], []
        for feature in features:
            if feature["kind"] != kind or len(feature["points"]) < 2:
                continue
            strip = _map_ribbon(feature["points"], width, surface)
            for i in range(0, len(strip) - 2, 2):
                a = len(vertices) + i + 1
                faces.extend(((a, a + 1, a + 2), (a + 1, a + 3, a + 2)))
            vertices.extend(strip)
        if not faces:
            continue
        filename = f"map_{kind}.obj"
        _write_mesh(directory / filename, kind, vertices, faces)
        layer = _model(world, f"map_{kind}", (0, 0, 0, 0, 0, 0))
        _geometry(layer, kind, "mesh", {"uri": filename}, color)


def add_reference_track(world, directory, mode, frames):
    """Пунктир по исходным кадрам ENU. В расчёт препятствий он не входит."""
    vertices, faces = [], []
    # При 20 Гц и 20 м/с получаем штрихи по 4 м через 4 м.
    for a, b in zip(frames[::8], frames[4::8]):
        if b[2] - a[2] < .1:
            continue
        first = len(vertices) + 1
        for row in (a, b):
            x, y, z = row[1:4]
            for dx, dz in ((-.12, -.12), (-.12, .12), (.12, .12), (.12, -.12)):
                vertices.append((x + dx, y, z + dz))
        for i in range(4):
            j = (i + 1) % 4
            faces.extend(((first+i, first+j, first+4+i), (first+j, first+4+j, first+4+i)))
        faces.extend(((first, first+2, first+1), (first, first+3, first+2),
                      (first+4, first+5, first+6), (first+4, first+6, first+7)))
    name = "diam20k_reference_" + mode
    filename = name + ".obj"
    _write_mesh(directory / filename, name, vertices, faces)
    link = _model(world, name, (0, 0, -1000, 0, 0, 0), static=False)
    _element(link, "gravity", "false")
    _geometry(link, "course", "mesh", {"uri": filename}, "1 0.72 0.06 1")
    _element(link.find("visual"), "cast_shadows", "false")
    _element(link.find("visual/material"), "emissive", "0.9 0.51 0.02 1")


def _aircraft(world, replay):
    # Keep the model on the dynamic pose stream. No gravity or collisions
    # alter the pose sent by Python between updates.
    link = _model(world, AIRCRAFT_NAME, gazebo_pose(replay["samples"][0]), static=False)
    _element(link, "gravity", "false")
    length, span, height = replay["hull_m"] or (2.0, 4.0, 1.0)
    white = "0.91 0.94 0.96 1"
    orange = "1 0.35 0.05 1"
    _geometry(link, "fuselage", "ellipsoid",
              {"radii": _numbers((length / 2, span * .065, height * .23))}, white)
    _geometry(link, "wing", "box", {"size": _numbers((length * .24, span, height * .07))},
              white, pose=(-length * .09, 0, 0, 0, 0, 0))
    _geometry(link, "nose", "ellipsoid",
              {"radii": _numbers((length * .11, span * .045, height * .17))}, orange,
              pose=(length * .36, 0, 0, 0, 0, 0))
    _geometry(link, "tail", "box",
              {"size": _numbers((length * .19, span * .03, height * .46))}, orange,
              pose=(-length * .33, 0, height * .27, 0, 0, 0))
    # Цилиндры SDF вытянуты вдоль z; поворот на 90° по тангажу кладёт ось вдоль корпуса.
    along = (0, pi / 2, 0)
    dark = "0.24 0.29 0.32 1"
    engine_x = -length / 2 - ENGINE_LENGTH_M / 2 + .02
    _geometry(link, "engine", "cylinder",
              {"radius": _numbers((ENGINE_RADIUS_M,)), "length": _numbers((ENGINE_LENGTH_M,))},
              dark, pose=(engine_x, 0, 0, *along))
    _geometry(link, "engine_cylinder_head", "box", {"size": _numbers((.07, .07, .11))},
              "0.62 0.65 0.67 1", pose=(engine_x, 0, ENGINE_RADIUS_M + .04, 0, 0, 0))
    if replay.get("pads"):
        for side in (-1, 1):
            _geometry(link, f"skid_{side}", "box",
                      {"size": _numbers((length * .75, height * .055, height * .05))},
                      "0.24 0.29 0.32 1", pose=(0, side * span * .075, -height * .475, 0, 0, 0))
            for fore in (-1, 1):
                _geometry(link, f"skid_support_{fore}_{side}", "box",
                          {"size": _numbers((height * .05, height * .05, height * .28))},
                          "0.24 0.29 0.32 1",
                          pose=(fore * length * .22, side * span * .075, -height * .33, 0, 0, 0))
    for fore in (-1, 1):
        for side in (-1, 1):
            _geometry(link, f"rotor_{fore}_{side}", "cylinder",
                      {"radius": _numbers((span * .075,)), "length": _numbers((height * .04,))},
                      "0.24 0.29 0.32 1", pose=(fore * length * .31, side * span * .26, height * .2, 0, 0, 0))


def _propeller(world, replay, first_frame):
    x, y, z, qx, qy, qz, qw = propeller_pose(first_frame, propeller_offset(replay), 0.0)[1:]
    roll = atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
    pitch = np.arcsin(np.clip(2 * (qw * qy - qz * qx), -1, 1))
    yaw = atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    link = _model(world, PROPELLER_NAME, (x, y, z, roll, pitch, yaw), static=False)
    _element(link, "gravity", "false")
    blade = {"size": _numbers((.012, 2 * PROPELLER_RADIUS_M, .045))}
    _geometry(link, "blade_pair_1", "box", blade, "0.24 0.29 0.32 1")
    _geometry(link, "blade_pair_2", "box", blade, "0.24 0.29 0.32 1", pose=(0, 0, 0, pi / 2, 0, 0))
    _geometry(link, "spinner", "ellipsoid", {"radii": _numbers((.05, .03, .03))},
              "1 0.35 0.05 1", pose=(-.03, 0, 0, 0, 0, 0))


def _gui(world, bounds):
    gui = ET.SubElement(world, "gui")
    view = ET.SubElement(gui, "plugin", filename="MinimalScene", name="3D View")
    panel = ET.SubElement(view, "gz-gui")
    _element(panel, "title", "3D View")
    ET.SubElement(panel, "property", type="bool", key="showTitleBar").text = "false"
    ET.SubElement(panel, "property", type="string", key="state").text = "docked"
    n0, e0 = bounds["minimum_ned"][:2]
    n1, e1 = bounds["maximum_ned"][:2]
    north, east = (n0 + n1) / 2, (e0 + e1) / 2
    size = max(n1 - n0, e1 - e0)
    _element(view, "engine", "ogre2")
    _element(view, "scene", "scene")
    _element(view, "ambient_light", "0.68 0.68 0.68")
    _element(view, "background_color", "0.16 0.23 0.31")
    _element(view, "camera_pose", _numbers((east - size * .72, north, size * .82, 0, atan2(.82, .72), 0)))
    clip = ET.SubElement(view, "camera_clip")
    _element(clip, "near", "0.2")
    _element(clip, "far", _numbers((size * 5,)))
    for filename, title in (("GzSceneManager", "Scene Manager"), ("InteractiveViewControl", "View Control"),
                            ("EntityTree", "Entity Tree"), ("CameraTracking", "Camera Tracking")):
        ET.SubElement(gui, "plugin", filename=filename, name=title)


def write_world(directory, replay, origin, first_frame=None):
    """Write world.sdf and terrain.obj together. Launch Gazebo from this directory."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    bounds = replay["bounds"]
    _terrain_mesh(directory / "terrain.obj", replay["terrain_grid"], bounds)

    sdf = ET.Element("sdf", version="1.8")
    world = ET.SubElement(sdf, "world", name=WORLD_NAME)
    physics = ET.SubElement(world, "physics", name="replay", type="ignored")
    _element(physics, "max_step_size", "0.01")
    _element(physics, "real_time_factor", "1")
    for library, system in (("physics", "Physics"), ("user-commands", "UserCommands"),
                            ("scene-broadcaster", "SceneBroadcaster")):
        ET.SubElement(world, "plugin", filename=f"gz-sim-{library}-system", name=f"gz::sim::systems::{system}")

    geographic = ET.SubElement(world, "spherical_coordinates")
    for tag, value in (("surface_model", "EARTH_WGS84"), ("world_frame_orientation", "ENU"),
                       ("latitude_deg", str(origin.latitude_deg)), ("longitude_deg", str(origin.longitude_deg)),
                       ("elevation", str(origin.ellipsoid_height_m)), ("heading_deg", "0")):
        _element(geographic, tag, value)
    scene = ET.SubElement(world, "scene")
    _element(scene, "grid", "false")
    _element(scene, "ambient", "0.68 0.72 0.76 1")
    _element(scene, "background", "0.62 0.79 0.92 1")
    light = ET.SubElement(world, "light", type="directional", name="sun")
    _element(light, "direction", "-0.4 -0.5 -0.8")
    _element(light, "diffuse", "0.82 0.82 0.82 1")
    _element(light, "cast_shadows", "true")

    terrain = _model(world, "terrain", (0, 0, 0, 0, 0, 0))
    _geometry(terrain, "surface", "mesh", {"uri": "terrain.obj"}, "0.48 0.56 0.33 1", collision=True)
    _map_layers(world, directory, replay)
    for i, box in enumerate(replay["obstacles"], 1):
        n0, e0, d0 = box["minimum_ned"]
        n1, e1, d1 = box["maximum_ned"]
        pose = ((e0 + e1) / 2, (n0 + n1) / 2, -(d0 + d1) / 2, 0, 0, 0)
        link = _model(world, f"training_obstacle_{i:02}", pose)
        _geometry(link, "box", "box", {"size": _numbers((e1 - e0, n1 - n0, d1 - d0))},
                  "0.68 0.35 0.18 1", collision=True)
        _geometry(link, "roof_band", "box", {"size": _numbers((e1-e0+.02, n1-n0+.02, 1.2))},
                  "1 0.76 0.28 1", pose=(0, 0, (d1-d0)/2-.61, 0, 0, 0))

    for i, pad in enumerate(replay.get("pads", []), 1):
        link = _model(world, f"vtol_pad_{i}", (pad["east_m"], pad["north_m"], pad["height_m"] - .005, 0, 0, 0))
        _geometry(link, "pad", "cylinder", {"radius": str(pad["radius_m"]), "length": "0.04"},
                  "0.80 0.85 0.82 1")
        _geometry(link, "center", "cylinder", {"radius": "1.5", "length": "0.08"}, "0.15 0.43 0.39 1")
        for mark, x, size in (("left", -.55, ".18 1.7 .02"), ("right", .55, ".18 1.7 .02"),
                              ("cross", 0, "1.1 .18 .02")):
            _geometry(link, mark, "box", {"size": size}, "1 1 1 1", pose=(x, 0, .05, 0, 0, 0))

    _aircraft(world, replay)
    if first_frame is not None:
        _propeller(world, replay, first_frame)
    _gui(world, bounds)
    path = directory / "world.sdf"
    ET.indent(sdf)
    ET.ElementTree(sdf).write(path, encoding="utf-8", xml_declaration=True)
    return path
