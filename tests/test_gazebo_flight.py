import json
from math import sqrt
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np

from diam20k.gazebo_flight import (interpolate_pose, load_terrain, play, pose_row, prepare, propeller_angles,
                                   send_pose)
from diam20k.gazebo_world import PROPELLER_SPIN_REV_S, propeller_pose
from diam20k.obstacle_map import DEMO_MAP
from diam20k.relief import checked_surface


DRIVE_PROFILE = Path(__file__).resolve().parents[1] / "configs" / "lab-drive.json"


class GazeboFlightTests(unittest.TestCase):
    def test_ned_coordinates_and_heading_convert_to_enu(self):
        row = pose_row({"time": 1.5, "ned": [125, -36, -42], "attitude": np.eye(3)})
        np.testing.assert_allclose(row, [1.5, -36, 125, 42, 0, 0, sqrt(.5), sqrt(.5)])

    def test_city_world_and_recording_share_geometry(self):
        origin, grid, _, _ = load_terrain()
        self.assertAlmostEqual(checked_surface(grid, DEMO_MAP.bounds).height(0, 0), 0)
        with TemporaryDirectory() as parent:
            folder = Path(parent) / "run"
            result = prepare(folder, drive_profile=DRIVE_PROFILE, fuel_l=0)
            self.assertIn("топлива", result)
            world = ET.parse(folder / "world.sdf").getroot().find("world")
            self.assertEqual(world.findtext("gui/plugin[@filename='MinimalScene']/engine"), "ogre2")
            for link in world.findall("model/link"):
                names = [entry.attrib["name"] for entry in link if "name" in entry.attrib]
                self.assertEqual(len(names), len(set(names)))
            self.assertEqual(world.findtext("spherical_coordinates/world_frame_orientation"), "ENU")
            self.assertEqual(float(world.findtext("spherical_coordinates/latitude_deg")), origin.latitude_deg)
            aircraft = world.find("model[@name='diam20k_aircraft']")
            self.assertEqual(aircraft.findtext("static"), "false")
            self.assertEqual(aircraft.findtext("link/gravity"), "false")
            self.assertIsNone(aircraft.find("link/collision"))
            # Маршевый двигатель стоит за хвостом. Винт — отдельная модель позади него.
            self.assertIsNotNone(aircraft.find("link/visual[@name='engine_visual']"))
            propeller = world.find("model[@name='diam20k_propeller']")
            self.assertEqual(propeller.findtext("static"), "false")
            self.assertEqual(propeller.findtext("link/gravity"), "false")
            recording = json.loads((folder / "flight.json").read_text())
            frames = recording["frames"]
            self.assertEqual(len(recording["propeller"]["angle_rad"]), len(frames))
            expected = propeller_pose(frames[0], recording["propeller"]["offset_m"], 0.)
            np.testing.assert_allclose(list(map(float, propeller.findtext("pose").split()))[:3],
                                       expected[1:4])
            self.assertAlmostEqual(np.hypot(*np.subtract(expected[1:3], frames[0][1:3])), 1.15)
            frames = json.loads((folder / "flight.json").read_text())["frames"]
            np.testing.assert_allclose(list(map(float, aircraft.findtext("pose").split()))[:3], frames[0][1:4])

            obstacle = world.find("model[@name='training_obstacle_01']")
            _, _, down_min = DEMO_MAP.obstacles[0].minimum_ned
            z = float(obstacle.findtext("pose").split()[2])
            height = float(obstacle.findtext("link/collision/geometry/box/size").split()[2])
            self.assertAlmostEqual(z + height / 2, -down_min)
            self.assertLessEqual(z - height / 2, min(map(min, grid["heights"])) + 1e-10)

            mesh = (folder / "terrain.obj").read_text().splitlines()
            width = len(grid["heights"][0])
            self.assertEqual(f"f 1//1 2//1 {width + 1}//1", next(row for row in mesh if row.startswith("f ")))
            for kind in ("road", "waterway"):
                map_model = world.find(f"model[@name='map_{kind}']")
                uri = map_model.findtext("link/visual/geometry/mesh/uri")
                self.assertTrue((folder / uri).exists())
                self.assertIsNone(map_model.find("link/collision"))
            self.assertTrue((folder / "flight.html").exists())

    def test_pose_service_failure_surfaces_error(self):
        with patch("diam20k.gazebo_flight.subprocess.run", return_value=subprocess.CompletedProcess(
                [], 0, "data: false\n", "")):
            with self.assertRaisesRegex(RuntimeError, "Gazebo не принял положение"):
                send_pose("gz", [0, 0, 0, 20, 0, 0, 0, 1])

    def test_interpolation_uses_short_arc_when_quaternion_sign_flips(self):
        frames = np.array([[0, 0, 0, 20, 0, 0, 0, 1], [1, 0, 20, 20, 0, 0, -1, 0]], dtype=float)
        frames[1, 6:] = [-sqrt(.5), -sqrt(.5)]
        np.testing.assert_allclose(interpolate_pose(frames, frames[:, 0], .5),
                                   [.5, 0, 10, 20, 0, 0, np.sin(np.pi / 8), np.cos(np.pi / 8)])

    def test_playback_sends_start_and_end_when_transport_is_slow(self):
        frames = [[t, 0, t, 20, 0, 0, 0, 1] for t in (0, .05, .1, 1)]
        with TemporaryDirectory() as parent:
            (Path(parent) / "flight.json").write_text(json.dumps({"frames": frames}))
            with patch("diam20k.gazebo_flight.shutil.which", return_value="gz"), \
                 patch("diam20k.gazebo_flight.open_pose_sender", return_value=None), \
                 patch("diam20k.gazebo_flight.send_pose") as send, \
                 patch("diam20k.gazebo_flight.time.monotonic", side_effect=[0, 1.5, 1.5]):
                play(parent)
            self.assertEqual([call.args[1] for call in send.call_args_list], [frames[0], frames[-1]])

    def test_propeller_turns_only_while_engine_runs(self):
        samples = [{"time": t, "fuel_rate_l_h": rate}
                   for t, rate in ((0, 0.), (.5, 0.), (1, .2), (1.5, .2), (2, .2), (2.5, 0.), (3, None))]
        angles = propeller_angles(samples)
        turn = 2 * np.pi * PROPELLER_SPIN_REV_S * .5
        np.testing.assert_allclose(angles, [0, 0, 0, turn, 2 * turn, 2 * turn, 2 * turn])

    def test_propeller_follows_tail_and_spins_about_body_axis(self):
        # Нос на север в ENU: поворот корпуса на 90° вокруг вертикали.
        frame = [1., 10, 20, 30, 0, 0, sqrt(.5), sqrt(.5)]
        still = propeller_pose(frame, (-1.15, 0, 0), 0.)
        np.testing.assert_allclose(still, [1, 10, 18.85, 30, 0, 0, sqrt(.5), sqrt(.5)], atol=1e-12)
        half_turn = propeller_pose(frame, (-1.15, 0, 0), np.pi)
        np.testing.assert_allclose(half_turn[:4], still[:4], atol=1e-12)
        # Пол-оборота вокруг продольной оси, которая сейчас смотрит на север (ось y ENU).
        np.testing.assert_allclose(half_turn[4:], [sqrt(.5), sqrt(.5), 0, 0], atol=1e-12)

    def test_playback_moves_propeller_with_aircraft(self):
        frames = [[t, 0, t, 20, 0, 0, 0, 1] for t in (0, 1)]
        propeller = {"offset_m": [-1.15, 0, 0], "angle_rad": [0, np.pi]}
        with TemporaryDirectory() as parent:
            (Path(parent) / "flight.json").write_text(json.dumps({"frames": frames, "propeller": propeller}))
            with patch("diam20k.gazebo_flight.shutil.which", return_value="gz"), \
                 patch("diam20k.gazebo_flight.open_pose_sender", return_value=None), \
                 patch("diam20k.gazebo_flight.send_pose") as send, \
                 patch("diam20k.gazebo_flight.time.monotonic", side_effect=[0, 1.5, 1.5]):
                play(parent)
        calls = [(call.kwargs.get("model"), call.args[1]) for call in send.call_args_list]
        self.assertEqual([model for model, _ in calls], [None, "diam20k_propeller"] * 2)
        np.testing.assert_allclose(calls[1][1], [0, -1.15, 0, 20, 0, 0, 0, 1], atol=1e-12)
        np.testing.assert_allclose(calls[3][1], [1, -1.15, 1, 20, 1, 0, 0, 0], atol=1e-12)

    def test_playback_can_start_at_landing_and_finishes_at_touchdown(self):
        frames = [[t, 0, t, 20 - t, 0, 0, 0, 1] for t in (0, 1, 2, 3)]
        phases = [{"name": "takeoff", "time_s": 0}, {"name": "landing", "time_s": 2},
                  {"name": "landed", "time_s": 3}]
        with TemporaryDirectory() as parent:
            (Path(parent) / "flight.json").write_text(json.dumps({"frames": frames, "phases": phases}))
            with patch("diam20k.gazebo_flight.shutil.which", return_value="gz"), \
                 patch("diam20k.gazebo_flight.open_pose_sender", return_value=None), \
                 patch("diam20k.gazebo_flight.send_pose") as send, \
                 patch("diam20k.gazebo_flight.time.monotonic", side_effect=[0, 1.5, 1.5]):
                play(parent, phase="landing")
        self.assertEqual([call.args[1] for call in send.call_args_list],
                         [[0, *frames[2][1:]], [1, *frames[3][1:]]])

    def test_vtol_report_accepts_ground_contact_at_start_with_empty_battery(self):
        with TemporaryDirectory() as parent:
            folder = Path(parent) / "run"
            status = prepare(folder, drive_profile=DRIVE_PROFILE, battery_wh=0, full_cycle=True)
            self.assertIn("разрядилась бортовая батарея", status)
            data = json.loads((folder / "flight.json").read_text())
            self.assertEqual(data["phases"], [{"name": "takeoff", "time_s": 0}])
            self.assertEqual(len(data["frames"]), 1)
            self.assertEqual(data["telemetry"][0]["landing_reserve_l"], .05)
            self.assertEqual(data["telemetry"][0]["fuel_remaining_l"], 1.)
            self.assertEqual(data["telemetry"][0]["battery_wh"], 0.)
            world = ET.parse(folder / "world.sdf").getroot().find("world")
            self.assertIsNotNone(world.find("model[@name='vtol_pad_1']"))
            self.assertIsNotNone(world.find("model[@name='vtol_pad_2']"))

    def test_vtol_protects_landing_reserve_before_approach(self):
        fuel = .00001
        with TemporaryDirectory() as parent:
            folder = Path(parent) / "run"
            status = prepare(folder, drive_profile=DRIVE_PROFILE, fuel_l=fuel, full_cycle=True)
            self.assertIn("достигнут посадочный резерв", status)
            row = json.loads((folder / "flight.json").read_text())["telemetry"][-1]
            self.assertAlmostEqual(row["landing_reserve_l"], fuel * .05)
            self.assertGreaterEqual(row["fuel_remaining_l"], row["landing_reserve_l"])
            self.assertIsNone(row["approach_fuel_used_l"])
