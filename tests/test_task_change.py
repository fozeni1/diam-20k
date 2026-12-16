import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from diam20k.flight_control import revise
from diam20k.task_change import Maneuver
from diam20k.instruments import readings
from diam20k.map_flight import DEMO_ORIGIN, TEST_BODY
from diam20k.scenarios import level_state


class TaskChangeTests(unittest.TestCase):
    def test_smooth_displacement(self):
        order = Maneuver(82, 40, 15, 10)
        for t in (0, 82, 122, 200):
            self.assertEqual(order.derivatives(t), (0., 0.))
        for t in (83, 91, 102, 116):
            dt = .001
            def offset(time):
                u = (time - 82) / 40
                return 64*u**3*(1-u)**3
            velocity, accel = order.derivatives(t)
            self.assertAlmostEqual(velocity, (offset(t+dt)-offset(t-dt))/(2*dt))
            self.assertAlmostEqual(accel, (offset(t+dt)-2*offset(t)+offset(t-dt))/dt**2)
        self.assertAlmostEqual(offset(102), 1.)

    def test_reject_overlaps_and_invalid_parameters(self):
        for args in [(50, 20, 1, 0), (200, 30, 0, 5), (90, 0, 0, 4),
                     (90, 20, 0, 0), (90, 20, float("nan"), 1), (90, 30, -85, 10)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                Maneuver(*args).validate(75, 218)

    def test_preserve_source_if_past_changes(self):
        with TemporaryDirectory() as temp:
            source = Path(temp) / "wind"
            source.mkdir()
            data = dict(maneuvers=[], wind=True, frames=[[0]], telemetry=[{"agl_m": 1}])
            path = source / "flight.json"
            path.write_text(json.dumps(data))
            def calculate(run, wind, changes):
                run.mkdir()
                (run / "flight.json").write_text(json.dumps(dict(data, telemetry=[{"agl_m": 2}])))
            with patch("diam20k.flight_control.calculate", calculate), self.assertRaises(ValueError):
                revise(source, Maneuver(82, 40, 15, 10))
            self.assertEqual(json.loads(path.read_text()), data)
            self.assertEqual(list(Path(temp).iterdir()), [source])

    def test_air_temperature_and_pressure_decrease(self):
        def sample(h):
            return readings(level_state(h), [0,0,0], TEST_BODY, DEMO_ORIGIN, (0,0,0))
        self.assertAlmostEqual(sample(100)["air_temperature_c"], 14.35)
        self.assertLess(sample(100)["baro_pa"], sample(0)["baro_pa"])

    def test_interactive_change_preserves_history_and_returns_to_course(self):
        from diam20k.flight_control import calculate
        with TemporaryDirectory() as temp:
            wind = Path(temp) / "wind"
            calculate(wind, True)
            change = Maneuver(82.05, 40, 15, 10)
            updated = revise(wind, change)
            original = json.loads((wind / "flight.json").read_text())
            revised = json.loads((updated / "flight.json").read_text())
            self.assertEqual(revised["status"], "Посадка завершена")
            for key in ("frames", "telemetry"):
                self.assertEqual(original[key][:1642], revised[key][:1642])
            for index, east, up in ((2041, 15, 10), (2441, 0, 0)):
                before = original["frames"][index]
                after = revised["frames"][index]
                self.assertAlmostEqual(after[1]-before[1], east, places=4)
                self.assertAlmostEqual(after[3]-before[3], up, places=4)
            self.assertNotEqual(original["telemetry"][-1]["fuel_used_l"],
                                revised["telemetry"][-1]["fuel_used_l"])
            self.assertFalse(revised["telemetry"][1400]["gnss_available"])
            self.assertTrue(revised["telemetry"][1600]["gnss_available"])

    def test_separate_height_and_side_changes_in_same_flight(self):
        from diam20k.flight_control import calculate
        from diam20k.gazebo_cockpit import cockpit_world
        from xml.etree import ElementTree as ET

        with TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder / "wind"
            calculate(source, True)
            height = revise(source, Maneuver(30.45, 40, 0, 20))
            side = revise(height, Maneuver(86.45, 40, 10, 0))
            base = json.loads((source / "flight.json").read_text())
            changed = json.loads((side / "flight.json").read_text())
            self.assertEqual(changed["status"], "Посадка завершена")
            for t, east, up in [(50.45, 0, 20), (70.45, 0, 0), (106.45, 10, 0), (126.45, 0, 0)]:
                idx = round(t * 20)
                original = base["frames"][idx]
                updated = changed["frames"][idx]
                self.assertAlmostEqual(updated[1] - original[1], east, places=4)
                self.assertAlmostEqual(updated[3] - original[3], up, places=4)

            calculate(folder / "calm", False)
            scene = ET.parse(cockpit_world(folder, folder))
            for mode in ("wind", "calm"):
                model = scene.find(f"world/model[@name='diam20k_reference_{mode}']")
                self.assertIsNone(model.find("link/collision"))
                self.assertEqual(model.findtext("link/gravity"), "false")
                self.assertLess(float(model.findtext("pose").split()[2]), -100)
                mesh = folder / model.findtext("link/visual/geometry/mesh/uri")
                self.assertIn("vn ", mesh.read_text())
            self.assertNotEqual((folder / "diam20k_reference_wind.obj").read_bytes(),
                                (folder / "diam20k_reference_calm.obj").read_bytes())
