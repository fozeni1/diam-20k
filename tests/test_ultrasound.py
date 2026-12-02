import unittest

import numpy as np

from diam20k.instruments import downward_range, ultrasonic_range
from diam20k.obstacle_map import Box, ObstacleMap
from diam20k.relief import TerrainGrid


class UltrasonicRangeTests(unittest.TestCase):
    def setUp(self):
        self.bounds = Box((-20., -20., -100.), (20., 20., 0.))
        self.level = np.eye(3)

    def test_dead_zone_maximum_and_legacy_range(self):
        world = ObstacleMap(self.bounds, ())
        for height, expected in ((.01, None), (.02, .02), (5., 5.), (5.01, None)):
            with self.subTest(height=height):
                position = np.array([0., 0., -height])
                self.assertEqual(ultrasonic_range(world, position, self.level), expected)
        self.assertEqual(downward_range(world, np.array([0., 0., -20.]), self.level), 20.)

    def test_first_echo_and_mount_position(self):
        roof = Box((-2., -2., -3.), (2., 2., 0.))
        world = ObstacleMap(self.bounds, (roof,))
        position = np.array([0., 0., -3.5])
        self.assertAlmostEqual(ultrasonic_range(world, position, self.level, mounting_down_m=.4), .1)
        self.assertIsNone(ultrasonic_range(world, position, self.level, mounting_down_m=.49))

    def test_terrain_and_tilted_ray(self):
        ground = TerrainGrid(-30., -30., 60., [[2., 2.], [2., 2.]])
        world = ObstacleMap(self.bounds, ())
        attitude = np.array([[.8, 0., .6], [0., 1., 0.], [-.6, 0., .8]])
        position = np.array([0., 0., -6.])
        self.assertAlmostEqual(ultrasonic_range(world, position, attitude, ground), 5.)
        self.assertAlmostEqual(
            ultrasonic_range(world, position, attitude, ground, mounting_down_m=.5), 4.5)
