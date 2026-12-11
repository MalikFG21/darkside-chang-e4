import unittest
from math import hypot, sqrt

import numpy as np

import model
from insertion import circularize, propagate, reconstruct
from comparison import compare, load_flight, difference


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tanks = model.read_tanks()
        cls.profiles = {
            "Глава": model.ascent(model.chapter_stages()),
            "Баки": model.ascent(model.craft_stages(cls.tanks)),
        }
        cls.end = cls.profiles["Баки"][-1]
        cls.orbit = circularize(cls.end, cls.tanks[4])
        cls.points, cls.hud = load_flight()

    def test_continuity_and_orbit(self):
        flight = self.orbit
        self.assertAlmostEqual(flight.time[0], self.end.time[-1])
        self.assertAlmostEqual(flight.height[0], self.end.height[-1])
        self.assertAlmostEqual(flight.speed[0], self.end.speed[-1])
        self.assertEqual(flight.mass[0], model.UPPER_MASS)
        self.assertAlmostEqual(flight.radial[-1], 0, delta=0.001)
        radius = model.KERBIN_RADIUS + flight.height[-1]
        self.assertAlmostEqual(flight.speed[-1], sqrt(model.KERBIN_MU / radius), delta=0.001)
        self.assertGreater(flight.height[-1], model.ATMOSPHERE_TOP)
        self.assertGreater(flight.mass[-1], model.UPPER_MASS - self.tanks[4])
        self.assertTrue(np.all(np.diff(flight.mass) < 0))
        used = model.delta_v(model.CHEETAH_ISP, model.UPPER_MASS, flight.mass[0] - flight.mass[-1])
        remaining = self.tanks[4] - (flight.mass[0] - flight.mass[-1])
        after = model.transfer(remaining, flight.height[-1], flight.mass[-1])
        self.assertAlmostEqual(used + after.available, model.transfer(self.tanks[4]).available, places=6)

    def test_shortage(self):
        with self.assertRaises(ValueError):
            circularize(self.end, 150)

    def test_unpowered_orbit(self):
        state = (100_000, 30, 2180, 10000)
        flight = propagate(state, 0, 80, 0, 0, 0)
        radius = model.KERBIN_RADIUS + flight.height
        np.testing.assert_allclose(flight.tangential * radius, 700_000 * 2180, rtol=1e-9)
        np.testing.assert_allclose(flight.speed**2 / 2 - model.KERBIN_MU / radius,
                                   hypot(30, 2180)**2 / 2 - model.KERBIN_MU / 700_000, rtol=1e-9)
        self.assertEqual(flight.mass[-1], 10000)

    def test_reconstruction_budget(self):
        flight = reconstruct(self.points, self.hud, self.tanks[4])
        self.assertAlmostEqual(flight.speed[0], 1222.3)
        self.assertEqual(flight.time[0], 169)
        self.assertEqual(flight.time[-1], 306)
        self.assertTrue(np.all(np.diff(flight.time) > 0))
        used = model.delta_v(model.CHEETAH_ISP, flight.mass[0], flight.mass[0] - flight.mass[-1])
        self.assertAlmostEqual(used, 2266 - 1078, places=5)
        self.assertAlmostEqual(flight.mass[-1], flight.mass[-7], places=5)
        self.assertGreater(flight.apses()[0], model.ATMOSPHERE_TOP)

    def test_modes_missing_data_and_time_limits(self):
        records = compare(self.points, self.profiles)
        self.assertEqual(len(records), 86 * 2)
        for row in records:
            point = row.point
            if point["body"] == "Mun" or point["met_s"] > self.profiles[row.scenario][-1].time[-1]:
                self.assertIsNone(row.height_model)
                self.assertIsNone(row.speed_model)
            if point["speed_mode"] == "Орбита":
                self.assertIsNone(row.speed_model)
            if point["altitude_asl_m"] is None:
                self.assertIsNone(row.height_observed)
        self.assertEqual(records[0].height_observed, 0)
        self.assertEqual(difference(7, 0), (7, None))
        self.assertEqual(difference(10, 8), (2, 25))
        self.assertEqual(difference(10, None), (None, None))
        self.assertEqual(sum(r.point["met_s"] == 100 for r in records), 4)
        self.assertEqual(sum(r.point["met_s"] == 107 and r.speed_model is not None for r in records), 2)
