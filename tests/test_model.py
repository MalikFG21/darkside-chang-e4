import unittest
from math import log

from model import ascent, chapter_stages, craft_stages, landing, read_tanks, transfer


class ModelTests(unittest.TestCase):
    def test_chapter_matches_table_2(self):
        first, second = ascent(chapter_stages())
        self.assertAlmostEqual(first.time[-1], 69, delta=0.1)
        self.assertAlmostEqual(first.height[-1], 13_800, delta=10)
        self.assertAlmostEqual(first.speed[-1], 498, delta=1)
        self.assertAlmostEqual(second.time[-1], 241, delta=0.2)
        self.assertAlmostEqual(second.height[-1], 70_000, delta=0.01)
        self.assertAlmostEqual(second.speed[-1], 3058, delta=1)
        self.assertEqual(second.speed[0], first.speed[-1])

    def test_parallel_tanks_and_separation(self):
        tanks = read_tanks()
        self.assertEqual(tanks, {8: 16_000, 6: 21_000, 4: 6700, 0: 1280})
        first, second = ascent(craft_stages(tanks))
        self.assertAlmostEqual(first.mass[-1], 63_746 - 2 * 16_000)
        self.assertAlmostEqual(second.mass[0], 41_606 - 16_000)
        self.assertAlmostEqual(second.mass[-1], 13_991 + 6615)
        self.assertEqual(first.time[-1], second.time[0])
        self.assertAlmostEqual(second.time[-1], 130.902, delta=0.001)
        self.assertAlmostEqual(second.height[-1], 63_051, delta=1)
        self.assertAlmostEqual(second.speed[-1], 1479.47, delta=0.01)

    def test_transfer_from_ideal_orbit(self):
        orbit = transfer(read_tanks()[4])
        self.assertAlmostEqual(orbit.departure, 864, delta=1)
        self.assertAlmostEqual(orbit.duration / 3600, 7.4, delta=0.01)
        self.assertAlmostEqual(orbit.capture, 312, delta=1)
        self.assertAlmostEqual(orbit.available, 2270, delta=1)
        self.assertAlmostEqual(orbit.descent / 60, 19, delta=0.1)
        self.assertAlmostEqual((orbit.mun_speed - orbit.deorbit) * 210_000,
                               orbit.surface_speed * 200_000, delta=0.01)

    def test_landing_against_integrated_rocket_equation(self):
        start = transfer(6700).surface_speed
        result = landing(start, 1280)
        exhaust = 345 * 9.81
        gravity = 6.674e-11 * 9.76e20 / 200_000**2
        time = result.trace.time[-1]
        mass = 3949 - time * 60_000 / exhaust
        speed = start + gravity * time - exhaust * log(3949 / mass)
        self.assertAlmostEqual(speed, 0, delta=1e-5)
        self.assertGreater(result.distance, 10_000)
        contact = result.chapter_trace
        self.assertAlmostEqual(contact.time[-1], 22.79, delta=0.01)
        self.assertAlmostEqual(contact.speed[-1], 249.38, delta=0.02)
        self.assertAlmostEqual(contact.height[0], 9500)
        self.assertAlmostEqual(contact.height[-1], 0)
        self.assertGreater(contact.mass[-1], result.trace.mass[-1])
        self.assertAlmostEqual(result.speed_at_32, 104.85, delta=0.02)
        self.assertAlmostEqual(result.trace.height[-1], 0, delta=1e-5)
        self.assertRaises(ValueError, landing, start, 100)

    def test_tighter_tolerance(self):
        for stages in (chapter_stages(), craft_stages(read_tanks())):
            normal = ascent(stages)
            strict = ascent(stages, rtol=1e-11)
            for a, b in zip(normal, strict):
                self.assertAlmostEqual(a.speed[-1], b.speed[-1], delta=0.01)
                self.assertAlmostEqual(a.height[-1], b.height[-1], delta=0.01)
        start = transfer(6700).surface_speed
        self.assertAlmostEqual(landing(start, 1280).distance,
                               landing(start, 1280, rtol=1e-11).distance, delta=0.01)


if __name__ == "__main__":
    unittest.main()
