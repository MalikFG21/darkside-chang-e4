import unittest
from math import log

from model import ascent, chapter_stages, craft_stages, landing, read_tanks, transfer


class ModelTests(unittest.TestCase):
    def test_chapter_matches_table_4(self):
        first, second = ascent(chapter_stages())
        self.assertAlmostEqual(first.time[-1], 69, delta=0.1)
        self.assertAlmostEqual(first.height[-1], 13_700, delta=50)
        self.assertAlmostEqual(first.speed[-1], 500, delta=0.5)
        self.assertAlmostEqual(second.time[-1], 241, delta=0.2)
        self.assertAlmostEqual(second.height[-1], 69_700, delta=50)
        self.assertAlmostEqual(second.speed[-1], 3135, delta=0.5)
        self.assertEqual(second.mass[0], first.mass[-1])
        self.assertEqual(second.speed[0], first.speed[-1])

    def test_control_from_revised_chapter(self):
        first, second = ascent(chapter_stages(separate=True))
        self.assertAlmostEqual(first.mass[-1], 41_606)
        self.assertEqual(second.mass[0], 25_606)
        self.assertEqual(first.speed[-1], second.speed[0])
        self.assertAlmostEqual(second.time[-1] - second.time[0], 72.4, delta=0.05)
        self.assertAlmostEqual(second.height[-1], 58_400, delta=50)
        self.assertAlmostEqual(second.speed[-1], 1843, delta=0.5)

    def test_parallel_tanks_and_separation(self):
        tanks = read_tanks()
        self.assertEqual(tanks, {8: 16_000, 6: 21_000, 4: 6700, 0: 1280})
        first, second = ascent(craft_stages(tanks))
        self.assertAlmostEqual(first.mass[-1], 63_746 - 2 * 16_000)
        self.assertAlmostEqual(second.mass[0], 41_606 - 16_000)
        self.assertAlmostEqual(second.mass[-1], 13_991 + 6615)
        self.assertEqual(first.time[-1], second.time[0])
        self.assertAlmostEqual(second.time[-1], 130.902, delta=0.001)
        self.assertAlmostEqual(second.height[-1], 54_789, delta=1)
        self.assertAlmostEqual(second.speed[-1], 1547.35, delta=0.01)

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
        self.assertAlmostEqual(result.distance, 11_500, delta=50)
        self.assertAlmostEqual(time, 38.4, delta=0.05)
        self.assertAlmostEqual(3949 - mass, 681, delta=0.5)
        self.assertAlmostEqual(mass, 3268, delta=0.5)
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
        for stages in (chapter_stages(), chapter_stages(separate=True), craft_stages(read_tanks())):
            normal = ascent(stages)
            strict = ascent(stages, rtol=1e-11)
            for a, b in zip(normal, strict):
                self.assertLess(max(abs(a.speed - b.speed)), 0.001)
                self.assertLess(max(abs(a.height - b.height)), 0.001)
        start = transfer(6700).surface_speed
        self.assertAlmostEqual(landing(start, 1280).distance,
                               landing(start, 1280, rtol=1e-11).distance, delta=0.01)


if __name__ == "__main__":
    unittest.main()
