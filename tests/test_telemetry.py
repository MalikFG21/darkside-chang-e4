import csv
import io
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from flight_log import report
from telemetry import HEADER, Sample, measurements, record, snapshot_function


class TelemetryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name) / "KSP"
        quiet = patch("sys.stdout", new=io.StringIO())
        quiet.start()
        self.addCleanup(quiet.stop)
        self.vessel = SimpleNamespace(
            name="Тест; 1", situation=SimpleNamespace(name="flying"), met=1.5,
            mass=1000.25, thrust=2500.0, control=SimpleNamespace(current_stage=7, throttle=0.75),
            orbit=SimpleNamespace(
                speed=230.5, apoapsis_altitude=float("nan"), periapsis_altitude=-300.0,
                body=SimpleNamespace(name="Kerbin", reference_frame="kerbin_frame"),
            ),
            flight=Mock(return_value=SimpleNamespace(
                mean_altitude=20.0, surface_altitude=8.5, speed=5.0,
                vertical_speed=-3.0, horizontal_speed=4.0,
            )),
        )
        self.space = SimpleNamespace(active_vessel=self.vessel, ut=100.25)
        self.snapshot = snapshot_function(self.space)
        self.first = Sample.from_snapshot(self.snapshot())

    @staticmethod
    def read(path):
        with path.open(encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file, delimiter=";"))

    def test_change_body_and_reference_frame(self):
        self.vessel.flight.assert_called_once_with("kerbin_frame")
        self.vessel.orbit.body = SimpleNamespace(name="Mun", reference_frame="mun_frame")
        self.space.ut += 5000
        self.vessel.met += 5000
        second = Sample.from_snapshot(self.snapshot())
        self.vessel.flight.assert_called_with("mun_frame")
        rows = self.read(record(iter([self.first, second]), self.output))
        self.assertEqual([row["Тело"] for row in rows], ["Kerbin", "Mun"])
        self.assertEqual(rows[1]["MET, с"], "5001,5")

    def test_pause_stage_change_and_csv_units(self):
        second = replace(self.first, ut=100.5, met=1.75, stage=6, mass=750.0)
        path = record(iter([self.first, self.first, second]), self.output)
        rows = self.read(path)
        self.assertEqual(list(rows[0]), list(HEADER))
        self.assertEqual([r["Ступень"] for r in rows], ["7", "6"])
        self.assertEqual([r["Масса, кг"] for r in rows], ["1000,25", "750,0"])
        self.assertEqual(rows[0]["Корабль"], "Тест; 1")
        self.assertEqual(rows[0]["Регулятор тяги, %"], "75,0")
        self.assertEqual(rows[0]["Вертикальная скорость, м/с"], "-3,0")
        self.assertEqual(rows[0]["Орбитальная скорость, м/с"], "230,5")
        self.assertEqual(rows[0]["Высота над поверхностью, м"], "8,5")
        self.assertEqual(rows[0]["Апоцентр над уровнем моря, м"], "")

    def test_revert_and_new_vessel_end_the_file(self):
        for change in (dict(ut=99), dict(ut=101, met=0), dict(ut=101, vessel=object())):
            with self.subTest(change=change):
                samples = iter([self.first, replace(self.first, **change)])
                path = record(samples, self.output)
                self.assertEqual(len(self.read(path)), 1)
        self.assertEqual(len(list(self.output.glob("*.csv"))), 3)

    def test_stop_preserves_last_sample(self):
        def interrupted():
            yield self.first
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            record(interrupted(), self.output)
        rows = self.read(next(self.output.glob("*.csv")))
        self.assertEqual(rows[0]["UT, с"], "100,25")

    def test_no_vessel_creates_no_file(self):
        self.space.active_vessel = None
        connection = SimpleNamespace(space_center=self.space)
        with self.assertRaisesRegex(RuntimeError, "площадку"):
            record(measurements(connection), self.output)
        self.assertFalse(self.output.exists())

    def test_log_brackets_changes_and_only_first_landing(self):
        samples = [self.first,
                   replace(self.first, ut=101, met=2, stage=6, mass=750.0),
                   replace(self.first, ut=110, met=11, body="Mun", stage=6, situation="sub_orbital"),
                   replace(self.first, ut=111, met=12, body="Mun", stage=6, situation="landed"),
                   replace(self.first, ut=112, met=13, body="Mun", stage=6, situation="landed")]
        text = report(record(iter(samples), self.output))
        self.assertIn("До переключения | Kerbin | 1,500 | 7 | 1000,250", text)
        self.assertIn("После переключения | Kerbin | 2,000 | 6 | 750,000", text)
        self.assertIn("Перед посадкой | Mun | 11,000", text)
        self.assertIn("Первый замер landed | Mun | 12,000", text)
        self.assertEqual(text.count("Первый замер landed"), 1)

    def test_log_requires_flight_and_chronological_samples(self):
        path = record(iter([replace(self.first, situation="landed")]), self.output)
        self.assertIn("нет перехода", report(path))
        with path.open("a", encoding="utf-8", newline="") as stream:
            csv.writer(stream, delimiter=";").writerow(self.first.row())
        with self.assertRaises(ValueError):
            report(path)
