import argparse
import csv
import math
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "KSP"
SOURCE = "KSP / kRPC 0.8.0"
HEADER = (
    "Источник", "Корабль", "Тело", "Состояние", "UT, с", "MET, с",
    "Ступень", "Масса, кг", "Регулятор тяги, %", "Тяга, Н",
    "Высота над уровнем моря, м", "Высота над поверхностью, м",
    "Скорость относительно поверхности, м/с", "Вертикальная скорость, м/с",
    "Горизонтальная скорость, м/с", "Орбитальная скорость, м/с",
    "Апоцентр над уровнем моря, м", "Перицентр над уровнем моря, м",
)


def snapshot_function(space_center):
    def snapshot():
        vessel = space_center.active_vessel
        orbit = vessel.orbit
        body = orbit.body
        flight = vessel.flight(body.reference_frame)
        control = vessel.control
        return (
            (vessel, vessel.name, body.name, vessel.situation, space_center.ut, vessel.met),
            (control.current_stage, vessel.mass, control.throttle, vessel.thrust),
            (flight.mean_altitude, flight.surface_altitude, flight.speed,
             flight.vertical_speed, flight.horizontal_speed),
            (orbit.speed, orbit.apoapsis_altitude, orbit.periapsis_altitude),
        )

    return snapshot


@dataclass(frozen=True)
class Sample:
    vessel: object
    name: str
    body: str
    situation: str
    ut: float
    met: float
    stage: int
    mass: float
    throttle: float
    thrust: float
    altitude: float
    clearance: float
    speed: float
    vertical: float
    horizontal: float
    orbital: float
    apoapsis: float
    periapsis: float

    @classmethod
    def from_snapshot(cls, data):
        context, engines, surface, orbit = data
        vessel, name, body, situation, ut, met = context
        if not math.isfinite(ut) or not math.isfinite(met):
            raise ValueError("KSP вернула некорректное игровое время.")
        return cls(vessel, name, body, situation.name, ut, met, *engines, *surface, *orbit)

    def row(self):
        values = (
            SOURCE, self.name, self.body, self.situation, self.ut, self.met,
            self.stage, self.mass, self.throttle * 100, self.thrust,
            self.altitude, self.clearance, self.speed, self.vertical,
            self.horizontal, self.orbital, self.apoapsis, self.periapsis,
        )
        return [csv_value(value) for value in values]

    def describe(self):
        return (f"{self.name} · {self.body} · MET {self.met:.2f} с · "
                f"ступень {self.stage} · {self.mass:.1f} кг · "
                f"высота {self.altitude:.1f} м · скорость относительно поверхности {self.speed:.1f} м/с")


def csv_value(value):
    if isinstance(value, float):
        return str(value).replace(".", ",") if math.isfinite(value) else ""
    return value


def record(samples, directory):
    first = next(samples)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"Полёт_{datetime.now():%Y-%m-%d_%H-%M-%S_%f}.csv"
    with path.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(HEADER)
        writer.writerow(first.row())
        file.flush()
        print(f"Запись в {path}\nДля остановки нажми Ctrl+C.", flush=True)
        print(first.describe())
        previous = first
        for sample in samples:
            if sample.vessel != first.vessel:
                print("Активный корабль сменился. Для нового корабля запусти запись заново.")
                break
            if sample.ut < previous.ut or sample.met < previous.met:
                print("Игровое время вернулось назад. Запусти новую запись.")
                break
            if sample.ut == previous.ut:
                continue
            writer.writerow(sample.row())
            file.flush()
            if sample.stage != previous.stage:
                print(f"Смена ступени. До переключения — {previous.describe()}")
                print(f"После переключения — {sample.describe()}")
            elif sample.body != previous.body or sample.situation != previous.situation:
                print(sample.describe())
            previous = sample
    return path


def measurements(connection):
    space = connection.space_center
    if space.active_vessel is None:
        raise RuntimeError("Выведи корабль на стартовую площадку в KSP.")
    snapshot = connection.compile(snapshot_function(space))
    while True:
        yield Sample.from_snapshot(connection.run(snapshot))
        time.sleep(0.1)


def main():
    parser = argparse.ArgumentParser(description="Запись измерений активного корабля в KSP 1.12.5 через kRPC 0.8.0.")
    parser.add_argument("--check", action="store_true", help="прочитать один кадр без записи CSV")
    args = parser.parse_args()
    try:
        import krpc
    except ImportError as error:
        print(f"Проверь установку kRPC в выбранном Python ({error}). См. README.md.", file=sys.stderr)
        return 1
    if krpc.__version__ != "0.8.0":
        print("Для этой программы нужен клиент krpc==0.8.0. См. README.md.", file=sys.stderr)
        return 1
    try:
        with krpc.connect(name="VARKT telemetry", address="127.0.0.1", port=50000,
                          timeout=4, handshake_timeout=30) as connection:
            samples = measurements(connection)
            if args.check:
                print(next(samples).describe())
            else:
                record(samples, OUTPUT)
    except KeyboardInterrupt:
        print("\nОстановлено.")
    except krpc.ConnectionError as error:
        print("Нет связи с KSP. Проверь сервер kRPC 0.8.0 в игре "
              "(TCP/IP, 127.0.0.1, порт 50000).", file=sys.stderr)
        print(error, file=sys.stderr)
        return 1
    except (OSError, RuntimeError, ValueError, AttributeError, TypeError) as error:
        print(f"Ошибка получения или сохранения показаний. {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
