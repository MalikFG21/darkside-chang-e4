import re
from collections import Counter
from dataclasses import dataclass
from math import cos, exp, log, pi, sin, sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import bisect


G = 6.674e-11
G0 = 9.81
KERBIN_MU = G * 5.29e22
KERBIN_RADIUS = 600_000
MUN_MU = G * 9.76e20
MUN_RADIUS = 200_000
MUN_ORBIT = 12_000_000
MUN_ORBIT_SPEED = 543
KERBIN_ALTITUDE = 70_000
MUN_ALTITUDE = 10_000
TURN_START = 2500
ATMOSPHERE_TOP = 70_000
SCALE_HEIGHT = 5600
AIR_DENSITY = 1.225
AREA = 15.2
DRAG = 0.2

START_MASS = 63_746
BURNOUT_MASS = 41_606
CONTROL_MASS = 25_606
ASSUMED_STACK_MASS = 41_606
UPPER_MASS = 13_991
PROBE_MASS = 3949
THUD_VAC = 120_000
THUD_SEA = 108_197
THUD_ISP = 305
CHEETAH_ISP = 355
CHEETAH_THRUST = 125_000
TERRIER_THRUST = 60_000
TERRIER_ISP = 345
EARLIER_BRAKE_HEIGHT = 9500
ROOT = Path(__file__).resolve().parents[1]
CRAFT = ROOT / "ksp" / "Chang'e 4  fin.craft"
BASE = "По таблице 4"
TANKS = "По бакам .craft"
CONTROL = "Со сбросом по главе"


def read_tanks() -> dict[int, float]:
    data = CRAFT.read_text(encoding="utf-8-sig")
    tanks = Counter()
    engines = Counter()
    for part in data.split("\nPART\n")[1:]:
        group = int(re.search(r"\n\tdstg = (\d+)", part)[1])
        if "crossfeedStatus = True" in part:
            raise ValueError("Для данной оценки нужна сборка с изолированными баками.")
        if "\n\t\tname = ModuleEngines\n" in part:
            name = re.search(r"\tpart = (.+)_\d+", part)[1]
            engines[group, name] += 1
        for resource in part.split("\n\tRESOURCE\n")[1:]:
            name = re.search(r"\t\tname = (.+)", resource)[1]
            if name in ("LiquidFuel", "Oxidizer") and "flowState = True" in resource:
                amount = float(re.search(r"\t\tamount = (.+)", resource)[1])
                tanks[group] += amount * 5

    expected = {(8, "radialLiquidEngine1-2"): 4, (6, "radialLiquidEngine1-2"): 4,
                (4, "LiquidEngineLV-T91"): 1, (0, "liquidEngine3.v2"): 1}
    if engines != expected or set(tanks) != {0, 4, 6, 8}:
        raise ValueError("Состав сборки изменился. Проверьте группировку баков и двигателей.")
    return dict(tanks)


@dataclass(frozen=True)
class Stage:
    mass: float
    propellant: float
    engines: int


def chapter_stages(separate=False) -> tuple[Stage, Stage]:
    second_mass = CONTROL_MASS if separate else BURNOUT_MASS
    return (Stage(START_MASS, START_MASS - BURNOUT_MASS, 8),
            Stage(second_mass, second_mass - UPPER_MASS, 4))


def craft_stages(tanks: dict[int, float]) -> tuple[Stage, Stage]:
    side = tanks[8]
    core = tanks[6]
    if not 0 < side < core or side > START_MASS - ASSUMED_STACK_MASS or core > ASSUMED_STACK_MASS - UPPER_MASS:
        raise ValueError("Запасы баков несовместимы с принятыми массами ступеней.")
    return (Stage(START_MASS, 2 * side, 8),
            Stage(ASSUMED_STACK_MASS - side, core - side, 4))


@dataclass
class Trace:
    time: np.ndarray
    height: np.ndarray
    speed: np.ndarray
    mass: np.ndarray


def ascent_angle(height: float) -> float:
    fraction = (KERBIN_ALTITUDE - height) / (KERBIN_ALTITUDE - TURN_START)
    return pi / 2 * min(1, max(0, fraction))


def ascent(stages: tuple[Stage, Stage], rtol=1e-9) -> list[Trace]:
    start = 0.0
    state = (0.0, 0.0, 0.0)
    traces = []
    for stage in stages:
        flow = stage.engines * THUD_VAC / (THUD_ISP * G0)
        duration = stage.propellant / flow

        def derivatives(t, values):
            height, speed, _ = values
            mass = stage.mass - flow * t
            gravity = KERBIN_MU / (KERBIN_RADIUS + height)**2
            pressure_ratio = exp(-height / SCALE_HEIGHT) if height < ATMOSPHERE_TOP else 0
            density = AIR_DENSITY * pressure_ratio
            thrust = stage.engines * (THUD_VAC - (THUD_VAC - THUD_SEA) * pressure_ratio)
            drag = 0.5 * DRAG * AREA * density * speed**2
            angle = ascent_angle(height)
            acceleration = (thrust - drag) / mass - gravity * sin(angle)
            return speed * sin(angle), acceleration, speed * cos(angle)

        times = np.append(np.arange(0, duration, 1.0), duration)
        sol = solve_ivp(derivatives, (0, duration), state, method="RK45",
                        t_eval=times, rtol=rtol, atol=1e-9, max_step=0.25)
        if not sol.success:
            raise RuntimeError(sol.message)
        height = np.minimum(sol.y[0], KERBIN_ALTITUDE)
        traces.append(Trace(start + times, height, sol.y[1], stage.mass - flow * times))
        start += duration
        state = (height[-1], sol.y[1, -1], sol.y[2, -1])
    return traces


@dataclass(frozen=True)
class Orbit:
    kerbin_speed: float
    departure: float
    duration: float
    approach: float
    capture: float
    mun_speed: float
    deorbit: float
    descent: float
    surface_speed: float
    available: float


def delta_v(isp: float, mass: float, fuel: float) -> float:
    if not 0 <= fuel < mass:
        raise ValueError("Масса смеси должна быть меньше полной массы аппарата.")
    return isp * G0 * log(mass / (mass - fuel))


def transfer(fuel: float, altitude: float = KERBIN_ALTITUDE, mass: float = UPPER_MASS) -> Orbit:
    r1 = KERBIN_RADIUS + altitude
    r2 = MUN_ORBIT
    axis = (r1 + r2) / 2
    circular = sqrt(KERBIN_MU / r1)
    departure = circular * (sqrt(r2 / axis) - 1)
    duration = pi * sqrt(axis**3 / KERBIN_MU)
    approach = abs(MUN_ORBIT_SPEED - sqrt(KERBIN_MU * (2 / r2 - 1 / axis)))
    radius = MUN_RADIUS + MUN_ALTITUDE
    mun_speed = sqrt(MUN_MU / radius)
    capture = sqrt(approach**2 + 2 * MUN_MU / radius) - mun_speed
    descent_axis = (radius + MUN_RADIUS) / 2
    deorbit = mun_speed - sqrt(MUN_MU * (2 / radius - 1 / descent_axis))
    descent = pi * sqrt(descent_axis**3 / MUN_MU)
    surface_speed = sqrt(MUN_MU * (2 / MUN_RADIUS - 1 / descent_axis))
    available = delta_v(CHEETAH_ISP, mass, fuel)
    return Orbit(circular, departure, duration, approach, capture, mun_speed,
                 deorbit, descent, surface_speed, available)


@dataclass
class Braking:
    trace: Trace
    distance: float
    chapter_trace: Trace | None
    speed_at_32: float


def landing(speed: float, fuel: float, rtol=1e-9) -> Braking:
    flow = TERRIER_THRUST / (TERRIER_ISP * G0)
    gravity = MUN_MU / MUN_RADIUS**2

    def derivatives(t, values):
        _, velocity = values
        return velocity, gravity - TERRIER_THRUST / (PROBE_MASS - flow * t)

    def stopped(t, values):
        return values[1]

    stopped.terminal = True
    sol = solve_ivp(derivatives, (0, fuel / flow), (0, speed), method="RK45",
                    events=stopped, dense_output=True, max_step=0.25, rtol=rtol, atol=1e-9)
    if not sol.success:
        raise RuntimeError(sol.message)
    if not sol.t_events[0].size:
        raise ValueError("Топливо зонда заканчивается до остановки.")

    stop = sol.t[-1]
    distance = sol.y[0, -1]
    def profile(end_time, height):
        times = np.append(np.arange(0, end_time, 0.25), end_time)
        travel, velocity = sol.sol(times)
        travel[-1] = height
        return Trace(times, height - travel, velocity, PROBE_MASS - flow * times)

    chapter_trace = None
    if distance >= EARLIER_BRAKE_HEIGHT:
        contact_time = bisect(lambda t: sol.sol(t)[0] - EARLIER_BRAKE_HEIGHT, 0, stop)
        chapter_trace = profile(contact_time, EARLIER_BRAKE_HEIGHT)

    return Braking(profile(stop, distance), distance, chapter_trace, float(sol.sol(min(32, stop))[1]))
