from dataclasses import dataclass
from math import cos, exp, hypot, radians, sin, sqrt

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

import model


EXHAUST = model.CHEETAH_ISP * model.G0


@dataclass
class Flight:
    time: np.ndarray
    height: np.ndarray
    radial: np.ndarray
    tangential: np.ndarray
    mass: np.ndarray
    pitch: np.ndarray
    thrust: np.ndarray

    @property
    def speed(self):
        return np.hypot(self.radial, self.tangential)

    def state(self):
        return self.height[-1], self.radial[-1], self.tangential[-1], self.mass[-1]

    def apses(self):
        h, vr, vt, _ = self.state()
        radius = model.KERBIN_RADIUS + h
        mu = model.KERBIN_MU
        energy = (vr**2 + vt**2) / 2 - mu / radius
        if energy >= 0:
            raise ValueError("Траектория открытая, конечного апоцентра нет.")
        axis = -mu / (2 * energy)
        eccentricity = hypot(radius * vt**2 / mu - 1, radius * vr * vt / mu)
        return (axis * (1 - eccentricity) - model.KERBIN_RADIUS,
                axis * (1 + eccentricity) - model.KERBIN_RADIUS)


def propagate(initial, start, duration, thrust, pitch_start, pitch_end):
    if duration <= 0 or not 0 <= thrust <= model.CHEETAH_THRUST:
        raise ValueError("Проверьте длительность участка и тягу LV-T91.")
    flow = thrust / EXHAUST
    if initial[3] <= flow * duration:
        raise ValueError("Недопустимый расход массы на участке.")

    def pitch(t):
        return pitch_start + (pitch_end - pitch_start) * t / duration

    def rates(t, state):
        altitude, vr, vt, mass = state
        radius = model.KERBIN_RADIUS + altitude
        angle = radians(pitch(t))
        density = 0.0
        if altitude < model.ATMOSPHERE_TOP:
            density = model.AIR_DENSITY * exp(-altitude / model.SCALE_HEIGHT)
        drag_factor = 0.5 * model.DRAG * model.AREA * density * hypot(vr, vt)
        radial = (thrust * sin(angle) - drag_factor * vr) / mass
        transverse = (thrust * cos(angle) - drag_factor * vt) / mass
        return (vr, radial + vt**2 / radius - model.KERBIN_MU / radius**2,
                transverse - vr * vt / radius, -flow)

    times = np.linspace(0, duration, int(np.ceil(duration)) + 1)
    result = solve_ivp(rates, (0, duration), initial, t_eval=times, max_step=0.5,
                       rtol=1e-10, atol=1e-9)
    if not result.success:
        raise RuntimeError(result.message)
    return Flight(start + times, *result.y, pitch(times), np.full_like(times, thrust))


def circularize(end: model.Trace, fuel: float) -> Flight:
    if not 0 < fuel < model.UPPER_MASS:
        raise ValueError("Проверьте запас топлива верхней ступени.")
    height = end.height[-1]
    angle = model.ascent_angle(height)
    speed = end.speed[-1]
    initial = (height, speed * sin(angle), speed * cos(angle), model.UPPER_MASS)
    limit = fuel * EXHAUST / model.CHEETAH_THRUST

    def burn(seconds, degrees):
        return propagate(initial, end.time[-1], seconds, model.CHEETAH_THRUST, degrees, degrees)

    def residual(parameters):
        h, vr, vt, _ = burn(*parameters).state()
        return vr, vt - sqrt(model.KERBIN_MU / (model.KERBIN_RADIUS + h))

    solution = least_squares(residual, [min(100, 0.8 * limit), -15],
                             bounds=([0, -90], [limit, 90]), xtol=1e-10)
    if not solution.success or np.linalg.norm(solution.fun) > 0.001:
        raise ValueError("При заданном запасе топлива круговая орбита не найдена.")
    flight = burn(*solution.x)
    if flight.apses()[0] < model.ATMOSPHERE_TOP:
        raise ValueError("Перицентр остался в атмосфере.")
    return flight


def plan_transfer(end, fuel):
    flight = circularize(end, fuel)
    remaining = fuel - (flight.mass[0] - flight.mass[-1])
    return flight, model.transfer(remaining, flight.height[-1], flight.mass[-1])


def inferred_mass(remaining_dv, fuel):
    return (model.UPPER_MASS - fuel) * exp(remaining_dv / EXHAUST)


def reconstruct(points, hud, fuel):
    first = next(p for p in points if p["video_s"] == hud[169]["video_s"])
    if first["body"] != "Kerbin" or first["speed_mode"] != "Орбита":
        raise ValueError("Ожидался орбитальный режим у Кербина.")
    height = first["altitude_asl_m"]
    radius = model.KERBIN_RADIUS + height
    rp = model.KERBIN_RADIUS + hud[169]["pe_km"] * 1000
    ra = model.KERBIN_RADIUS + hud[169]["ap_km"] * 1000
    vt = sqrt(2 * model.KERBIN_MU * rp * ra / (rp + ra)) / radius
    vr = sqrt(first["speed_m_s"]**2 - vt**2)
    state = (height, vr, vt, inferred_mass(hud[169]["dv"], fuel))

    legs = [(169, 279, -5, 9), (279, 282, 9, 9), (282, 287, 9, -60),
            (287, 292, -60, -75), (292, 297, -75, -75),
            (297, 300, -75, -75), (300, 306, -75, -75)]
    flights = []
    for start, finish, alpha, beta in legs:
        if hud[start]["stage"] != 5 or hud[finish]["stage"] != 5:
            raise ValueError("Для оценки расхода нужны показания одной ступени.")
        duration = finish - start
        before = inferred_mass(hud[start]["dv"], fuel)
        after = inferred_mass(hud[finish]["dv"], fuel)
        thrust = EXHAUST * (before - after) / duration
        leg = propagate(state, start, duration, thrust, alpha, beta)
        state = leg.state()
        flights.append(leg)

    def join(field):
        parts = [getattr(leg, field)[:-1] for leg in flights[:-1]]
        return np.concatenate([*parts, getattr(flights[-1], field)])

    return Flight(**{field: join(field) for field in Flight.__annotations__})
