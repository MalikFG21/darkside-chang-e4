import csv
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import numpy as np

import model
from insertion import reconstruct


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "KSP"


def load_flight():
    observations = json.loads((DATA / "Измерения.json").read_text(encoding="utf-8-sig"))
    stages = json.loads((DATA / "Ступени.json").read_text(encoding="utf-8-sig"))
    if stages["source"] != observations["source_video"]:
        raise ValueError("Разные видео в файлах измерений.")
    points = observations["measurements"]
    for p in points:
        h, m, s = map(int, p["met_hms"].split(":"))
        elapsed = p["met_day"] * observations["met_day_seconds"] + 3600 * h + 60 * m + s
        if elapsed != p["met_s"] or p["speed_mode"] not in observations["speed_modes"]:
            raise ValueError(f"Проверьте время и режим прибора в кадре {p['video_s']} с.")
    if any(b["met_s"] < a["met_s"] or b["video_s"] <= a["video_s"]
           for a, b in zip(points, points[1:])):
        raise ValueError("Нарушена последовательность кадров или произошёл сброс MET.")
    hud = {r["met_s"]: r for r in stages["measurements"]}
    if len(hud) != len(stages["measurements"]):
        raise ValueError("Для реконструкции нужны уникальные моменты чтения запаса Δv.")
    return points, hud


@dataclass
class Comparison:
    point: dict
    scenario: str
    height_observed: float | None
    height_model: float | None
    speed_model: float | None


def difference(predicted, observed):
    if predicted is None or observed is None:
        return None, None
    error = abs(predicted - observed)
    return error, (100 * error / abs(observed) if observed else None)


def interpolate(segments, field, time):
    for segment in segments:
        if segment.time[0] <= time <= segment.time[-1]:
            return float(np.interp(time, segment.time, getattr(segment, field)))
    return None


def compare(points, profiles):
    pad = points[0]["altitude_asl_m"]
    records = []
    for p in points:
        kerbin = p["body"] == "Kerbin"
        asl = p["altitude_asl_m"]
        height = asl - pad if kerbin and asl is not None else None
        for label, segments in profiles.items():
            t = p["met_s"]
            height_model = interpolate(segments, "height", t) if kerbin else None
            speed_model = None
            if kerbin and p["speed_mode"] == "Поверхность":
                speed_model = interpolate(segments, "speed", t)
            records.append(Comparison(p, label, height, height_model, speed_model))
    return records


def orbit_comparisons(points, flight):
    rows = []
    for p in points:
        if p["body"] != "Kerbin" or p["speed_mode"] != "Орбита":
            continue
        t = p["met_s"]
        if flight.time[0] <= t <= flight.time[-1]:
            rows.append(Comparison(p, "Реконструкция по видео", p["altitude_asl_m"],
                                   interpolate([flight], "height", t),
                                   interpolate([flight], "speed", t)))
    return rows


def number(value, decimals=2):
    if value is None:
        return ""
    return f"{value:.{decimals}f}".replace(".", ",")


def write_errors(path, records, orbit_rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow(["Видео, с", "MET, с", "Тело", "Режим", "Сценарий", "Параметр", "Единица",
                         "KSP", "Расчёт", "Абсолютная разница", "Разница, % от KSP", "Назначение",
                         "Снимок", "Строка снимка"])
        for row in records + orbit_rows:
            p = row.point
            reconstruction = row.scenario == "Реконструкция по видео"
            height_label = "Высота ASL" if reconstruction else "Подъём над площадкой"
            quantities = [(height_label, "м", row.height_observed, row.height_model),
                          ("Скорость", "м/с", p["speed_m_s"], row.speed_model)]
            for label, unit, observed, predicted in quantities:
                if observed is None or predicted is None:
                    continue
                absolute, percent = difference(predicted, observed)
                note = "Сопоставление"
                if reconstruction:
                    note = "Начальное условие" if p["met_s"] == 169 else "Реконструкция"
                writer.writerow([number(p["video_s"], 1), p["met_s"], p["body"], p["speed_mode"],
                                 row.scenario, label, unit, number(observed), number(predicted),
                                 number(absolute), number(percent), note, p["evidence"], p["evidence_row"]])


def write_flights(path, missions, replay):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow(["Расчётный сценарий", "MET, с", "Высота, м", "Скорость, м/с",
                         "Радиальная, м/с", "Поперечная, м/с", "Масса, кг", "Тяга на участке, Н",
                         "Угол к горизонту, град"])
        flights = {label: flight for label, (flight, _) in missions.items()}
        flights["Реконструкция по видео"] = replay
        for label, flight in flights.items():
            for i, t in enumerate(flight.time):
                values = [t, flight.height[i], flight.speed[i], flight.radial[i],
                          flight.tangential[i], flight.mass[i],
                          flight.thrust[i] if i + 1 < len(flight.time) else None, flight.pitch[i]]
                writer.writerow([label, *[number(x, 6) for x in values]])


def errors(rows, measurement):
    values = []
    for row in rows:
        if measurement == "Высота":
            value, _ = difference(row.height_model, row.height_observed)
        else:
            value, _ = difference(row.speed_model, row.point["speed_m_s"])
        if value is not None:
            values.append(value)
    return values


def comparison_report(profiles, tanks, points, hud, records, orbit_rows, missions, replay, braking):
    orbit = model.transfer(tanks[4])
    control = profiles[model.CONTROL][-1]
    low, high = replay.apses()
    by_time = {p["met_s"]: p for p in points}
    parking = hud[306]
    moon = by_time[22292]
    actual_cost = hud[168]["dv"] - hud[300]["dv"]
    actual_departure = hud[1834]["dv"] - hud[1938]["dv"]
    actual_capture = hud[22062]["dv"] - hud[22082]["dv"]
    travel = (22062 - 1938) / 3600
    lines = [
        "# Сравнение полёта «Чанъэ-4» с KSP",
        "",
        "На 100-й секунде миссии меняется ступень. Расчёт с раздельными баками даёт "
        f"{number(profiles[model.TANKS][0].time[-1])} с. По таблице 4 топливо первого участка "
        f"вырабатывается за {number(profiles[model.BASE][0].time[-1])} с. "
        "Таймер показывает целые секунды. Совпадение времени одного события "
        "не подтверждает всю траекторию.",
        "",
        "[Взлёт](Сравнение.png) · [Довыведение](Довыведение.png) · "
        "[Орбиты и посадка](Орбиты%20и%20посадка.png) · [Все сопоставимые точки](Сравнение.csv) · "
        "[Исходные кадры](KSP/Измерения.md) · [Индикаторы Δv](KSP/Запас%20скорости.jpg)",
        "",
        "## 1. Подъём с Кербина",
        "",
        "За ноль высоты принята стартовая площадка на 91 м над уровнем моря. "
        "Точкам KSP сопоставлено линейно интерполированное значение модели в тот же MET. "
        "В расчёте нет вращения планеты. Для скорости берём режим «Поверхность» до переключения "
        "на 107-й секунде. Пропуски не заполняем. У каждой модели своя длительность.",
        "",
        "По формуле (7) исправленной главы угол линейно уменьшается от 90° на 2,5 км до 0° на 70 км. "
        "Сопоставляем три варианта при полной тяге на общих интервалах времени.",
        "",
        "- Таблица 4. При выгорании до сброса остаётся 41 606 кг. Скачок массы в базе опущен.",
        "- По бакам. Параллельная работа двух групп расходует 32 000 кг. "
        "При условной массе центра с верхними ступенями и полным баком 41 606 кг "
        "сброс меняет массу с 31 746 до 25 606 кг. В центре остаётся 5000 кг смеси.",
        "- Контроль из конца главы. На границе участков задан переход 41 606 → 25 606 кг, "
        f"вторая ступень работает {number(control.time[-1]-control.time[0])} с. "
        f"На выходе {number(control.height[-1]/1000)} км и {number(control.speed[-1])} м/с. "
        "Перепад 16 т в этом варианте задан условно. В сборке 16 т относятся к смеси в боковых баках.",
        "",
        "| Сценарий | Величина | Число пар | Средняя абсолютная разница | Максимум |",
        "|---|---|---:|---:|---:|",
    ]
    common_end = min(segments[-1].time[-1] for segments in profiles.values())
    common = [r for r in records if r.point["met_s"] <= common_end]
    for label in profiles:
        for quantity, unit in [("Высота", "м"), ("Скорость", "м/с")]:
            values = errors([r for r in common if r.scenario == label], quantity)
            lines.append(f"| {label} | {quantity} | {len(values)} | {number(mean(values))} {unit} "
                         f"| {number(max(values))} {unit} |")
    lines += [
        "",
        f"В сводке использованы общие кадры до {number(common_end)} с, в CSV — все доступные пары. "
        "По высоте и скорости на общих кадрах ближе контрольный вариант. "
        "Момент отделения лучше воспроизводит расчёт по бакам. "
        "Между 116 и 147 с орбитальная скорость на видео падает с 1101,2 до 934,0 м/с. "
        "По пояснению Яна, центральные двигатели после сброса боковых блоков работали "
        "на полной тяге. Решение о выключении он принял по высоте на карте.",
        "",
        "На [кадрах центральной ступени](KSP/Центральная%20ступень.jpg) у ступени 6 "
        "на MET 115 с показан запас 419 м/с, на кадрах от 116 до 147 с — 409 м/с, "
        "на 148 с — 393 м/с. На 149 с виден факел центральных двигателей. "
        "Пауза около 31 с объясняет значительную часть разницы между расчётным началом работы "
        "верхней ступени и первым кадром с её факелом. На 01:25 видео (MET 117 с), уже "
        "после выключения, на панели «Орбита» апоцентр равен 84,9898 км. "
        "Ян не назвал точное целевое значение.",
        "",
        "В CSV абсолютная разница равна |расчёт − KSP|. Для процента делим её на модуль "
        "показания KSP и умножаем на 100. При нуле поле пустое. На старте сдвиг времени и округление "
        "высотомера сильно меняют проценты. Две строки при MET 100 относятся к разным кадрам.",
        "",
        "## 2. Довыведение и запас топлива",
        "",
        "Расчёт Михаила начинается с готовой круговой орбиты 70 км при полном баке. "
        f"После разгона и захвата у него остаётся {number(orbit.available-orbit.departure-orbit.capture)} м/с. "
        "Затраты на выход с поверхности на орбиту в этот баланс не входят.",
        "",
        "Для двух вариантов со сбросом продолжили движение от конца центральной ступени. "
        "При массе 13 991 кг подбираем длительность полной тяги и постоянный угол к горизонту "
        "до нулевой радиальной и круговой поперечной скорости. Это дополнительные расчёты программы. "
        "Разность модулей скоростей около 452 м/с в контрольном примере не учитывает "
        "направление движения, изменение высоты и длительность работы двигателя.",
        "",
        "| Сценарий | Старт, с | Работа, с | Угол, ° | Орбита, км | Топливо на довыведение, кг "
        "| Довыведение, м/с | Разгон, м/с | Захват, м/с | Остаток, м/с |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, (flight, onward) in missions.items():
        values = (flight.time[0], flight.time[-1]-flight.time[0], flight.pitch[0],
                  flight.height[-1]/1000, flight.mass[0]-flight.mass[-1],
                  orbit.available-onward.available, onward.departure, onward.capture,
                  onward.available-onward.departure-onward.capture)
        lines.append(f"| {label} | " + " | ".join(number(v) for v in values) + " |")
    lines += [
        "",
        "## 3. Что показывает видео",
        "",
        "В строках 6 и 7 листа с индикаторами Δv запас остаётся на уровне 1116 м/с. "
        "Синие числа относятся к отдельной ступени. В одну разность входят показания "
        "одной и той же ступени и конфигурации. Между разгоном и захватом состав меняется.",
        "",
        "| Параметр | Расчёт | KSP | Разница | Разница от KSP |",
        "|---|---:|---:|---:|---:|",
    ]

    def event(label, predicted, observed, digits=2):
        absolute, percent = difference(predicted, observed)
        lines.append(f"| {label} | {number(predicted,digits)} | {number(observed,digits)} "
                     f"| {number(absolute,digits)} | {number(percent)} % |")

    for label, stages in profiles.items():
        event(f"Конец первого участка и видимый сброс, с ({label})", stages[0].time[-1], 100)
    for label, (flight, onward) in missions.items():
        event(f"Верхняя ступень и первый кадр с факелом, с ({label})", flight.time[0], 169)
        event(f"Расход Δv на довыведение, м/с ({label})", orbit.available-onward.available, actual_cost)
    event("Перицентр Кербина, км (глава)", 70, parking["pe_km"])
    event("Апоцентр Кербина, км (глава)", 70, parking["ap_km"])
    event("Разгон к Муне, м/с (глава)", orbit.departure, actual_departure)
    event("Длительность перелёта, ч (разные границы)", orbit.duration / 3600, travel, 3)
    event("Захват, м/с (глава)", orbit.capture, actual_capture)
    event("Перицентр Муны, км (глава)", 10, moon["periapsis_km"])
    event("Апоцентр Муны, км (глава)", 10, moon["apoapsis_km"])
    lines += [
        "",
        "Указаны различия сценариев. В видео взяты MET 168–300 для довыведения "
        "(2269 → 1078 м/с), 1834–1938 для разгона (1078 → 249 м/с), "
        "22062–22082 для захвата (286 → 12 м/с). По расчёту перелёт длится половину "
        "периода переходного эллипса. В игре взят промежуток от кадра после разгона до "
        "кадра перед захватом. Орбиты и моменты начала и конца манёвров различаются. "
        "Здесь проценты описывают масштаб различий, а не точность интегратора.",
        "",
        "## 4. Реконструкция верхней ступени по показаниям Яна",
        "",
        "Начальное состояние задано по MET 169, когда запас уже снизился до 2266 м/с. "
        "По запасу Δv оценён расход массы, "
        "углы приближённо подобраны по навигационной сфере и ходу траектории. Такую проверку нельзя считать "
        "независимым прогнозом. Сопоставление высоты здесь идёт по уровню моря.",
        "",
        "| MET, с | Масса, кг | Средняя тяга до следующей границы, кН | Радиальная, м/с "
        "| Поперечная, м/с | Скорость по модели, м/с |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for t in (169, 279, 282, 287, 292, 297, 300, 306):
        i = int(t - replay.time[0])
        thrust = number(replay.thrust[i]/1000) if t != 306 else "—"
        lines.append(f"| {t} | {number(replay.mass[i],0)} | {thrust} | {number(replay.radial[i])} "
                     f"| {number(replay.tangential[i])} | {number(replay.speed[i])} |")
    residuals = errors(orbit_rows[1:], "Скорость")
    lines += [
        "",
        f"После начального кадра средняя абсолютная разница в скорости по {len(residuals)} точкам "
        f"равна {number(mean(residuals))} м/с. К MET 306 получена орбита "
        f"{number(low/1000)}–{number(high/1000)} км, в игре "
        f"{number(parking['pe_km'])}–{number(parking['ap_km'])} км. "
        "Все массы, тяга и составляющие скорости в этом разделе расчётные. "
        "[Численные траектории](Довыведение.csv) содержат два расчёта и реконструкцию.",
        "",
        "## 5. Посадка на Муну",
        "",
        "В 16:04 и 16:05 видео полная скорость относительно поверхности равна 8,0 и 2,0 м/с. "
        "В 16:21 она падает до 0,1 м/с. На экране высота 5236 м над нулевым уровнем Муны. "
        "Для проверки уравнений (21)–(22) нужны вертикальная скорость и расстояние до рельефа. "
        "Поэтому относительную ошибку скорости касания не вычисляем. "
        "На видео есть и торможение, и разворот.",
        "",
        f"В таблице 4 для вертикального торможения берём {number(orbit.surface_speed)} м/с вниз "
        f"и массу {model.PROBE_MASS} кг. До нулевой скорости получаем {number(braking.distance/1000,3)} км, "
        f"{number(braking.trace.time[-1])} с, расход {number(model.PROBE_MASS-braking.trace.mass[-1])} кг, "
        f"остаточную массу {number(braking.trace.mass[-1])} кг. Прежних 9,5 км при этих условиях мало. "
        "Путь до остановки больше высоты исходной орбиты 10 км, поэтому здесь проверяется "
        "отдельная одномерная задача. Чтобы связать её со сходом, нужна траектория в двух измерениях.",
        "",
        "Оценим среднюю вертикальную скорость по изменению высоты ASL между кадрами. "
        "Знак минус соответствует снижению. Последний столбец показывает модуль полной "
        "скорости в конце интервала. Это разные величины.",
        "",
        "| Интервал MET, с | Высота в начале и конце, м | Средняя вертикальная, м/с | Полная в конце, м/с |",
        "|---|---:|---:|---:|",
    ]
    times = (23263, 23273, 23283, 23293, 23303, 23313, 23323, 23333, 23343, 23348)
    for start, end in zip(times, times[1:]):
        h1, h2 = by_time[start]["altitude_asl_m"], by_time[end]["altitude_asl_m"]
        vertical = (h2 - h1) / (end - start)
        lines.append(f"| {start}–{end} | {h1} → {h2} | {number(vertical, 1)} | "
                     f"{number(by_time[end]['speed_m_s'], 1)} |")
    lines += [
        "",
        "Между MET 23303 и 23313 высота выросла на 18 м при полной скорости более 50 м/с "
        "в обоих кадрах. Считать всю скорость вертикальной на этом участке нельзя. "
        "Оценки зависят от округления высоты и целых секунд MET.",
        "",
        "Для прямой проверки этих допущений нужны показания массы, тяги, вертикальной и "
        "горизонтальной скоростей, высоты над поверхностью и метка касания из игрового журнала.",
    ]
    return "\n".join(lines) + "\n"


def run(output, tanks, profiles, missions, braking):
    points, hud = load_flight()
    replay = reconstruct(points, hud, tanks[4])
    records = compare(points, profiles)
    orbit_rows = orbit_comparisons(points, replay)
    write_errors(output / "Сравнение.csv", records, orbit_rows)
    write_flights(output / "Довыведение.csv", missions, replay)
    report = comparison_report(profiles, tanks, points, hud, records, orbit_rows, missions, replay, braking)
    (output / "Сравнение.md").write_text(report, encoding="utf-8")
    return points, hud, replay
