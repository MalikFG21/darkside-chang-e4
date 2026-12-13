import csv
import sys
from math import exp
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import comparison
import figures
import model
from insertion import EXHAUST, plan_transfer


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results"
BLUE = "#185A95"
ORANGE = "#B34B16"
INK = "#182F42"


def summary(tanks, profiles, orbit, braking, missions):
    lines = [
        "ЧАНЪЭ-4  /  Команда darkside",
        "Исправленная глава 2 от 11.12.2026 и файл сборки. Все значения получены в модели.",
        "",
        "СМЕСЬ В БАКАХ ПО ФАЙЛУ ЯНА",
        f"Боковые блоки {tanks[8]:.0f} кг, центр {tanks[6]:.0f} кг, "
        f"верхняя ступень {tanks[4]:.0f} кг, зонд {tanks[0]:.0f} кг.",
        "",
        "ВЫВЕДЕНИЕ ПРИ ПОЛНОЙ ТЯГЕ",
        "Время от старта. Масса в конце участка указана перед сбросом.",
    ]
    for label, stages in profiles.items():
        lines.append(label)
        for i, stage in enumerate(stages, 1):
            lines.append(f"  Участок {i}  |  {stage.time[-1]:.2f} с  |  "
                         f"{stage.height[-1] / 1000:.3f} км  |  {stage.speed[-1]:.2f} м/с  |  "
                         f"{stage.mass[0]:.0f} -> {stage.mass[-1]:.0f} кг")

    spent = orbit.departure + orbit.capture
    upper_used = model.UPPER_MASS * (1 - exp(-spent / EXHAUST))
    fuel_used = model.PROBE_MASS - braking.trace.mass[-1]
    probe_dv = model.delta_v(model.TERRIER_ISP, model.PROBE_MASS, tanks[0])
    braking_dv = model.delta_v(model.TERRIER_ISP, model.PROBE_MASS, fuel_used)
    required = (orbit.deorbit + braking_dv) * 1.1
    lines.extend([
        "",
        f"Цель на высоте 70 км — горизонтальная скорость {orbit.kerbin_speed:.2f} м/с.",
        "В таблице 4 масса при выгорании до сброса 41 606 кг. Скачок массы в базе опущен.",
        "В контроле главы масса при сбросе меняется с 41 606 до 25 606 кг.",
        "По бакам исходная масса центра с верхними ступенями 41 606 кг принята условно.",
        "",
        "ПЕРЕЛЁТ С ЗАДАННОЙ КРУГОВОЙ ОРБИТЫ 70 КМ",
        "Выход на эту орбиту принят отдельно. Затраты на довыведение сюда не входят.",
        f"Разгон к Муне {orbit.departure:.2f} м/с, время перелёта {orbit.duration / 3600:.3f} ч.",
        f"Скорость сближения {orbit.approach:.2f} м/с, торможение для захвата {orbit.capture:.2f} м/с.",
        f"Круговая скорость на высоте 10 км над Муной {orbit.mun_speed:.2f} м/с.",
        f"Верхняя ступень, запас изменения скорости {orbit.available:.2f} м/с, "
        f"расход {spent:.2f} м/с, остаток {orbit.available - spent:.2f} м/с.",
        f"Расход смеси {upper_used:.2f} кг, остаток {tanks[4]-upper_used:.2f} кг.",
        f"Сход с орбиты {orbit.deorbit:.2f} м/с, спуск без торможения {orbit.descent / 60:.2f} мин.",
    ])
    for label, (flight, onward) in missions.items():
        lines.extend([
            "",
            "ДОВЫВЕДЕНИЕ И ПЕРЕЛЁТ ПРИ НЕПРЕРЫВНОЙ ТЯГЕ ДО ОРБИТЫ — " + label,
            f"Верхняя ступень работает с {flight.time[0]:.2f} до {flight.time[-1]:.2f} с. "
            f"Круговая орбита {flight.height[-1]/1000:.3f} км, {flight.speed[-1]:.2f} м/с.",
            f"Расход на довыведение {flight.mass[0]-flight.mass[-1]:.2f} кг смеси, "
            f"или {orbit.available-onward.available:.2f} м/с. Остаётся {onward.available:.2f} м/с.",
            f"Разгон {onward.departure:.2f} м/с, захват {onward.capture:.2f} м/с. "
            f"Остаток {onward.available-onward.departure-onward.capture:.2f} м/с.",
        ])
    lines.extend([
        "",
        "ПРОВЕРКА ТОРМОЖЕНИЯ ПО УРАВНЕНИЯМ (21)–(22)",
        f"Начальная скорость {orbit.surface_speed:.2f} м/с вниз, масса {model.PROBE_MASS} кг.",
        f"При достаточном пути через 32 с осталось бы {braking.speed_at_32:.2f} м/с.",
        f"Для остановки нужны {braking.trace.time[-1]:.2f} с, {fuel_used:.2f} кг смеси "
        f"и {braking.distance / 1000:.3f} км пути.",
        f"Посадочная масса {braking.trace.mass[-1]:.2f} кг. Затраты Δv на торможение "
        f"с учётом тяжести {braking_dv:.2f} м/с, со сходом {braking_dv + orbit.deorbit:.2f} м/с.",
        f"Для схода и торможения с резервом 10% требуется {required:.1f} м/с. "
        f"Идеальный запас зонда {probe_dv:.1f} м/с.",
    ])
    contact = braking.chapter_trace
    if contact is not None:
        lines.append(f"Проверка прежней оценки 9,5 км. Касание через {contact.time[-1]:.2f} с "
                     f"со скоростью {contact.speed[-1]:.2f} м/с в одномерной модели.")
    if braking.distance > model.MUN_ALTITUDE:
        lines.append("Тормозной путь превышает высоту орбиты 10 км. Нужна проверка геометрии спуска.")
    return "\n".join(lines) + "\n"


def write_series(path, profiles, braking):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["Сценарий", "Участок", "Отсчёт времени", "Время, с",
                         "Высота, м", "Скорость, м/с", "Масса, кг"])

        def write_trace(label, section, origin, trace):
            for row in zip(trace.time, trace.height, trace.speed, trace.mass):
                values = [f"{number:.6f}".replace(".", ",") for number in row]
                writer.writerow([label, section, origin, *values])

        for label, stages in profiles.items():
            for i, stage in enumerate(stages, 1):
                write_trace(label, i, "Старт с Кербина", stage)
        write_trace("Торможение до остановки", "Зонд", "Включение двигателя", braking.trace)
        if braking.chapter_trace is not None:
            write_trace("Торможение с 9,5 км", "Зонд", "Включение двигателя", braking.chapter_trace)


def plot_results(path, profiles, orbit, braking):
    fig, grid = plt.subplots(2, 2, figsize=(12, 8.6))
    fig.subplots_adjust(left=0.085, right=0.97, bottom=0.115, top=0.812, hspace=0.6, wspace=0.21)
    fig.text(0.085, 0.94, "Чанъэ-4  /  Выведение и торможение", size=20, weight="bold", color=INK)
    fig.text(0.085, 0.90, "Кербин   •   Расчёт при полной тяге. Точки отмечают конец каждого участка.",
             color=INK, size=11)
    for (label, stages), color in zip(profiles.items(), (BLUE, ORANGE, figures.GREEN)):
        for index, stage in enumerate(stages):
            for ax, values in zip(grid[0], (stage.height / 1000, stage.speed)):
                ax.plot(stage.time, values, color=color, lw=2.3, marker="o", markevery=[-1],
                        markersize=5, label=label if index == 0 else None)
    grid[0, 0].set_title("Высота, км", loc="left")
    grid[0, 1].set_title("Скорость, м/с", loc="left")
    grid[0, 1].axhline(orbit.kerbin_speed, ls="--", lw=1.2, color="#687F8E")
    grid[0, 1].text(5, orbit.kerbin_speed + 80, "Круговая на 70 км", color="#455E70")
    grid[0, 0].legend(frameon=False, loc="upper left", fontsize=8)
    fig.text(0.085, 0.465, "Муна   •   Вертикальное торможение по уравнениям (21)–(22)",
             color=INK, size=11, weight="bold")
    trace = braking.trace
    contact = braking.chapter_trace
    grid[1, 0].set_title("Высота в одномерной модели, км", loc="left")
    grid[1, 1].set_title("Скорость снижения, м/с", loc="left")
    for ax, series in zip(grid[1], (trace.height / 1000, trace.speed)):
        ax.plot(trace.time, series, color=BLUE, lw=2.3)
        if contact is not None:
            ax.axvline(contact.time[-1], color=ORANGE, ls="--", lw=1.3)
    if contact is not None:
        grid[1, 0].plot(contact.time, contact.height / 1000, color=ORANGE, lw=2.3)
        grid[1, 1].scatter(contact.time[-1], contact.speed[-1], color=ORANGE, zorder=3)
        grid[1, 1].annotate(f"{contact.speed[-1]:.0f} м/с", (contact.time[-1], contact.speed[-1]),
                            xytext=(10, 6), textcoords="offset points", color=ORANGE, weight="bold")
        fig.text(0.085, 0.035, "Синяя линия — торможение с 11,47 км. Оранжевая — проверка прежней оценки 9,5 км. "
                 "Пунктир отмечает раннее касание.", color=INK, size=10)
    for row, axes in enumerate(grid):
        for ax in axes:
            ax.set_xlabel("Время от старта, с" if row == 0 else "Время торможения, с")
            ax.set(xlim=(0, None), ylim=(0, None))
            ax.grid(axis="y", color="#DBE3E9", linewidth=0.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(colors=INK)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    tanks = model.read_tanks()
    profiles = {
        model.BASE: model.ascent(model.chapter_stages()),
        model.TANKS: model.ascent(model.craft_stages(tanks)),
        model.CONTROL: model.ascent(model.chapter_stages(separate=True)),
    }
    orbit = model.transfer(tanks[4])
    braking = model.landing(orbit.surface_speed, tanks[0])
    missions = {label: plan_transfer(profiles[label][-1], tanks[4])
                for label in (model.TANKS, model.CONTROL)}
    report = summary(tanks, profiles, orbit, braking, missions)
    OUTPUT.mkdir(exist_ok=True)
    write_series(OUTPUT / "Модель.csv", profiles, braking)
    plot_results(OUTPUT / "Графики.png", profiles, orbit, braking)
    (OUTPUT / "Расчёт.txt").write_text(report, encoding="utf-8-sig")
    print(report)
    inputs = ("Измерения.json", "Ступени.json")
    if all((comparison.DATA / name).is_file() for name in inputs):
        points, hud, replay = comparison.run(OUTPUT, tanks, profiles, missions, braking)
        figures.plot_comparison(OUTPUT, profiles, points, hud, missions, replay)
        print("Сравнение с видео и таблицы обновлены. Открой Сравнение.md.")
    else:
        print("Сравнение пропущено. Для обновления нужны Измерения.json и Ступени.json в Результаты/KSP.")
    print(f"Файлы сохранены в {OUTPUT}")


if __name__ == "__main__":
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    main()
