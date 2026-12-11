import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import model


INK = "#162E44"
BLUE = "#1558AD"
ORANGE = "#C45518"
GREEN = "#00796E"
GRID = "#DDE6EE"
MUTED = "#456076"


def panels(title, subtitle, legend):
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.875))
    fig.subplots_adjust(left=0.084, right=0.972, bottom=0.205, top=0.69, wspace=0.26)
    fig.text(0.055, 0.899, title, size=24, weight="bold", color=INK)
    fig.text(0.056, 0.839, subtitle, size=13, color=MUTED)
    keys = [Line2D([0], [0], color=color, label=label, linewidth=2.8,
                   marker="o" if style == "None" else None, linestyle=style)
            for label, color, style in legend]
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.045, 0.809), ncol=len(keys),
               frameon=False, labelcolor=INK, fontsize=11.5, columnspacing=2.1)
    for ax in axes:
        ax.tick_params(length=0, pad=8, colors=MUTED, labelsize=10.5)
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
        ax.set_xlabel("Время миссии, с", color=MUTED, labelpad=9, fontsize=11)
    return fig, axes


def finish(fig, axes, path, titles, caption):
    for ax, title in zip(axes, titles):
        ax.set_title(title, loc="left", fontsize=14, fontweight="bold", color=INK, pad=15)
    fig.text(0.056, 0.065, caption, fontsize=11.5, color=INK)
    fig.savefig(path, dpi=144, facecolor="white")
    plt.close(fig)


def observations(ax, points, field, offset=0, scale=1):
    pairs = [(r["met_s"], (r[field] - offset) / scale) for r in points if r[field] is not None]
    if pairs:
        times, values = zip(*pairs)
        ax.scatter(times, values, s=42, color=INK, edgecolor="white", linewidth=0.9, zorder=5)


def plot_comparison(output, profiles, points, hud, automatic, replay):
    kerbin = [r for r in points if r["body"] == "Kerbin"]
    surface = [r for r in kerbin if r["speed_mode"] == "Поверхность"]
    orbital = [r for r in kerbin if r["speed_mode"] == "Орбита" and r["met_s"] <= 306]
    fig, axes = panels(
        "Взлёт с Кербина и отделение боковых блоков",
        "На 100-й секунде миссии индикатор ступени переключился с 7 на 6.",
        [("По главе Михаила", BLUE, "-"), ("По бакам корабля", ORANGE, "-"),
         ("Показания KSP", INK, "None")])
    for stages, color in zip(profiles.values(), (BLUE, ORANGE)):
        for stage in stages:
            axes[0].plot(stage.time, stage.height / 1000, lw=2.8, color=color)
            axes[1].plot(stage.time, stage.speed, lw=2.8, color=color)
    observations(axes[0], kerbin, "altitude_asl_m", points[0]["altitude_asl_m"], 1000)
    observations(axes[1], surface, "speed_m_s")
    for ax, top, end in zip(axes, [56, 1250], [116, 109]):
        ax.set(xlim=(-2, end), ylim=(-top * 0.025, top))
        for stages, color, label in zip(profiles.values(), (BLUE, ORANGE), ("69 с", "99,73 с")):
            t = stages[0].time[-1]
            ax.axvline(t, color=color, linestyle=":", linewidth=1.5)
            ax.text(t - 1.7, top * 0.93, label, ha="right", color=color, weight="bold", fontsize=11)
    finish(fig, axes, output / "Сравнение.png",
           ["Высота над стартовой площадкой, км", "Скорость относительно поверхности, м/с"],
           "Высота площадки вычтена из показаний KSP. На 107-й секунде прибор переключается в режим «Орбита».")

    fig, axes = panels(
        "Довыведение верхней ступенью",
        "Расчёт по бакам продолжается с 130,9 с. Для реконструкции начальные условия взяты из кадра на 169 с.",
        [("По бакам, полная тяга", ORANGE, "-"), ("Реконструкция по индикатору Δv", GREEN, "-"),
         ("Показания KSP", INK, "None")])
    for ax, field, observed, scale in zip(axes, ("height", "speed"),
                                           ("altitude_asl_m", "speed_m_s"), (1000, 1)):
        for flight, color in [(automatic, ORANGE), (replay, GREEN)]:
            ax.plot(flight.time, getattr(flight, field)/scale, lw=2.8, color=color)
        observations(ax, [p for p in orbital if p["met_s"] >= 131], observed, 0, scale)
        ax.set_xlim(126, 312)
        ax.axvline(169, color=MUTED, lw=1.1, ls=":")
    axes[0].axhline(model.ATMOSPHERE_TOP / 1000, color=MUTED, lw=1.2, ls="--")
    axes[0].text(215, 71.4, "Граница атмосферы", color=MUTED, fontsize=10)
    axes[0].set_ylim(58, 103)
    axes[1].set_ylim(800, 2400)
    finish(fig, axes, output / "Довыведение.png",
           ["Высота над нулевым уровнем, км", "Орбитальная скорость, м/с"],
           "В расчёте по бакам ноль высоты условно совпадает с площадкой. Разность уровней 91 м мала в масштабе графика.")

    fig, axes = panels(
        "Орбиты и снижение к поверхности Муны",
        "По видео Яна от 26 ноября. Границы орбит показаны для отдельных моментов полёта.",
        [("Круговая орбита из главы", BLUE, "None"), ("Диапазон высот орбиты KSP", GREEN, "-"),
         ("Скорость по кадрам", INK, "None")])
    moon = next(p for p in points if p["met_s"] == 22292)
    for y, row, goal in [(1, hud[306], 70), (0, {"pe_km": moon["periapsis_km"],
                                                "ap_km": moon["apoapsis_km"]}, 10)]:
        lo, hi = row["pe_km"], row["ap_km"]
        axes[0].plot([lo, hi], [y, y], color=GREEN, marker="o", markersize=8, lw=4)
        axes[0].scatter([goal], [y], s=95, color=BLUE)
        axes[0].text(goal, y - 0.19, str(goal), ha="center", color=BLUE, weight="bold")
        for value in (lo, hi):
            axes[0].text(value, y + 0.13, f"{value:.2f}".replace(".", ","), color=GREEN,
                         weight="bold", ha="center", fontsize=11)
    axes[0].set(yticks=[0, 1], yticklabels=["Муна", "Кербин"], xlim=(0, 132), ylim=(-0.45, 1.45))
    axes[0].set_xlabel("Высота над нулевым уровнем, км")
    descent = [p for p in points if p["body"] == "Mun" and p["speed_mode"] == "Поверхность"]
    observations(axes[1], descent, "speed_m_s")
    axes[1].set(xlim=(23258, 23369), ylim=(-7, 205))
    axes[1].ticklabel_format(useOffset=False, axis="x")
    axes[1].annotate("0,1 м/с", (23364, 0.1), xytext=(23343, 48), fontsize=11, color=INK,
                     arrowprops={"arrowstyle": "->", "color": MUTED})
    finish(fig, axes, output / "Орбиты и посадка.png",
           ["Перицентр и апоцентр, км", "Скорость относительно поверхности, м/с"],
           "Показание 0,1 м/с снято после посадки. Для скорости первого касания нужна запись с более высоким разрешением по времени.")
