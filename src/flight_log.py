import argparse
import csv
from math import isfinite
from pathlib import Path

from telemetry import HEADER, OUTPUT, SOURCE


def read_log(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter=";")
        if next(reader, None) != list(HEADER):
            raise ValueError("Ожидается исходный CSV из telemetry.py с заголовком.")
        for row in reader:
            if len(row) != len(HEADER) or row[0] != SOURCE:
                raise ValueError(f"Проверьте строку {reader.line_num} и источник данных.")
            values = [float(x.replace(",", ".")) if x else None for x in row[4:]]
            if any(x is None or not isfinite(x) for x in values[:3]):
                raise ValueError(f"Нет времени или номера ступени в строке {reader.line_num}.")
            if not values[2].is_integer():
                raise ValueError(f"Проверьте номер ступени в строке {reader.line_num}.")
            yield dict(zip(HEADER, [*row[:4], *values]))


def report(path):
    lines = [
        f"Журнал KSP • {path.name}",
        "Показания до и после события ограничивают интервал его возникновения.",
        "Высота дана от центра масс до поверхности. Скорости отсчитаны от поверхности.",
        "",
        "| Событие | Тело | MET, с | Ступень | Масса, кг | Тяга, Н | Высота, м | "
        "Скорость, м/с | Вертикальная, м/с | Горизонтальная, м/с |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def add(label, sample):
        fields = ["MET, с", "Ступень", "Масса, кг", "Тяга, Н", "Высота над поверхностью, м",
                  "Скорость относительно поверхности, м/с", "Вертикальная скорость, м/с",
                  "Горизонтальная скорость, м/с"]
        cells = [label, sample["Тело"]]
        for field in fields:
            value = sample[field]
            if value is None or not isfinite(value):
                cells.append("—")
            elif field == "Ступень":
                cells.append(str(int(value)))
            else:
                cells.append(f"{value:.3f}".replace(".", ","))
        lines.append("| " + " | ".join(cells) + " |")

    previous = None
    landed = False
    for current in read_log(path):
        if previous is None:
            add("Начало записи", current)
        else:
            if (current["UT, с"] <= previous["UT, с"] or current["MET, с"] < previous["MET, с"]
                    or current["Корабль"] != previous["Корабль"]):
                raise ValueError("Ожидается одна запись без смены корабля и отката времени.")
            if previous["Ступень"] != current["Ступень"]:
                add("До переключения", previous)
                add("После переключения", current)
            if (not landed and previous["Тело"] == current["Тело"]
                    and previous["Состояние"] in ("flying", "sub_orbital", "orbiting", "escaping")
                    and current["Состояние"] == "landed"):
                add("Перед посадкой", previous)
                add("Первый замер landed", current)
                landed = True
        previous = current
    if previous is None:
        raise ValueError("В журнале нет показаний.")
    add("Конец записи", previous)
    if not landed:
        lines.extend(["", "В журнале нет перехода из полёта в состояние landed."])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Выборка событий из одного CSV, записанного telemetry.py. Игра для разбора не нужна.")
    parser.add_argument("path", nargs="?", type=Path, help="Путь к одному файлу Полёт_…csv")
    path = parser.parse_args().path
    if path is None:
        available = list(OUTPUT.glob("Полёт_*.csv"))
        if len(available) != 1:
            parser.error("Укажи путь к одному CSV или оставь один Полёт_*.csv в Результаты/KSP.")
        path = available[0]
    try:
        text = report(path)
        destination = path.with_name(path.stem + " — события.md")
        destination.write_text(text, encoding="utf-8")
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print(text)
    print(f"Разбор сохранён в {destination}")


if __name__ == "__main__":
    main()
