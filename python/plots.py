"""Построение графиков лабораторной 7 по csv-файлам, которые пишет C++ код."""

import csv
import pathlib

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# пути считаются от расположения скрипта, чтобы запускать его из любой папки
HERE = pathlib.Path(__file__).resolve().parent
CSV_DIR = HERE.parent / "csv"
PNG_DIR = HERE.parent / "png"

# порог точности, с которым сравниваем невязку собственного вектора
EPS_STOP = 1e-12

# нижняя граница для столбцов на логарифмической шкале
BAR_FLOOR = 1e-18

# цвета, маркеры и подписи режимов работы алгоритма
MODE_STYLE = {
    "Direct": {"color": "tab:orange", "label": "без Хессенберга", "marker": "o"},
    "Hessenberg": {"color": "tab:blue", "label": "с Хессенбергом", "marker": "s"},
}


def ReadCsv(name):
    """Читает csv-файл из папки csv и возвращает список словарей."""
    path = CSV_DIR / name
    with open(path, encoding="utf-8") as source:
        return list(csv.DictReader(source))


def SaveFig(fig, name):
    """Сохраняет рисунок в папку png."""
    path = PNG_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


def PlotConvergence():
    """График 1: убывание максимального внедиагонального элемента."""
    rows = ReadCsv("exp1_convergence.csv")

    series = {}
    for row in rows:
        mode = row["mode"]
        series.setdefault(mode, {"iteration": [], "value": []})
        series[mode]["iteration"].append(int(row["iteration"]))
        series[mode]["value"].append(float(row["max_offdiag"]))

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for mode, data in series.items():
        style = MODE_STYLE[mode]
        # точки ставим не на каждой итерации, иначе кривая превращается в полосу
        ax.semilogy(data["iteration"], data["value"], linewidth=1.4,
                    marker=style["marker"], markersize=3.5, markevery=10,
                    color=style["color"], label=style["label"])

    ax.set_xlabel("номер итерации k")
    ax.set_ylabel("max |a_ij|, i > j")
    ax.set_title("Сходимость QR-алгоритма")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    SaveFig(fig, "plot1_convergence.png")


def PlotAccuracy():
    """График 2: ошибка по каждому СЧ и невязка по каждому СВ."""
    rows = ReadCsv("exp1_accuracy.csv")

    modes = []
    errors = {}
    residuals = {}
    for row in rows:
        mode = row["mode"]
        if mode not in errors:
            modes.append(mode)
            errors[mode] = []
            residuals[mode] = []
        errors[mode].append(float(row["eval_error"]))
        residuals[mode].append(float(row["evec_residual"]))

    count = len(errors[modes[0]])
    indices = list(range(count))
    width = 0.8 / len(modes)

    fig, (ax_eval, ax_vec) = plt.subplots(1, 2, figsize=(14, 5.5))

    for position, mode in enumerate(modes):
        style = MODE_STYLE[mode]
        shift = (position - (len(modes) - 1) / 2) * width
        offset = [index + shift for index in indices]

        ax_eval.bar(offset, errors[mode], width=width, bottom=BAR_FLOOR,
                    color=style["color"], label=style["label"])
        ax_vec.bar(offset, residuals[mode], width=width, bottom=BAR_FLOOR,
                   color=style["color"], label=style["label"])

    ax_eval.set_yscale("log")
    ax_eval.set_xticks(indices)
    ax_eval.set_xlabel("индекс собственного числа")
    ax_eval.set_ylabel("|lambda_found - lambda_exact|")
    ax_eval.set_title("Ошибка по каждому СЧ")
    ax_eval.grid(True, axis="y", which="both", alpha=0.3)
    ax_eval.legend()

    ax_vec.set_yscale("log")
    ax_vec.set_xticks(indices)
    ax_vec.axhline(EPS_STOP, color="tab:red", linestyle="--", linewidth=1.2,
                   label="требуемая точность")
    ax_vec.set_xlabel("индекс собственного вектора")
    ax_vec.set_ylabel("||A v - lambda v|| / ||v||")
    ax_vec.set_title("Невязка по каждому СВ")
    ax_vec.grid(True, axis="y", which="both", alpha=0.3)
    ax_vec.legend()

    fig.tight_layout()
    SaveFig(fig, "plot2_accuracy.png")


def PlotSeparation():
    """График 3: число итераций от отделимости СЧ."""
    rows = ReadCsv("exp2_separation.csv")

    deltas = [float(row["delta"]) for row in rows]
    ratios = [float(row["ratio"]) for row in rows]
    iters_direct = [int(row["iters_direct"]) for row in rows]
    iters_hess = [int(row["iters_hessenberg"]) for row in rows]

    fig, (ax_delta, ax_ratio) = plt.subplots(1, 2, figsize=(14, 5.5))

    ax_delta.semilogx(deltas, iters_direct, marker="o", color="tab:orange",
                      label="без Хессенберга")
    ax_delta.semilogx(deltas, iters_hess, marker="s", linestyle="--", color="tab:blue",
                      label="с Хессенбергом")
    ax_delta.set_xlabel("отделимость delta")
    ax_delta.set_ylabel("число итераций")
    ax_delta.set_title("Итерации от параметра отделимости")
    ax_delta.grid(True, which="both", alpha=0.3)
    ax_delta.legend()

    ax_ratio.plot(ratios, iters_direct, marker="o", color="tab:orange",
                  label="без Хессенберга")
    ax_ratio.plot(ratios, iters_hess, marker="s", linestyle="--", color="tab:blue",
                  label="с Хессенбергом")
    ax_ratio.set_xlabel("|lambda_2 / lambda_1|")
    ax_ratio.set_ylabel("число итераций")
    ax_ratio.set_title("Итерации от отношения старших СЧ")
    ax_ratio.grid(True, which="both", alpha=0.3)
    ax_ratio.legend()

    fig.tight_layout()
    SaveFig(fig, "plot3_separation.png")


def PlotTiming():
    """График 4: время работы от размерности матрицы."""
    rows = ReadCsv("exp3_timing.csv")

    dims = [int(row["n"]) for row in rows]
    time_direct = [float(row["time_direct_ms"]) for row in rows]
    time_hess = [float(row["time_hessenberg_ms"]) for row in rows]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.semilogy(dims, time_direct, marker="o", color="tab:orange",
                label="без Хессенберга")
    ax.semilogy(dims, time_hess, marker="s", color="tab:blue",
                label="с Хессенбергом")
    ax.set_xlabel("размерность матрицы N")
    ax.set_ylabel("время работы, мс")
    ax.set_xticks(dims)
    ax.set_title("Время работы QR-алгоритма")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    SaveFig(fig, "plot4_timing.png")


def main():
    """Строит все графики лабораторной работы."""
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    PlotConvergence()
    PlotAccuracy()
    PlotSeparation()
    PlotTiming()


if __name__ == "__main__":
    main()
