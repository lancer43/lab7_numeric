import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter

# Путь к папке с CSV (как в ExperimentConfig::csv_dir)
CSV_DIR = "../csv"
OUTPUT_DIR = "../videos"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def create_qr_animation(csv_filename, title, output_basename, fps=10, max_frames=300):
    csv_path = os.path.join(CSV_DIR, csv_filename)
    if not os.path.exists(csv_path):
        print(f"Файл не найден: {csv_path}")
        return

    # Читаем CSV без заголовка (iteration, i, j, val)
    df = pd.read_csv(csv_path, header=None, names=["iter", "i", "j", "val"])

    n = int(df["i"].max()) + 1
    iterations = np.sort(df["iter"].unique())

    # Если итераций слишком много, прореживаем кадры для адекватной длины видео
    if len(iterations) > max_frames:
        indices = np.linspace(0, len(iterations) - 1, max_frames, dtype=int)
        iterations = iterations[indices]

    # Собираем 3D-массив (num_frames, n, n)
    frames = []
    for it in iterations:
        sub = df[df["iter"] == it]
        mat = np.zeros((n, n))
        mat[sub["i"].values, sub["j"].values] = sub["val"].values
        frames.append(mat)
    frames = np.array(frames)

    # Настройка цветовой шкалы: 0 -> белый, максимум -> черный
    cmap = plt.get_cmap("gray_r").copy()
    cmap.set_bad(color="white")   # NaN / значения <= 0 будут чисто белыми
    cmap.set_under(color="white") # Значения меньше vmin будут чисто белыми

    vmin = 1e-12  # Порог остановки из C++ (EPS_STOP)
    vmax = np.max(frames)

    # Маскируем нули для корректной работы LogNorm
    masked_frames = np.ma.masked_less_equal(frames, 0.0)

    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=150)
    im = ax.imshow(
        masked_frames[0],
        cmap=cmap,
        norm=LogNorm(vmin=vmin, vmax=vmax),
        interpolation="nearest"
    )

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("|a_ij| (логарифмическая шкала)")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xlabel("Столбец (j)")
    ax.set_ylabel("Строка (i)")

    # Тонкая сетка между ячейками матрицы
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="#dddddd", linestyle="-", linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    title_text = ax.set_title(f"{title}\nИтерация: {iterations[0]}")

    def update(frame_idx):
        im.set_data(masked_frames[frame_idx])
        title_text.set_text(f"{title}\nИтерация: {iterations[frame_idx]}")
        return [im, title_text]

    anim = FuncAnimation(fig, update, frames=len(iterations), interval=1000 // fps, blit=True)

    # Пытаемся сохранить в MP4 (требуется ffmpeg), если его нет — сохраняем в GIF
    mp4_path = os.path.join(OUTPUT_DIR, f"{output_basename}.mp4")
    try:
        writer = FFMpegWriter(fps=fps, bitrate=1800)
        anim.save(mp4_path, writer=writer)
        print(f"Сохранено видео: {mp4_path}")
    except Exception as e:
        gif_path = os.path.join(OUTPUT_DIR, f"{output_basename}.gif")
        print(f"FFmpeg недоступен ({e}), сохраняю в GIF: {gif_path}")
        anim.save(gif_path, writer=PillowWriter(fps=fps))

    plt.close(fig)


if __name__ == "__main__":
    # 1. Прямой QR-алгоритм (без приведения к форме Хессенберга)
    create_qr_animation(
        csv_filename="anim_direct.csv",
        title="QR-алгоритм (без формы Хессенберга)",
        output_basename="qr_direct",
        fps=10
    )

    # 2. QR-алгоритм с предварительным приведением к форме Хессенберга
    create_qr_animation(
        csv_filename="anim_hessenberg.csv",
        title="QR-алгоритм (с приведением к Хессенбергу)",
        output_basename="qr_hessenberg",
        fps=10
    )
