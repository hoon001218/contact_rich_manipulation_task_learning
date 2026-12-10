"""Plot maximum neighbor displacement through first arrival in successful episodes."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import font_manager


EDGES_MM = (0, 10, 20, 30, 40, 50, np.inf)
LABELS = ("0–10", "10–20", "20–30", "30–40", "40–50", "≥50")
FONT_FAMILY = "Times New Roman"
OUTPUT_NAME = "neighbor_maximum_displacement_distribution"


def _style_axis(axis):
    axis.tick_params(direction="out", width=.7, length=3)
    axis.grid(axis="y", color="#e4e7eb", linewidth=.6, zorder=0)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_linewidth(.7)
        spine.set_color("#4f555d")


def _draw_inset(axis, x, counts, percentages, colors):
    # Use the same full-cohort denominator as the main axis.
    axis.bar(x[1:], percentages[1:], width=.64, color=colors[1:], zorder=3)
    axis.set(xlim=(.38, 5.62), ylim=(0, max(4.25, percentages[1:].max() * 1.35)),
             xticks=x[1:], xticklabels=LABELS[1:])
    axis.set_title("Displacements ≥10 mm", fontsize=10, loc="left", pad=5)
    axis.tick_params(labelsize=9)
    for index, count, percent in zip(x[1:], counts[1:], percentages[1:], strict=True):
        axis.annotate(f"{count:,}\n({percent:.2f}%)", (index, percent), xytext=(0, 3),
                      textcoords="offset points", ha="center", va="bottom", fontsize=8.6, linespacing=1.04)
    _style_axis(axis)


def _save(fig, output, suffix="", **kwargs):
    fig.savefig(output / f"{OUTPUT_NAME}{suffix}.pdf", **kwargs)
    fig.savefig(output / f"{OUTPUT_NAME}{suffix}.png", dpi=600, **kwargs)


def _plot(displacements, output, font_file):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if font_file:
        font_manager.fontManager.addfont(font_file)
        if font_manager.FontProperties(fname=font_file).get_name() != FONT_FAMILY:
            raise ValueError(f"Expected a {FONT_FAMILY} font: {font_file}.")
    font_manager.findfont(font_manager.FontProperties(family=FONT_FAMILY), fallback_to_default=False)

    counts = np.histogram(displacements, bins=EDGES_MM)[0]
    percentages = 100 * counts / counts.sum()
    x = np.arange(len(counts))
    colors = ["#a4adb7"] * (len(counts) - 1) + ["#bd5936"]
    with plt.rc_context({"font.family": FONT_FAMILY, "font.size": 10.5, "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(7.12, 3.82))
        fig.subplots_adjust(left=.125, right=.98, bottom=.16, top=.965)
        ax.bar(x, percentages, width=.66, color=colors, zorder=3)
        ax.set(xlim=(-.62, 5.62), ylim=(0, 104), xticks=x, xticklabels=LABELS,
               yticks=np.arange(0, 101, 20), xlabel="Maximum displacement (mm)",
               ylabel="Percentage of objects (%)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.annotate(f"{counts[0]:,} ({percentages[0]:.2f}%)", (x[0], percentages[0]), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom")
        _style_axis(ax)
        _save(fig, output, "_main", bbox_inches="tight", pad_inches=.06)

        inset = ax.inset_axes([.30, .38, .675, .57])
        _draw_inset(inset, x, counts, percentages, colors)
        _save(fig, output)
        plt.close(fig)

        detail_fig, detail = plt.subplots(figsize=(4.5, 2.16))
        detail_fig.subplots_adjust(left=.062, right=.974, bottom=.16, top=.92)
        _draw_inset(detail, x, counts, percentages, colors)
        _save(detail_fig, output, "_inset", bbox_inches="tight", pad_inches=.05, facecolor="none")
        plt.close(detail_fig)

    with (output / "neighbor_maximum_displacement_bins.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("Lower bound (mm)", "Upper bound (mm), exclusive", "Objects", "Percentage of objects (%)"))
        for low, high, count, percent in zip(EDGES_MM[:-1], EDGES_MM[1:], counts, percentages, strict=True):
            writer.writerow((low, high if np.isfinite(high) else "", count, percent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discussion", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--font", type=Path, help="Times New Roman TTF file if the font is not installed.")
    args = parser.parse_args()
    with (args.discussion / "displacement_phase_objects.csv").open(newline="", encoding="utf-8") as file:
        displacements = np.array([float(row["peak_to_arrival_mm"]) for row in csv.DictReader(file)
                                  if row["role"] == "neighbor"])
    if not len(displacements) or not np.isfinite(displacements).all() or (displacements < 0).any():
        raise ValueError("Expected finite nonnegative neighbor displacements.")
    output = args.output_dir or args.discussion / "manuscript_figures"
    output.mkdir(parents=True, exist_ok=True)
    _plot(displacements, output, args.font)


if __name__ == "__main__":
    main()
