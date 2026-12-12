"""Plot path-length distributions grouped by the reference exit direction."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib
from matplotlib import font_manager
import numpy as np

from plot_multiview_neighbor_displacement import FONT_FAMILY


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-metrics", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--font", type=Path, help="Times New Roman TTF file if the font is not installed.")
    args = parser.parse_args()

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if args.font:
        font_manager.fontManager.addfont(args.font)
        if font_manager.FontProperties(fname=args.font).get_name() != FONT_FAMILY:
            raise ValueError(f"Expected a {FONT_FAMILY} font: {args.font}.")
    font_manager.findfont(font_manager.FontProperties(family=FONT_FAMILY), fallback_to_default=False)

    groups = defaultdict(list)
    with args.scene_metrics.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            side = row["reference_side"]
            if side in ("left", "right"):
                actual = float(row["blocker_path_mm"])
                reference = float(row["reference_mm"])
                if not np.isfinite((actual, reference)).all() or actual < 0 or reference <= 0:
                    raise ValueError(f"Invalid path length for {row['scene_id']}.")
                groups[side].append((actual, actual - reference, reference))
    if not groups["left"] or not groups["right"]:
        raise ValueError("Expected at least one successful Scene with each reference direction.")
    left, right = np.array(groups["left"]), np.array(groups["right"])
    length_upper = 1.05 * max(left[:, (0, 2)].max(), right[:, (0, 2)].max())

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": FONT_FAMILY, "font.size": 11, "pdf.fonttype": 42}):
        for index, (name, ylabel) in enumerate((
            ("actual_path_length_by_reference_direction", "Actual path length (mm)"),
            ("excess_path_length_by_reference_direction", "Actual − Reference (mm)"),
            ("reference_path_length_by_reference_direction", "Reference path length (mm)"),
        )):
            fig, ax = plt.subplots(figsize=(3.45, 3.35))
            fig.subplots_adjust(left=.205, right=.975, bottom=.17, top=.965)
            line = {"color": "#303a44", "linewidth": 1}
            ax.boxplot([left[:, index], right[:, index]], widths=.47, whis=1.5, patch_artist=True,
                       boxprops={**line, "facecolor": "#d1d9e2"}, whiskerprops=line, capprops=line,
                       medianprops={"color": "#202a35", "linewidth": 1.45},
                       flierprops={"marker": "o", "markersize": 3.5, "markerfacecolor": "none",
                                   "markeredgewidth": .8, "markeredgecolor": "#303a44"})
            ax.set(xticks=(1, 2), xticklabels=("Left", "Right"), xlabel="Reference path direction", ylabel=ylabel)
            if index == 1:
                ax.axhline(0, color="#7b838b", ls=(0, (4, 3)), lw=.8, zorder=1)
            else:
                ax.set_ylim(0, length_upper)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_linewidth(.75)
            ax.tick_params(direction="out", width=.75, length=3)
            ax.grid(axis="y", color="#e5e8eb", linewidth=.6)
            ax.set_axisbelow(True)
            fig.savefig(args.output_dir / f"{name}.pdf")
            fig.savefig(args.output_dir / f"{name}.png", dpi=1200)
            plt.close(fig)

    print(f"Reference path direction: Left {len(left)}, Right {len(right)}")


if __name__ == "__main__":
    main()
